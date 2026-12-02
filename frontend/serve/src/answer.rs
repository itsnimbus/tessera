//! Completions and chat completions, whole or streamed.

use crate::http::{Body, Request, Response};
use crate::wire::{self, Chat, Common, Completion, Prompt, Refusal, ResponseFormat, bad, refuse};
use crate::{Model, Slot, with_model};
use serde_json::{Map, Value, json};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use tessera_chat::{ResponseEvent, ResponseParser, ResponseStream, ToolCall};
use tessera_engine::{Ask, Sampling};
use tessera_tasks::api::{Finish, Params, Refused, Step, StepLogprob, ToolChoice, text_logprobs};

/// Validates raw sampling knobs into engine `Sampling`.
pub(crate) fn sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    min_p: Option<f32>,
    seed: Option<i64>,
) -> Result<Sampling, Refusal> {
    let temperature = temperature.unwrap_or(0.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(bad("temperature must be non-negative", "temperature"));
    }
    let top_p = top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(bad("top_p must be in (0, 1]", "top_p"));
    }
    let top_k = match top_k {
        None | Some(-1) | Some(0) => 0,
        Some(k) if k > 0 => k as usize,
        Some(_) => return Err(bad("top_k must be -1 or non-negative", "top_k")),
    };
    let min_p = min_p.unwrap_or(0.0);
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err(bad("min_p must be in [0, 1]", "min_p"));
    }
    Ok(Sampling {
        temperature,
        top_p,
        top_k,
        min_p,
        seed: seed.map(|s| s as u64),
    })
}

/// An answer's OpenAI shape.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Text,
    Chat,
}

/// How a chat answer parses structured output blocks.
struct Parsing {
    parser: Option<ResponseParser>,
    tools: bool,
    parallel_tools: bool,
    thinking: bool,
    tool_choice: ToolChoice,
    guide_choice: ToolChoice,
    allowed_tools: Vec<String>,
    forced_prefix: String,
}

impl Parsing {
    fn plain() -> Self {
        Self {
            parser: None,
            tools: false,
            parallel_tools: true,
            thinking: false,
            tool_choice: ToolChoice::Auto,
            guide_choice: ToolChoice::Auto,
            allowed_tools: Vec::new(),
            forced_prefix: String::new(),
        }
    }
}

/// An answer in flight, and how to report it.
struct Started {
    kind: Kind,
    id: String,
    model: String,
    prompt_tokens: usize,
    stream: bool,
    usage: bool,
    logprobs: bool,
    parsing: Parsing,
    steps: mpsc::Receiver<Step>,
}

fn finish(f: Finish, called: bool) -> &'static str {
    match (f, called) {
        (Finish::Stop, true) => "tool_calls",
        (Finish::Stop, false) => "stop",
        (Finish::Length, _) => "length",
    }
}

/// An id no other answer from this process shares.
fn fresh_id(kind: Kind) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let prefix = match kind {
        Kind::Text => "cmpl",
        Kind::Chat => "chatcmpl",
    };
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{:x}{n:x}", wire::now())
}

/// Generates a fresh tool-call id unique within this process.
pub(crate) fn next_call_id() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("call_{:x}{n:x}", wire::now())
}

/// A tool-call id unique within this process.
fn call_id(call: &ToolCall) -> String {
    call.id.clone().unwrap_or_else(next_call_id)
}

/// Serializes tool call arguments into a JSON string.
pub(crate) fn format_args(arguments: &Value) -> String {
    match arguments {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".into()),
    }
}

/// Formats one tool call in OpenAI's JSON shape.
fn format_call(call: &ToolCall, index: Option<usize>) -> Value {
    let args = format_args(&call.function.arguments);
    let mut obj = Map::new();
    if let Some(i) = index {
        obj.insert("index".into(), json!(i));
    }
    obj.insert("id".into(), json!(call_id(call)));
    obj.insert("type".into(), json!(call.kind));
    obj.insert(
        "function".into(),
        json!({"name": call.function.name, "arguments": args}),
    );
    Value::Object(obj)
}

/// The tokens asked for, or the room the context leaves.
pub(crate) fn budget(
    model: &Model,
    prompt: usize,
    asked: Option<usize>,
    param: &'static str,
) -> Result<usize, Refusal> {
    let context = model.info.context;
    let room = context.saturating_sub(prompt);
    match asked {
        Some(0) => Err(bad(format!("{param} must be at least 1"), param)),
        Some(n) if n <= room => Ok(n),
        None if room > 0 => Ok(room),
        _ => {
            let n = asked.unwrap_or(0);
            let message = format!(
                "This model's maximum context length is {context} tokens. However, you \
                 requested {} tokens ({prompt} in the messages, {n} in the completion). \
                 Please reduce the length of the messages or completion.",
                prompt + n
            );
            Err(bad(message, param))
        }
    }
}

/// Starts the answer to `prompt` on the model's generator.
#[allow(clippy::too_many_arguments)]
fn start(
    model: &Model,
    kind: Kind,
    prompt: Vec<u32>,
    images: Vec<Vec<u8>>,
    asked: Option<usize>,
    common: Common,
    parsing: Parsing,
    ask: Option<Ask>,
) -> Result<Started, Refusal> {
    let generator = model
        .generator
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not generate text", None))?;
    if prompt.is_empty() {
        return Err(bad("the prompt is empty", "prompt"));
    }
    let sampling = sampling(
        common.temperature,
        common.top_p,
        common.top_k,
        common.min_p,
        common.seed,
    )?;
    let penalties = common.penalties()?;
    let thinking = common.thinking()?;
    let sequence = common.sequence()?;
    let (prompt, visual) = if images.is_empty() {
        (prompt, None)
    } else {
        let (expanded, vis) = generator
            .prepare_visual(prompt, &images)
            .map_err(|e| bad(e.to_string(), "messages"))?;
        (expanded, Some(vis))
    };
    let max_tokens = budget(model, prompt.len(), asked, "max_tokens")?;
    let min_tokens = common.min_tokens.unwrap_or(0);
    if min_tokens > max_tokens {
        return Err(bad("min_tokens must not exceed max_tokens", "min_tokens"));
    }
    let logprobs = parse_logprobs(kind, common.logprobs.as_ref(), common.top_logprobs)?;
    let params = Params {
        max_tokens,
        min_tokens,
        stop: common.stop.map(wire::Strings::list).unwrap_or_default(),
        format: common.response_format.and_then(ResponseFormat::format),
        raw: parsing.parser.is_some(),
        sampling,
        penalties,
        thinking,
        sequence,
        starts_thinking: parsing.thinking,
        logprobs,
        tool_choice: parsing.guide_choice.clone(),
    };
    let (sink, steps) = mpsc::channel();
    let prompt_tokens = prompt.len();
    let mut ask = ask;
    let each = move |step: Step| {
        let last = matches!(step, Step::Done { .. });
        let sent = sink.send(step).is_ok();
        // The answer ended, or the client left.
        if last || !sent {
            drop(ask.take());
        }
        sent
    };
    generator
        .generate_visual(prompt, visual, params, Box::new(each))
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(why) => bad(why.0.clone(), why.1),
            None => refuse(500, e.to_string(), None),
        })?;
    Ok(Started {
        kind,
        id: fresh_id(kind),
        model: model.info.name.clone(),
        prompt_tokens,
        stream: common.stream,
        usage: common.stream_options.is_some_and(|o| o.include_usage),
        logprobs: logprobs.is_some(),
        parsing,
        steps,
    })
}

fn complete(model: &Model, body: &[u8], ask: Option<Ask>) -> Result<Started, Refusal> {
    let c: Completion = wire::parse(model, body)?;
    let prompt = match c.prompt {
        Prompt::Ids(ids) => ids,
        Prompt::Text(texts) => match texts.list().as_slice() {
            [text] => model
                .tokens
                .encode(text)
                .map_err(|e| bad(e.to_string(), "prompt"))?,
            _ => return Err(bad("give one prompt per request", "prompt")),
        },
    };
    start(
        model,
        Kind::Text,
        prompt,
        Vec::new(),
        c.common.max_tokens,
        c.common,
        Parsing::plain(),
        ask,
    )
}

fn chat(model: &Model, body: &[u8], ask: Option<Ask>) -> Result<Started, Refusal> {
    let c: Chat = wire::parse(model, body)?;
    let given_tools = c.messages.tools.as_deref().unwrap_or(&[]);
    let allowed_tools: Vec<String> = given_tools
        .iter()
        .map(|t| t.function.name.clone())
        .collect();
    let (allow_tools, tool_choice) = match &c.tool_choice {
        Some(choice) => choice.resolve(given_tools)?,
        None => (true, ToolChoice::Auto),
    };
    if tool_choice != ToolChoice::Auto && c.common.response_format.is_some() {
        return Err(bad(
            "`tool_choice` cannot force a tool call with `response_format`",
            "tool_choice",
        ));
    }
    let parser = model.chat.as_ref().and_then(|ch| ch.response().cloned());
    let has_tools = allow_tools && !given_tools.is_empty();
    if has_tools && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err(bad("this model does not support tool calling", "tools"));
    }
    let (mut prompt, images, tools) = crate::render(model, c.messages, allow_tools)?;
    let mut thinking = parser.as_ref().is_some_and(|p| p.starts_thinking(&prompt));
    let (forced_prefix, guide_choice) = force_prefix(
        model,
        parser.as_ref(),
        &mut prompt,
        &mut thinking,
        &tool_choice,
    )?;
    let prompt = model
        .tokens
        .encode(&prompt)
        .map_err(|e| bad(e.to_string(), "messages"))?;
    let asked = c.max_completion_tokens.or(c.common.max_tokens);
    let parsing = Parsing {
        parser,
        tools,
        parallel_tools: c.parallel_tool_calls.unwrap_or(true),
        thinking,
        tool_choice,
        guide_choice,
        allowed_tools,
        forced_prefix,
    };
    start(
        model,
        Kind::Chat,
        prompt,
        images,
        asked,
        c.common,
        parsing,
        ask,
    )
}

impl Started {
    fn object(&self) -> &'static str {
        match (self.kind, self.stream) {
            (Kind::Text, _) => "text_completion",
            (Kind::Chat, false) => "chat.completion",
            (Kind::Chat, true) => "chat.completion.chunk",
        }
    }

    /// One choice: whole text, or a piece of a stream.
    fn choice(
        &self,
        text: &str,
        end: Option<Finish>,
        logprobs: &[StepLogprob],
    ) -> Result<Value, Refusal> {
        let reason = end.map(|f| finish(f, false));
        let lp = format_logprobs(self.kind, self.logprobs, logprobs);
        match (self.kind, self.stream) {
            (Kind::Text, _) => {
                Ok(json!({"index": 0, "text": text, "logprobs": lp, "finish_reason": reason}))
            }
            (Kind::Chat, false) => self.chat_choice(text, end, lp),
            (Kind::Chat, true) => {
                let delta = match text.is_empty() {
                    true => json!({}),
                    false => json!({"content": text}),
                };
                Ok(self.delta_choice(delta, reason, lp))
            }
        }
    }

    fn delta_choice(&self, delta: Value, reason: Option<&str>, logprobs: Value) -> Value {
        json!({"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": reason})
    }

    fn missing_call(&self) -> Refusal {
        missing_call(&self.parsing.tool_choice)
    }

    fn check_call_name(&self, name: &str) -> Result<(), Refusal> {
        check_call_name(&self.parsing.tool_choice, &self.parsing.allowed_tools, name)
    }

    fn check_calls(&self, calls: &[ToolCall]) -> Result<(), Refusal> {
        check_calls(
            &self.parsing.tool_choice,
            &self.parsing.allowed_tools,
            calls,
        )
    }

    fn chat_choice(
        &self,
        text: &str,
        end: Option<Finish>,
        logprobs: Value,
    ) -> Result<Value, Refusal> {
        let Some(parser) = &self.parsing.parser else {
            return Ok(json!({
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "logprobs": logprobs,
                "finish_reason": end.map(|f| finish(f, false)),
            }));
        };
        let parsed = parser.parse_finished(
            text,
            self.parsing.tools,
            self.parsing.thinking,
            end == Some(Finish::Stop),
        );
        let limit = match self.parsing.parallel_tools {
            true => parsed.tool_calls.len(),
            false => 1.min(parsed.tool_calls.len()),
        };
        let chosen = &parsed.tool_calls[..limit];
        self.check_calls(chosen)?;
        let called = !chosen.is_empty();
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        let content = match (called, parsed.content.is_empty()) {
            (true, true) => Value::Null,
            _ => Value::String(parsed.content),
        };
        msg.insert("content".into(), content);
        if !parsed.reasoning.is_empty() {
            msg.insert("reasoning_content".into(), Value::String(parsed.reasoning));
        }
        if called {
            let calls: Vec<Value> = chosen.iter().map(|c| format_call(c, None)).collect();
            msg.insert("tool_calls".into(), Value::Array(calls));
        }
        Ok(json!({
            "index": 0,
            "message": Value::Object(msg),
            "logprobs": logprobs,
            "finish_reason": end.map(|f| finish(f, called)),
        }))
    }

    /// `usage` holds answer, reasoning, and cached prompt token counts.
    fn body(&self, choices: Value, usage: Option<(usize, usize, usize)>) -> Value {
        let mut body = json!({
            "id": self.id,
            "object": self.object(),
            "created": wire::now(),
            "model": self.model,
            "choices": choices,
        });
        if let Some((tokens, reasoning, cached)) = usage {
            let mut u = json!({
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": tokens,
                "total_tokens": self.prompt_tokens + tokens,
                "prompt_tokens_details": {"cached_tokens": cached},
            });
            if reasoning > 0 {
                u["completion_tokens_details"] = json!({"reasoning_tokens": reasoning});
            }
            body["usage"] = u;
        }
        body
    }

    /// Waits for the end and answers in one body.
    fn whole(self) -> Response {
        let Some((text, finish, tokens, reasoning, cached, logprobs)) = collect_steps(
            &self.steps,
            self.parsing.parser.as_ref(),
            self.parsing.tools,
            self.parsing.thinking,
            &self.parsing.forced_prefix,
        ) else {
            return refuse(500, "the inference worker stopped", None).into();
        };
        let choice = match self.choice(&text, Some(finish), &logprobs) {
            Ok(choice) => choice,
            Err(refused) => return refused.into(),
        };
        let usage = Some((tokens, reasoning.min(tokens), cached));
        Response::json(200, &self.body(json!([choice]), usage))
    }

    /// Sends each step as a chunk, then `[DONE]`.
    fn forward(self, out: &mpsc::Sender<String>) {
        let send = |v: Value| out.send(v.to_string()).is_ok();
        if self.kind == Kind::Chat
            && let Some(parser) = self.parsing.parser.clone()
        {
            self.forward_parsed(&parser, out);
            return;
        }
        if self.kind == Kind::Chat {
            let delta = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                "logprobs": null, "finish_reason": null}]);
            if !send(self.body(delta, None)) {
                return;
            }
        }
        let mut step_lp: Vec<StepLogprob> = Vec::new();
        while let Ok(step) = self.steps.recv() {
            let (text, end) = match step {
                Step::Logprob(lp) => {
                    step_lp.push(lp);
                    continue;
                }
                Step::Token { text, .. } | Step::Text { text, .. } if text.is_empty() => continue,
                Step::Token { text, .. } | Step::Text { text, .. } => (text, None),
                Step::Done {
                    text,
                    finish,
                    tokens,
                    cached,
                } => (text, Some((finish, (tokens, 0, cached)))),
            };
            let chunk_lps = if text.is_empty() {
                Vec::new()
            } else {
                std::mem::take(&mut step_lp)
            };
            let choice = match self.choice(&text, end.map(|(f, _)| f), &chunk_lps) {
                Ok(choice) => choice,
                Err(refused) => {
                    send(refused.body());
                    let _ = out.send("[DONE]".into());
                    return;
                }
            };
            if !send(self.body(json!([choice]), None)) {
                return;
            }
            if let Some((_, usage)) = end {
                if self.usage {
                    send(self.body(json!([]), Some(usage)));
                }
                let _ = out.send("[DONE]".into());
                return;
            }
        }
        // The steps stopped before `Done`.
        send(refuse(500, "the inference worker stopped", None).body());
        let _ = out.send("[DONE]".into());
    }

    /// Streams parsed content, reasoning and tool calls.
    fn forward_parsed(&self, parser: &ResponseParser, out: &mpsc::Sender<String>) {
        let send = |v: Value| out.send(v.to_string()).is_ok();
        let forced = self.parsing.tool_choice != ToolChoice::Auto;
        let mut role_sent = false;
        if !forced {
            let init = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                "logprobs": null, "finish_reason": null}]);
            if !send(self.body(init, None)) {
                return;
            }
            role_sent = true;
        }
        let mut send_delta = |delta: Value, reason: Option<&str>, lps: &[StepLogprob]| -> bool {
            if !role_sent {
                let init = json!([{"index": 0, "delta": {"role": "assistant", "content": ""},
                        "logprobs": null, "finish_reason": null}]);
                if !send(self.body(init, None)) {
                    return false;
                }
                role_sent = true;
            }
            let lp = format_logprobs(self.kind, self.logprobs, lps);
            let choice = self.delta_choice(delta, reason, lp);
            send(self.body(json!([choice]), None))
        };
        let mut stream = parser.stream(self.parsing.tools, self.parsing.thinking);
        let mut events = Vec::new();
        let mut pending_content: Vec<String> = Vec::new();
        let mut calls = 0usize;
        let mut active_call: Option<usize> = None;
        let mut suppress_call = false;
        let mut reasoning = 0usize;
        let mut seen = 0usize;
        if !self.parsing.forced_prefix.is_empty() {
            feed_stream(
                &mut stream,
                Some(0),
                &self.parsing.forced_prefix,
                false,
                &mut events,
                &mut reasoning,
            );
        }
        let mut step_lp: Vec<StepLogprob> = Vec::new();
        while let Ok(step) = self.steps.recv() {
            if let Step::Logprob(lp) = step {
                step_lp.push(lp);
                continue;
            }
            let (tok, text, end) = next_step(step, &mut seen);
            feed_stream(
                &mut stream,
                tok,
                &text,
                end.is_some(),
                &mut events,
                &mut reasoning,
            );
            for event in events.drain(..) {
                let delta = match event {
                    ResponseEvent::Content(s) => {
                        if forced && calls == 0 {
                            pending_content.push(s);
                            continue;
                        }
                        json!({"content": s})
                    }
                    ResponseEvent::Reasoning(s) => json!({"reasoning_content": s}),
                    ResponseEvent::ToolCall(tc) => {
                        if !self.parsing.parallel_tools && calls > 0 {
                            continue;
                        }
                        if let Err(refused) = self.check_call_name(&tc.function.name) {
                            send(refused.body());
                            let _ = out.send("[DONE]".into());
                            return;
                        }
                        if calls == 0 {
                            for held in pending_content.drain(..) {
                                if !send_delta(json!({"content": held}), None, &[]) {
                                    return;
                                }
                            }
                        }
                        let chunk = format_call(&tc, Some(calls));
                        calls += 1;
                        json!({"tool_calls": [chunk]})
                    }
                    ResponseEvent::ToolCallStart { id, kind, name } => {
                        if !self.parsing.parallel_tools && calls > 0 {
                            suppress_call = true;
                            continue;
                        }
                        if let Err(refused) = self.check_call_name(&name) {
                            send(refused.body());
                            let _ = out.send("[DONE]".into());
                            return;
                        }
                        if calls == 0 {
                            for held in pending_content.drain(..) {
                                if !send_delta(json!({"content": held}), None, &[]) {
                                    return;
                                }
                            }
                        }
                        suppress_call = false;
                        let idx = calls;
                        calls += 1;
                        active_call = Some(idx);
                        let cid = id.unwrap_or_else(next_call_id);
                        json!({"tool_calls": [{
                            "index": idx,
                            "id": cid,
                            "type": kind,
                            "function": {"name": name, "arguments": ""},
                        }]})
                    }
                    ResponseEvent::ToolCallArgs(args) => {
                        if suppress_call || args.is_empty() {
                            continue;
                        }
                        let Some(idx) = active_call else {
                            continue;
                        };
                        json!({"tool_calls": [{
                            "index": idx,
                            "function": {"arguments": args},
                        }]})
                    }
                    ResponseEvent::ToolCallEnd => {
                        active_call = None;
                        suppress_call = false;
                        continue;
                    }
                };
                let chunk_lps = std::mem::take(&mut step_lp);
                if !send_delta(delta, None, &chunk_lps) {
                    return;
                }
            }
            if let Some((reason, tokens, cached)) = end {
                if forced && calls == 0 {
                    send(self.missing_call().body());
                    let _ = out.send("[DONE]".into());
                    return;
                }
                let chunk_lps = std::mem::take(&mut step_lp);
                if !send_delta(json!({}), Some(finish(reason, calls > 0)), &chunk_lps) {
                    return;
                }
                if self.usage {
                    let usage = (tokens, reasoning.min(tokens), cached);
                    send(self.body(json!([]), Some(usage)));
                }
                let _ = out.send("[DONE]".into());
                return;
            }
        }
        send(refuse(500, "the inference worker stopped", None).body());
        let _ = out.send("[DONE]".into());
    }

    fn respond(self) -> Response {
        if !self.stream {
            return self.whole();
        }
        let (out, events) = mpsc::channel();
        std::thread::spawn(move || self.forward(&out));
        Response {
            status: 200,
            body: Body::Events(events),
        }
    }
}

/// Asks to profile launches while the answer runs.
const PROFILE: &str = "x-tessera-profile";

/// Forces a tool call prefix when guides are absent.
pub(crate) fn force_prefix(
    model: &Model,
    parser: Option<&ResponseParser>,
    prompt: &mut String,
    thinking: &mut bool,
    choice: &ToolChoice,
) -> Result<(String, ToolChoice), Refusal> {
    if *choice == ToolChoice::Auto
        || !model
            .generator
            .as_ref()
            .is_some_and(|g| !g.supports_guides())
    {
        return Ok((String::new(), choice.clone()));
    }
    let name = match choice {
        ToolChoice::Function(n) => Some(n.as_str()),
        ToolChoice::Required | ToolChoice::Auto => None,
    };
    let open = parser
        .and_then(|p| p.call_prefix(name))
        .ok_or_else(|| bad("this model cannot force a tool call", "tool_choice"))?;
    if *thinking {
        let close = parser
            .and_then(|p| p.markers().think_close.into_iter().next())
            .ok_or_else(|| bad("this model cannot force a tool call", "tool_choice"))?;
        prompt.push('\n');
        prompt.push_str(close);
        prompt.push_str("\n\n");
        *thinking = false;
    }
    prompt.push_str(&open);
    Ok((open, ToolChoice::Auto))
}

/// Error when a required tool call is absent.
pub(crate) fn missing_call(choice: &ToolChoice) -> Refusal {
    let msg = match choice {
        ToolChoice::Function(name) => format!("model did not call required tool `{name}`"),
        _ => "model did not produce the required tool call".into(),
    };
    refuse(500, msg, None)
}

/// Validates one called tool name against `choice`.
pub(crate) fn check_call_name(
    choice: &ToolChoice,
    allowed: &[String],
    name: &str,
) -> Result<(), Refusal> {
    match choice {
        ToolChoice::Auto => Ok(()),
        ToolChoice::Required => match allowed.iter().any(|t| t == name) {
            true => Ok(()),
            false => Err(refuse(
                500,
                format!("model called undeclared tool `{name}`"),
                None,
            )),
        },
        ToolChoice::Function(want) => match name == want {
            true => Ok(()),
            false => Err(refuse(
                500,
                format!("model called `{name}` instead of required tool `{want}`"),
                None,
            )),
        },
    }
}

/// Validates all tool calls against `choice`.
pub(crate) fn check_calls(
    choice: &ToolChoice,
    allowed: &[String],
    calls: &[ToolCall],
) -> Result<(), Refusal> {
    if *choice == ToolChoice::Auto {
        return Ok(());
    }
    if calls.is_empty() {
        return Err(missing_call(choice));
    }
    for call in calls {
        check_call_name(choice, allowed, &call.function.name)?;
    }
    Ok(())
}

/// A hold on the profile count, if `request` asks.
pub(crate) fn ask(model: &Model, request: &Request) -> Result<Option<Ask>, Refusal> {
    let Some(value) = request.header(PROFILE).filter(|v| *v != "0") else {
        return Ok(None);
    };
    match (&model.asks, value) {
        (Some(asks), "1") => Ok(Some(asks.hold())),
        (Some(_), _) => Err(bad(format!("{PROFILE} must be 0 or 1"), PROFILE)),
        (None, _) => Err(bad(
            "start the server with TESSERA_PROFILE=dynamic",
            PROFILE,
        )),
    }
}

pub(crate) fn completions(slot: &Slot, request: &Request) -> Response {
    match with_model(slot, |m| complete(m, &request.body, ask(m, request)?)) {
        Ok(started) => started.respond(),
        Err(refused) => refused.into(),
    }
}

pub(crate) fn chat_completions(slot: &Slot, request: &Request) -> Response {
    match with_model(slot, |m| chat(m, &request.body, ask(m, request)?)) {
        Ok(started) => started.respond(),
        Err(refused) => refused.into(),
    }
}

/// Maps one generator step into token index, text, and end.
pub(crate) fn next_step(
    step: Step,
    seen: &mut usize,
) -> (Option<usize>, String, Option<(Finish, usize, usize)>) {
    match step {
        Step::Logprob(_) => (None, String::new(), None),
        Step::Token { text, .. } => {
            *seen += 1;
            (Some(*seen), text, None)
        }
        Step::Text { token, text } => {
            *seen = (*seen).max(token);
            (Some(token), text, None)
        }
        Step::Done {
            text,
            finish,
            tokens,
            cached,
        } => {
            let tok = (!text.is_empty()).then(|| {
                if *seen < tokens {
                    *seen += 1;
                }
                *seen
            });
            (tok, text, Some((finish, tokens, cached)))
        }
    }
}

/// Validates OpenAI `logprobs` and `top_logprobs`, returning `Some(top_n)` if enabled.
fn parse_logprobs(
    kind: Kind,
    logprobs: Option<&Value>,
    top_logprobs: Option<i64>,
) -> Result<Option<usize>, Refusal> {
    let enabled = match (kind, logprobs) {
        (_, None | Some(Value::Null) | Some(Value::Bool(false))) => None,
        (_, Some(Value::Bool(true))) => Some(0usize),
        (Kind::Text, Some(Value::Number(n))) if n.as_u64().is_some_and(|k| k <= 20) => {
            n.as_u64().map(|k| k as usize)
        }
        (Kind::Chat, Some(_)) => return Err(bad("`logprobs` must be a boolean", "logprobs")),
        (Kind::Text, Some(_)) => {
            return Err(bad(
                "`logprobs` must be null, boolean, or in [0, 20]",
                "logprobs",
            ));
        }
    };
    let Some(n) = top_logprobs else {
        return Ok(enabled);
    };
    if kind != Kind::Chat {
        return Err(bad(
            "`top_logprobs` is only supported on chat completions",
            "top_logprobs",
        ));
    }
    if enabled.is_none() {
        return Err(bad(
            "`top_logprobs` requires `logprobs: true`",
            "top_logprobs",
        ));
    }
    if !(0..=20).contains(&n) {
        return Err(bad("`top_logprobs` must be in [0, 20]", "top_logprobs"));
    }
    Ok(Some(n as usize))
}

fn format_logprobs(kind: Kind, enabled: bool, entries: &[StepLogprob]) -> Value {
    match kind {
        _ if !enabled || entries.is_empty() => Value::Null,
        Kind::Chat => json!({"content": entries.iter().map(StepLogprob::chat).collect::<Vec<_>>()}),
        Kind::Text => text_logprobs(entries),
    }
}

/// Drains `steps` into text, finish, token counts and logprobs.
pub(crate) fn collect_steps(
    steps: &mpsc::Receiver<Step>,
    parser: Option<&ResponseParser>,
    tools: bool,
    thinking: bool,
    forced_prefix: &str,
) -> Option<(String, Finish, usize, usize, usize, Vec<StepLogprob>)> {
    let mut text = forced_prefix.to_string();
    let mut reasoning = 0usize;
    let mut stream = parser.map(|p| p.stream(tools, thinking));
    let mut events = Vec::new();
    let mut seen = 0usize;
    let mut logprobs = Vec::new();
    if !forced_prefix.is_empty()
        && let Some(s) = &mut stream
    {
        feed_stream(
            s,
            Some(0),
            forced_prefix,
            false,
            &mut events,
            &mut reasoning,
        );
        events.clear();
    }
    while let Ok(step) = steps.recv() {
        if let Step::Logprob(lp) = step {
            logprobs.push(lp);
            continue;
        }
        let (tok, piece, end) = next_step(step, &mut seen);
        if let Some(s) = &mut stream {
            events.clear();
            feed_stream(s, tok, &piece, end.is_some(), &mut events, &mut reasoning);
        }
        text += &piece;
        if let Some((finish, tokens, cached)) = end {
            if finish == Finish::Stop
                && stream
                    .as_ref()
                    .is_some_and(|s| s.unclosed_initial_thinking())
            {
                reasoning = 0;
            }
            return Some((text, finish, tokens, reasoning, cached, logprobs));
        }
    }
    None
}

/// Feeds one token's text to `stream` and updates reasoning count.
pub(crate) fn feed_stream(
    stream: &mut ResponseStream<'_>,
    token: Option<usize>,
    text: &str,
    done: bool,
    events: &mut Vec<ResponseEvent>,
    reasoning: &mut usize,
) {
    if let Some(id) = token
        && (!done || !text.is_empty())
    {
        stream.push_for(id, text, events);
    }
    if done {
        stream.finish(events);
    }
    *reasoning = stream.reasoning_tokens();
}
