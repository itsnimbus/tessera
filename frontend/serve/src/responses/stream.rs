//! Whole and streamed execution for `/v1/responses`.

use super::{ResponseStore, Started, StoredResponse, next_id};
use crate::answer::{
    check_call_name, check_calls, collect_steps, feed_stream, format_args, missing_call,
    next_call_id, next_step,
};
use crate::http::Response;
use crate::wire::{Refusal, refuse};
use serde_json::{Value, json};
use std::sync::mpsc;
use tessera_chat::{ResponseEvent, ToolCall};
use tessera_tasks::api::{Finish, ToolChoice};

/// Echoed metadata for one OpenAI response object.
pub(super) struct Meta {
    pub(super) id: String,
    pub(super) created_at: u64,
    pub(super) model: String,
    pub(super) instructions: Option<String>,
    pub(super) previous_response_id: Option<String>,
    pub(super) max_output_tokens: Option<usize>,
    pub(super) parallel_tool_calls: bool,
    pub(super) reasoning: Value,
    pub(super) store_flag: bool,
    pub(super) temperature: f32,
    pub(super) top_p: f32,
    pub(super) text: Value,
    pub(super) tool_choice: Value,
    pub(super) tools: Vec<Value>,
    pub(super) truncation: String,
    pub(super) metadata: Value,
    pub(super) input_tokens: usize,
    pub(super) input_items: Vec<Value>,
}

impl Meta {
    pub(super) fn body(
        &self,
        status: &str,
        output: Vec<Value>,
        usage: Option<(usize, usize, usize)>,
        incomplete: Option<&str>,
        error: Option<Value>,
    ) -> Value {
        let usage = usage.map(|(out, reason, cached)| {
            json!({
                "input_tokens": self.input_tokens,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": out,
                "output_tokens_details": {"reasoning_tokens": reason},
                "total_tokens": self.input_tokens + out,
            })
        });
        let incomplete_details = incomplete.map(|r| json!({"reason": r}));
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": error,
            "incomplete_details": incomplete_details,
            "instructions": self.instructions,
            "max_output_tokens": self.max_output_tokens,
            "model": self.model,
            "output": output,
            "parallel_tool_calls": self.parallel_tool_calls,
            "previous_response_id": self.previous_response_id,
            "reasoning": self.reasoning,
            "store": self.store_flag,
            "temperature": self.temperature,
            "text": self.text,
            "tool_choice": self.tool_choice,
            "tools": self.tools,
            "top_p": self.top_p,
            "truncation": self.truncation,
            "usage": usage,
            "metadata": self.metadata,
        })
    }

    pub(super) fn save(&self, store: &dyn ResponseStore, response: &Value) -> Result<(), Refusal> {
        if !self.store_flag {
            return Ok(());
        }
        let record = StoredResponse {
            id: self.id.clone(),
            response: response.clone(),
            input_items: self.input_items.clone(),
        };
        store
            .save(record)
            .map_err(|e| refuse(500, format!("store error: {e}"), None))
    }
}

/// Formats one parsed tool call as a Responses item.
fn call_item(tc: &ToolCall) -> Value {
    let call_id = tc.id.clone().unwrap_or_else(next_call_id);
    let args = format_args(&tc.function.arguments);
    json!({
        "id": next_id("fc"),
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": tc.function.name,
        "arguments": args,
    })
}

/// Maps engine finish state to Responses status and reason.
fn status_of(finish: Finish) -> (&'static str, Option<&'static str>) {
    match finish {
        Finish::Stop => ("completed", None),
        Finish::Length => ("incomplete", Some("max_output_tokens")),
    }
}

/// Builds final output items for a non-streamed response.
fn output_items(started: &Started, text: &str) -> Result<Vec<Value>, Refusal> {
    let Some(parser) = &started.parser else {
        return Ok(vec![json!({
            "id": next_id("msg"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })]);
    };
    let parsed = parser.parse(text, started.tools_on, started.thinking);
    let limit = match started.parallel_tools {
        true => parsed.tool_calls.len(),
        false => 1.min(parsed.tool_calls.len()),
    };
    let chosen = &parsed.tool_calls[..limit];
    check_calls(&started.tool_choice, &started.allowed_tools, chosen)?;
    let mut out = Vec::new();
    if !parsed.reasoning.is_empty() {
        out.push(json!({
            "id": next_id("rs"),
            "type": "reasoning",
            "status": "completed",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": parsed.reasoning}],
        }));
    }
    if !parsed.content.is_empty() || (chosen.is_empty() && out.is_empty()) {
        out.push(json!({
            "id": next_id("msg"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": parsed.content, "annotations": []}],
        }));
    }
    for tc in chosen {
        out.push(call_item(tc));
    }
    Ok(out)
}

/// Completes a non-streamed response and saves it when requested.
pub(super) fn whole(started: Started) -> Response {
    let Some((text, finish, tokens, reasoning, cached, _)) = collect_steps(
        &started.steps,
        started.parser.as_ref(),
        started.tools_on,
        started.thinking,
        &started.forced_prefix,
    ) else {
        return refuse(500, "the inference worker stopped", None).into();
    };
    let output = match output_items(&started, &text) {
        Ok(o) => o,
        Err(e) => return e.into(),
    };
    let (status, incomplete) = status_of(finish);
    let usage = Some((tokens, reasoning.min(tokens), cached));
    let body = started.meta.body(status, output, usage, incomplete, None);
    if let Err(e) = started.meta.save(&*started.store, &body) {
        return e.into();
    }
    Response::json(200, &body)
}

/// Active output item state during SSE streaming.
enum OpenItem {
    Reasoning {
        id: String,
        index: usize,
        text: String,
    },
    Message {
        id: String,
        index: usize,
        text: String,
    },
    Call {
        id: String,
        call_id: String,
        name: String,
        index: usize,
        args: String,
    },
}

/// Explicit state machine for Responses SSE output items.
pub(super) struct Emitter {
    seq: u64,
    open: Option<OpenItem>,
    pub(super) output: Vec<Value>,
    pub(super) calls: usize,
    suppress_call: bool,
    pending_text: Vec<String>,
    parallel_tools: bool,
    tool_choice: ToolChoice,
    allowed_tools: Vec<String>,
}

impl Emitter {
    pub(super) fn new(
        parallel_tools: bool,
        tool_choice: ToolChoice,
        allowed_tools: Vec<String>,
    ) -> Self {
        Self {
            seq: 0,
            open: None,
            output: Vec::new(),
            calls: 0,
            suppress_call: false,
            pending_text: Vec::new(),
            parallel_tools,
            tool_choice,
            allowed_tools,
        }
    }

    pub(super) fn send(&mut self, out: &mpsc::Sender<String>, kind: &str, mut body: Value) -> bool {
        if let Value::Object(ref mut m) = body {
            m.insert("type".into(), json!(kind));
            m.insert("sequence_number".into(), json!(self.seq));
        }
        self.seq += 1;
        out.send(format!("event: {kind}\ndata: {body}")).is_ok()
    }

    pub(super) fn close(&mut self, out: &mpsc::Sender<String>) -> bool {
        let Some(open) = self.open.take() else {
            return true;
        };
        let (index, item) = match open {
            OpenItem::Reasoning { id, index, text } => {
                if !self.close_part(out, &id, index, true, &text) {
                    return false;
                }
                let part = json!({"type": "reasoning_text", "text": text});
                let item = json!({
                    "id": id, "type": "reasoning", "status": "completed",
                    "summary": [], "content": [part],
                });
                (index, item)
            }
            OpenItem::Message { id, index, text } => {
                if !self.close_part(out, &id, index, false, &text) {
                    return false;
                }
                let part = json!({"type": "output_text", "text": text, "annotations": []});
                let item = json!({
                    "id": id, "type": "message", "status": "completed",
                    "role": "assistant", "content": [part],
                });
                (index, item)
            }
            OpenItem::Call {
                id,
                call_id,
                name,
                index,
                args,
            } => {
                let done = json!({"item_id": id, "output_index": index, "arguments": args});
                if !self.send(out, "response.function_call_arguments.done", done) {
                    return false;
                }
                let item = json!({
                    "id": id, "type": "function_call", "status": "completed",
                    "call_id": call_id, "name": name, "arguments": args,
                });
                (index, item)
            }
        };
        self.output.push(item.clone());
        self.send(
            out,
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        )
    }

    fn close_part(
        &mut self,
        out: &mpsc::Sender<String>,
        id: &str,
        index: usize,
        reasoning: bool,
        text: &str,
    ) -> bool {
        let (done_ev, part) = if reasoning {
            (
                "response.reasoning_text.done",
                json!({"type": "reasoning_text", "text": text}),
            )
        } else {
            (
                "response.output_text.done",
                json!({"type": "output_text", "text": text, "annotations": []}),
            )
        };
        let text_done =
            json!({"item_id": id, "output_index": index, "content_index": 0, "text": text});
        if !self.send(out, done_ev, text_done) {
            return false;
        }
        let part_done =
            json!({"item_id": id, "output_index": index, "content_index": 0, "part": part});
        self.send(out, "response.content_part.done", part_done)
    }

    fn push_part(&mut self, out: &mpsc::Sender<String>, reasoning: bool, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        let matches_open = match &self.open {
            Some(OpenItem::Reasoning { .. }) => reasoning,
            Some(OpenItem::Message { .. }) => !reasoning,
            _ => false,
        };
        if !matches_open {
            if !self.close(out) {
                return false;
            }
            let index = self.output.len();
            let (id, item, part, next) = if reasoning {
                let id = next_id("rs");
                let item = json!({
                    "id": id, "type": "reasoning", "status": "in_progress",
                    "summary": [], "content": [],
                });
                let part = json!({"type": "reasoning_text", "text": ""});
                (
                    id.clone(),
                    item,
                    part,
                    OpenItem::Reasoning {
                        id,
                        index,
                        text: String::new(),
                    },
                )
            } else {
                let id = next_id("msg");
                let item = json!({
                    "id": id, "type": "message", "status": "in_progress",
                    "role": "assistant", "content": [],
                });
                let part = json!({"type": "output_text", "text": "", "annotations": []});
                (
                    id.clone(),
                    item,
                    part,
                    OpenItem::Message {
                        id,
                        index,
                        text: String::new(),
                    },
                )
            };
            if !self.send(
                out,
                "response.output_item.added",
                json!({"output_index": index, "item": item}),
            ) {
                return false;
            }
            let added =
                json!({"item_id": id, "output_index": index, "content_index": 0, "part": part});
            if !self.send(out, "response.content_part.added", added) {
                return false;
            }
            self.open = Some(next);
        }
        let (ev_name, id, index) = match self.open.as_mut() {
            Some(OpenItem::Reasoning { id, index, text }) => {
                text.push_str(delta);
                ("response.reasoning_text.delta", id.clone(), *index)
            }
            Some(OpenItem::Message { id, index, text }) => {
                text.push_str(delta);
                ("response.output_text.delta", id.clone(), *index)
            }
            _ => return true,
        };
        let chunk =
            json!({"item_id": id, "output_index": index, "content_index": 0, "delta": delta});
        self.send(out, ev_name, chunk)
    }

    fn flush_held(&mut self, out: &mpsc::Sender<String>) -> bool {
        let held = std::mem::take(&mut self.pending_text);
        for chunk in held {
            if !self.push_part(out, false, &chunk) {
                return false;
            }
        }
        true
    }

    fn open_call(&mut self, out: &mpsc::Sender<String>, call_id: String, name: String) -> bool {
        if !self.close(out) {
            return false;
        }
        let id = next_id("fc");
        let index = self.output.len();
        let item = json!({
            "id": id, "type": "function_call", "status": "in_progress",
            "call_id": call_id, "name": name, "arguments": "",
        });
        if !self.send(
            out,
            "response.output_item.added",
            json!({"output_index": index, "item": item}),
        ) {
            return false;
        }
        self.open = Some(OpenItem::Call {
            id,
            call_id,
            name,
            index,
            args: String::new(),
        });
        true
    }

    fn push_args(&mut self, out: &mpsc::Sender<String>, delta: &str) -> bool {
        if delta.is_empty() {
            return true;
        }
        let Some(OpenItem::Call {
            id, index, args, ..
        }) = self.open.as_mut()
        else {
            return true;
        };
        args.push_str(delta);
        let (id, index) = (id.clone(), *index);
        self.send(
            out,
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": index, "delta": delta}),
        )
    }

    pub(super) fn handle(
        &mut self,
        out: &mpsc::Sender<String>,
        ev: ResponseEvent,
    ) -> Result<bool, Refusal> {
        let forced = self.tool_choice != ToolChoice::Auto;
        match ev {
            ResponseEvent::Reasoning(s) => Ok(self.push_part(out, true, &s)),
            ResponseEvent::Content(s) => {
                if forced && self.calls == 0 {
                    self.pending_text.push(s);
                    return Ok(true);
                }
                Ok(self.push_part(out, false, &s))
            }
            ResponseEvent::ToolCall(tc) => {
                if !self.parallel_tools && self.calls > 0 {
                    return Ok(true);
                }
                check_call_name(&self.tool_choice, &self.allowed_tools, &tc.function.name)?;
                if self.calls == 0 && !self.flush_held(out) {
                    return Ok(false);
                }
                self.calls += 1;
                let call_id = tc.id.unwrap_or_else(next_call_id);
                let args = format_args(&tc.function.arguments);
                if !self.open_call(out, call_id, tc.function.name) || !self.push_args(out, &args) {
                    return Ok(false);
                }
                Ok(self.close(out))
            }
            ResponseEvent::ToolCallStart { id, name, .. } => {
                if !self.parallel_tools && self.calls > 0 {
                    self.suppress_call = true;
                    return Ok(true);
                }
                check_call_name(&self.tool_choice, &self.allowed_tools, &name)?;
                if self.calls == 0 && !self.flush_held(out) {
                    return Ok(false);
                }
                self.suppress_call = false;
                self.calls += 1;
                let call_id = id.unwrap_or_else(next_call_id);
                Ok(self.open_call(out, call_id, name))
            }
            ResponseEvent::ToolCallArgs(raw) => {
                if self.suppress_call {
                    return Ok(true);
                }
                Ok(self.push_args(out, &raw))
            }
            ResponseEvent::ToolCallEnd => {
                let suppressed = std::mem::replace(&mut self.suppress_call, false);
                if suppressed {
                    return Ok(true);
                }
                Ok(self.close(out))
            }
        }
    }
}

fn emit_fail(
    started: &Started,
    emit: &mut Emitter,
    out: &mpsc::Sender<String>,
    usage: Option<(usize, usize, usize)>,
    msg: &str,
) {
    let err = Some(json!({"code": "server_error", "message": msg}));
    let fail = started
        .meta
        .body("failed", emit.output.clone(), usage, None, err);
    let _ = emit.send(out, "response.failed", json!({"response": fail}));
}

/// Streams generation steps as OpenAI Responses SSE events.
pub(super) fn forward(started: Started, out: &mpsc::Sender<String>) {
    let mut emit = Emitter::new(
        started.parallel_tools,
        started.tool_choice.clone(),
        started.allowed_tools.clone(),
    );
    let initial = started
        .meta
        .body("in_progress", Vec::new(), None, None, None);
    if !emit.send(out, "response.created", json!({"response": initial}))
        || !emit.send(out, "response.in_progress", json!({"response": initial}))
    {
        return;
    }
    let mut stream = started
        .parser
        .as_ref()
        .map(|p| p.stream(started.tools_on, started.thinking));
    let mut events = Vec::new();
    let mut reasoning = 0usize;
    let mut seen = 0usize;
    if !started.forced_prefix.is_empty()
        && let Some(s) = &mut stream
    {
        feed_stream(
            s,
            Some(0),
            &started.forced_prefix,
            false,
            &mut events,
            &mut reasoning,
        );
    }
    while let Ok(step) = started.steps.recv() {
        let (tok, piece, end) = next_step(step, &mut seen);
        if let Some(s) = &mut stream {
            feed_stream(s, tok, &piece, end.is_some(), &mut events, &mut reasoning);
        } else if !piece.is_empty() {
            events.push(ResponseEvent::Content(piece));
        }
        for ev in events.drain(..) {
            match emit.handle(out, ev) {
                Ok(true) => {}
                Ok(false) => return,
                Err(err) => {
                    emit_fail(&started, &mut emit, out, None, &err.message);
                    return;
                }
            }
        }
        if let Some((finish, tokens, cached)) = end {
            if !emit.close(out) {
                return;
            }
            if started.tool_choice != ToolChoice::Auto && emit.calls == 0 {
                let err = missing_call(&started.tool_choice);
                emit_fail(&started, &mut emit, out, None, &err.message);
                return;
            }
            let (status, incomplete) = status_of(finish);
            if finish == Finish::Stop
                && stream
                    .as_ref()
                    .is_some_and(|s| s.unclosed_initial_thinking())
            {
                reasoning = 0;
            }
            let usage = Some((tokens, reasoning.min(tokens), cached));
            let body = started
                .meta
                .body(status, emit.output.clone(), usage, incomplete, None);
            if let Err(err) = started.meta.save(&*started.store, &body) {
                emit_fail(&started, &mut emit, out, usage, &err.message);
                return;
            }
            let done_ev = match finish {
                Finish::Stop => "response.completed",
                Finish::Length => "response.incomplete",
            };
            let _ = emit.send(out, done_ev, json!({"response": body}));
            return;
        }
    }
    emit_fail(
        &started,
        &mut emit,
        out,
        None,
        "the inference worker stopped",
    );
}
