//! OpenAI `/v1/responses` routes, whole, streamed, and stored.

#[cfg(test)]
mod responses_test;
mod stream;

use crate::answer::{ask, budget, force_prefix, sampling};
use crate::http::{Body, Request, Response};
use crate::wire::{self, Bag, Bagged, Refusal, bad, paths, refuse};
use crate::{Model, Slot, with_model};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::error::Error;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, mpsc};
use stream::Meta;
use tessera_chat::{FunctionCall, Message, RenderOptions, ResponseParser, ToolCall};
use tessera_engine::Ask;
use tessera_tasks::api::{Format, Params, Refused, Step, ToolChoice};

/// Error returned by a response store backend.
pub type StoreError = Box<dyn Error + Send + Sync>;

/// One stored response and its accumulated input items.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredResponse {
    pub id: String,
    pub response: Value,
    pub input_items: Vec<Value>,
}

/// Pluggable backend for `/v1/responses` session storage.
pub trait ResponseStore: Send + Sync {
    /// Saves or replaces a record by `record.id`.
    fn save(&self, record: StoredResponse) -> Result<(), StoreError>;

    /// Returns the stored record for `id`, if present.
    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError>;

    /// Removes the record for `id` and reports presence.
    fn delete(&self, id: &str) -> Result<bool, StoreError>;
}

/// In-memory response store for one server process.
#[derive(Default)]
pub(crate) struct MemoryStore {
    entries: RwLock<HashMap<String, StoredResponse>>,
}

impl ResponseStore for MemoryStore {
    fn save(&self, record: StoredResponse) -> Result<(), StoreError> {
        let mut map = self
            .entries
            .write()
            .map_err(|_| "response store lock poisoned")?;
        map.insert(record.id.clone(), record);
        Ok(())
    }

    fn get(&self, id: &str) -> Result<Option<StoredResponse>, StoreError> {
        let map = self
            .entries
            .read()
            .map_err(|_| "response store lock poisoned")?;
        Ok(map.get(id).cloned())
    }

    fn delete(&self, id: &str) -> Result<bool, StoreError> {
        let mut map = self
            .entries
            .write()
            .map_err(|_| "response store lock poisoned")?;
        Ok(map.remove(id).is_some())
    }
}

/// Generates a process-unique id with `prefix`.
pub(super) fn next_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{:x}{n:x}", wire::now())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    Items(Vec<Value>),
}

#[derive(Deserialize)]
struct ToolDef {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    parameters: Option<Value>,
    #[serde(default)]
    strict: Option<bool>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
struct ReasoningSpec {
    #[serde(default)]
    effort: Option<String>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum TextFormat {
    Text {
        #[serde(flatten)]
        extra: Bag,
    },
    JsonObject {
        #[serde(flatten)]
        extra: Bag,
    },
    JsonSchema {
        name: String,
        schema: Value,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        strict: Option<bool>,
        #[serde(flatten)]
        extra: Bag,
    },
}

#[derive(Deserialize)]
struct TextSpec {
    #[serde(default)]
    format: Option<TextFormat>,
    #[serde(default)]
    verbosity: Option<String>,
    #[serde(flatten)]
    extra: Bag,
}

#[derive(Deserialize)]
struct Create {
    input: Input,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    store: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<ToolDef>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    reasoning: Option<ReasoningSpec>,
    #[serde(default)]
    text: Option<TextSpec>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    truncation: Option<String>,
    #[serde(default)]
    background: Option<bool>,
    #[serde(default, rename = "include")]
    _include: Option<Vec<String>>,
    #[serde(flatten)]
    extra: Bag,
}

impl Bagged for Create {
    fn bags(&self) -> (&Bag, Vec<String>) {
        let mut nested = Vec::new();
        if let Some(tools) = &self.tools {
            for (i, t) in tools.iter().enumerate() {
                nested.extend(paths(&format!("tools[{i}]"), &t.extra));
            }
        }
        if let Some(r) = &self.reasoning {
            nested.extend(paths("reasoning", &r.extra));
        }
        if let Some(t) = &self.text {
            nested.extend(paths("text", &t.extra));
            if let Some(f) = &t.format {
                let bag = match f {
                    TextFormat::Text { extra } | TextFormat::JsonObject { extra } => extra,
                    TextFormat::JsonSchema { extra, .. } => extra,
                };
                nested.extend(paths("text.format", bag));
            }
        }
        (&self.extra, nested)
    }
}

/// Validates and extracts plain text from content parts.
fn part_text(parts: &[Value], param: &'static str) -> Result<String, Refusal> {
    let mut out = String::new();
    for part in parts {
        let Some(obj) = part.as_object() else {
            return Err(bad("content part must be an object", param));
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "input_text" | "output_text" | "text" | "reasoning_text" | "summary_text" => {
                let s = obj
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad("content part missing `text`", param))?;
                out.push_str(s);
            }
            "refusal" => {
                let s = obj
                    .get("refusal")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad("refusal part missing `refusal`", param))?;
                out.push_str(s);
            }
            _ => {
                return Err(bad(
                    format!("unsupported content part type `{kind}`"),
                    param,
                ));
            }
        }
    }
    Ok(out)
}

/// Normalizes one message item into canonical OpenAI JSON.
fn norm_message(mut obj: Map<String, Value>) -> Result<Value, Refusal> {
    let role = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("message item missing `role`", "input"))?
        .to_string();
    if !matches!(role.as_str(), "user" | "assistant" | "system" | "developer") {
        return Err(bad(format!("unsupported message role `{role}`"), "input"));
    }
    let part_kind = if role == "assistant" {
        "output_text"
    } else {
        "input_text"
    };
    let content = match obj.get("content") {
        Some(Value::String(s)) => json!([{"type": part_kind, "text": s}]),
        Some(Value::Array(parts)) => {
            let _ = part_text(parts, "input")?;
            Value::Array(parts.clone())
        }
        _ => return Err(bad("message content must be string or array", "input")),
    };
    obj.entry("id".to_string())
        .or_insert_with(|| json!(next_id("msg")));
    obj.insert("type".into(), json!("message"));
    obj.insert("content".into(), content);
    Ok(Value::Object(obj))
}

/// Normalizes one input item into canonical OpenAI JSON.
fn norm_item(item: Value) -> Result<Value, Refusal> {
    let Value::Object(mut obj) = item else {
        return Err(bad("input item must be an object", "input"));
    };
    let kind = obj
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| obj.contains_key("role").then(|| "message".into()))
        .ok_or_else(|| bad("input item missing `type`", "input"))?;
    match kind.as_str() {
        "message" => norm_message(obj),
        "function_call" => {
            if obj.get("call_id").and_then(Value::as_str).is_none() {
                return Err(bad("function_call missing `call_id`", "input"));
            }
            if obj.get("name").and_then(Value::as_str).is_none() {
                return Err(bad("function_call missing `name`", "input"));
            }
            let raw = obj.get("arguments").cloned().unwrap_or_else(|| json!("{}"));
            let parsed = wire::parse_args(raw.clone()).map_err(|e| bad(e.message, "input"))?;
            let args = match raw {
                Value::String(s) => s,
                _ => serde_json::to_string(&parsed).unwrap_or_else(|_| "{}".into()),
            };
            obj.entry("id".to_string())
                .or_insert_with(|| json!(next_id("fc")));
            obj.insert("arguments".into(), Value::String(args));
            Ok(Value::Object(obj))
        }
        "function_call_output" => {
            if obj.get("call_id").and_then(Value::as_str).is_none() {
                return Err(bad("function_call_output missing `call_id`", "input"));
            }
            match obj.get("output") {
                Some(Value::String(_)) => {}
                Some(Value::Array(parts)) => {
                    let _ = part_text(parts, "input")?;
                }
                _ => return Err(bad("function_call_output missing `output`", "input")),
            }
            obj.entry("id".to_string())
                .or_insert_with(|| json!(next_id("fco")));
            Ok(Value::Object(obj))
        }
        "reasoning" => {
            obj.entry("id".to_string())
                .or_insert_with(|| json!(next_id("rs")));
            Ok(Value::Object(obj))
        }
        other => Err(bad(
            format!("unsupported input item type `{other}`"),
            "input",
        )),
    }
}

/// Normalizes request `input` into canonical item objects.
fn normalize_input(input: Input) -> Result<Vec<Value>, Refusal> {
    match input {
        Input::Text(s) => Ok(vec![json!({
            "id": next_id("msg"),
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": s}],
        })]),
        Input::Items(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(norm_item(item)?);
            }
            Ok(out)
        }
    }
}

/// Extracts text from a reasoning item's content or summary.
fn reasoning_text(obj: &Map<String, Value>) -> Result<String, Refusal> {
    if let Some(Value::Array(parts)) = obj.get("content") {
        let text = part_text(parts, "input")?;
        if !text.is_empty() {
            return Ok(text);
        }
    }
    if let Some(Value::Array(parts)) = obj.get("summary") {
        return part_text(parts, "input");
    }
    Ok(String::new())
}

/// Accumulates adjacent assistant items into one template message.
#[derive(Default)]
struct Pending {
    text: String,
    reasoning: String,
    calls: Vec<ToolCall>,
    active: bool,
}

impl Pending {
    fn flush(&mut self, out: &mut Vec<Message>) {
        if !self.active {
            return;
        }
        let text = std::mem::take(&mut self.text);
        let reasoning = std::mem::take(&mut self.reasoning);
        let calls = std::mem::take(&mut self.calls);
        let content = (!text.is_empty() || calls.is_empty()).then_some(text);
        let reasoning = (!reasoning.is_empty()).then_some(reasoning);
        let tool_calls = (!calls.is_empty()).then_some(calls);
        out.push(Message {
            role: "assistant".into(),
            content,
            parts: None,
            reasoning,
            tool_calls,
            tool_call_id: None,
            name: None,
        });
        self.active = false;
    }
}

/// Converts instructions and OpenAI items into template messages.
fn to_messages(instructions: Option<&str>, items: &[Value]) -> Result<Vec<Message>, Refusal> {
    let mut out = Vec::new();
    if let Some(sys) = instructions
        && !sys.is_empty()
    {
        out.push(Message::text("system", sys));
    }
    let mut pending = Pending::default();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "reasoning" => {
                let text = reasoning_text(obj)?;
                if !text.is_empty() {
                    if !pending.calls.is_empty() || !pending.text.is_empty() {
                        pending.flush(&mut out);
                    }
                    pending.reasoning.push_str(&text);
                    pending.active = true;
                }
            }
            "message" => {
                let role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
                let text = match obj.get("content") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(parts)) => part_text(parts, "input")?,
                    _ => String::new(),
                };
                if role == "assistant" {
                    if !pending.calls.is_empty() {
                        pending.flush(&mut out);
                    }
                    pending.text.push_str(&text);
                    pending.active = true;
                } else {
                    pending.flush(&mut out);
                    let mapped = if role == "developer" { "system" } else { role };
                    out.push(Message::text(mapped, text));
                }
            }
            "function_call" => {
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let raw = obj.get("arguments").cloned().unwrap_or_else(|| json!("{}"));
                let arguments = wire::parse_args(raw).map_err(|e| bad(e.message, "input"))?;
                pending.calls.push(ToolCall {
                    id: Some(call_id),
                    kind: "function".into(),
                    function: FunctionCall { name, arguments },
                });
                pending.active = true;
            }
            "function_call_output" => {
                pending.flush(&mut out);
                let call_id = obj
                    .get("call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let body = match obj.get("output") {
                    Some(Value::String(s)) => s.clone(),
                    Some(Value::Array(parts)) => part_text(parts, "input")?,
                    _ => String::new(),
                };
                out.push(Message {
                    role: "tool".into(),
                    content: Some(body),
                    parts: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: Some(call_id),
                    name: None,
                });
            }
            _ => {}
        }
    }
    pending.flush(&mut out);
    Ok(out)
}

struct ParsedTools {
    template: Vec<Value>,
    echoed: Vec<Value>,
    names: Vec<String>,
}

/// Validates tools into template schemas and echoed definitions.
fn parse_tools(given: Option<Vec<ToolDef>>) -> Result<ParsedTools, Refusal> {
    let mut template = Vec::new();
    let mut echoed = Vec::new();
    let mut names = Vec::new();
    for tool in given.unwrap_or_default() {
        if tool.kind != "function" {
            return Err(bad("only \"function\" tools are supported", "tools"));
        }
        let name = tool
            .name
            .filter(|n| !n.trim().is_empty())
            .ok_or_else(|| bad("tool function name is empty", "tools"))?;
        let mut func = Map::new();
        func.insert("name".into(), Value::String(name.clone()));
        let mut wire_tool = Map::new();
        wire_tool.insert("type".into(), json!("function"));
        wire_tool.insert("name".into(), Value::String(name.clone()));
        if let Some(desc) = tool.description {
            func.insert("description".into(), Value::String(desc.clone()));
            wire_tool.insert("description".into(), Value::String(desc));
        }
        if let Some(params) = tool.parameters {
            func.insert("parameters".into(), params.clone());
            wire_tool.insert("parameters".into(), params);
        }
        if let Some(strict) = tool.strict {
            wire_tool.insert("strict".into(), Value::Bool(strict));
        }
        template.push(json!({"type": "function", "function": Value::Object(func)}));
        echoed.push(Value::Object(wire_tool));
        names.push(name);
    }
    Ok(ParsedTools {
        template,
        echoed,
        names,
    })
}

/// Resolves Responses API `tool_choice` into engine policy.
fn resolve_choice(
    choice: Option<Value>,
    names: &[String],
) -> Result<(bool, ToolChoice, Value), Refusal> {
    let Some(val) = choice else {
        return Ok((true, ToolChoice::Auto, json!("auto")));
    };
    if let Some(mode) = val.as_str() {
        return match mode {
            "auto" => Ok((true, ToolChoice::Auto, val)),
            "none" => Ok((false, ToolChoice::Auto, val)),
            "required" if names.is_empty() => Err(bad(
                "`tool_choice` \"required\" needs at least one tool",
                "tool_choice",
            )),
            "required" => Ok((true, ToolChoice::Required, val)),
            _ => Err(bad(
                "`tool_choice` must be \"auto\", \"none\", \"required\", or a function object",
                "tool_choice",
            )),
        };
    }
    let Some(obj) = val.as_object() else {
        return Err(bad(
            "`tool_choice` must be a string or function object",
            "tool_choice",
        ));
    };
    let kind = obj.get("type").and_then(Value::as_str);
    let name = obj.get("name").and_then(Value::as_str);
    let extra = obj.keys().any(|k| k != "type" && k != "name");
    if kind != Some("function") || name.is_none_or(|n| n.trim().is_empty()) || extra {
        return Err(bad(
            "`tool_choice` object must be `{\"type\": \"function\", \"name\": ...}`",
            "tool_choice",
        ));
    }
    let name = name.unwrap();
    if !names.iter().any(|t| t == name) {
        return Err(bad(
            format!("tool `{name}` is not in `tools`"),
            "tool_choice",
        ));
    }
    Ok((true, ToolChoice::Function(name.to_string()), val))
}

/// Extracts structured output format and echoed `text` field.
fn parse_text(spec: Option<TextSpec>) -> (Option<Format>, Value) {
    let Some(spec) = spec else {
        return (None, json!({"format": {"type": "text"}}));
    };
    let (format, echoed_fmt) = match spec.format {
        None | Some(TextFormat::Text { .. }) => (None, json!({"type": "text"})),
        Some(TextFormat::JsonObject { .. }) => {
            (Some(Format::Object), json!({"type": "json_object"}))
        }
        Some(TextFormat::JsonSchema {
            name,
            schema,
            description,
            strict,
            ..
        }) => {
            let mut m = Map::new();
            m.insert("type".into(), json!("json_schema"));
            m.insert("name".into(), Value::String(name));
            m.insert("schema".into(), schema.clone());
            if let Some(d) = description {
                m.insert("description".into(), Value::String(d));
            }
            if let Some(s) = strict {
                m.insert("strict".into(), Value::Bool(s));
            }
            (Some(Format::Schema(schema)), Value::Object(m))
        }
    };
    let mut out = Map::new();
    out.insert("format".into(), echoed_fmt);
    if let Some(v) = spec.verbosity {
        out.insert("verbosity".into(), Value::String(v));
    }
    (format, Value::Object(out))
}

struct Started {
    meta: Meta,
    stream: bool,
    parser: Option<ResponseParser>,
    tools_on: bool,
    thinking: bool,
    parallel_tools: bool,
    tool_choice: ToolChoice,
    allowed_tools: Vec<String>,
    forced_prefix: String,
    steps: mpsc::Receiver<Step>,
    store: Arc<dyn ResponseStore>,
}

/// Starts one `/v1/responses` generation.
fn start(
    model: &Model,
    store: Arc<dyn ResponseStore>,
    body: &[u8],
    ask: Option<Ask>,
) -> Result<Started, Refusal> {
    let req: Create = wire::parse(model, body)?;
    if req.background == Some(true) {
        return Err(bad("`background` mode is not supported", "background"));
    }
    let truncation = match req.truncation.as_deref() {
        None | Some("disabled") => "disabled".to_string(),
        Some("auto") => "auto".to_string(),
        Some(_) => {
            return Err(bad(
                "`truncation` must be \"disabled\" or \"auto\"",
                "truncation",
            ));
        }
    };
    let metadata = match req.metadata {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(m)) => Value::Object(m),
        Some(_) => return Err(bad("`metadata` must be a JSON object", "metadata")),
    };
    let mut input_items = Vec::new();
    if let Some(prev_id) = &req.previous_response_id {
        let prev = store
            .get(prev_id)
            .map_err(|e| refuse(500, format!("store error: {e}"), None))?
            .ok_or_else(|| {
                bad(
                    format!("Previous response with id `{prev_id}` not found."),
                    "previous_response_id",
                )
            })?;
        input_items.extend(prev.input_items);
        if let Some(Value::Array(out)) = prev.response.get("output") {
            input_items.extend(out.iter().cloned());
        }
    }
    input_items.extend(normalize_input(req.input)?);
    if input_items.is_empty() {
        return Err(bad("`input` must not be empty", "input"));
    }
    let tools = parse_tools(req.tools)?;
    let (allow_tools, tool_choice, echoed_choice) = resolve_choice(req.tool_choice, &tools.names)?;
    let (format, echoed_text) = parse_text(req.text);
    if tool_choice != ToolChoice::Auto && format.is_some() {
        return Err(bad(
            "`tool_choice` cannot force a tool call with `text.format`",
            "tool_choice",
        ));
    }
    let chat = model
        .chat
        .as_ref()
        .ok_or_else(|| bad("the model has no chat template", "input"))?;
    let generator = model
        .generator
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not generate text", None))?;
    let parser = chat.response().cloned();
    let active_tools: &[Value] = if allow_tools { &tools.template } else { &[] };
    if !active_tools.is_empty() && parser.as_ref().is_none_or(|p| !p.supports_tools()) {
        return Err(bad("this model does not support tool calling", "tools"));
    }
    let sampling = sampling(req.temperature, req.top_p, req.top_k, req.min_p, req.seed)?;
    let effort = req.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    let summary = req.reasoning.as_ref().and_then(|r| r.summary.clone());
    let think = (effort == Some("none")).then_some(false);
    let msgs = to_messages(req.instructions.as_deref(), &input_items)?;
    let options = RenderOptions {
        think,
        clear_thinking: None,
        reasoning_effort: effort,
        tools: active_tools,
    };
    let mut rendered = chat
        .render_options(&msgs, &options)
        .map_err(|e| bad(e.to_string(), "input"))?;
    let mut thinking = parser
        .as_ref()
        .is_some_and(|p| p.starts_thinking(&rendered));
    let (forced_prefix, guide_choice) = force_prefix(
        model,
        parser.as_ref(),
        &mut rendered,
        &mut thinking,
        &tool_choice,
    )?;
    let prompt = model
        .tokens
        .encode(&rendered)
        .map_err(|e| bad(e.to_string(), "input"))?;
    if prompt.is_empty() {
        return Err(bad("the prompt is empty", "input"));
    }
    let max_tokens = budget(
        model,
        prompt.len(),
        req.max_output_tokens,
        "max_output_tokens",
    )?;
    let params = Params {
        max_tokens,
        format,
        raw: parser.is_some(),
        sampling,
        starts_thinking: thinking,
        tool_choice: guide_choice,
        ..Params::default()
    };
    let input_tokens = prompt.len();
    let (sink, steps) = mpsc::channel();
    let mut ask = ask;
    let each = move |step: Step| {
        let last = matches!(step, Step::Done { .. });
        let sent = sink.send(step).is_ok();
        if last || !sent {
            drop(ask.take());
        }
        sent
    };
    generator
        .generate(prompt, params, Box::new(each))
        .map_err(|e| match e.downcast_ref::<Refused>() {
            Some(why) => bad(why.0.clone(), why.1),
            None => refuse(503, e.to_string(), None),
        })?;
    let meta = Meta {
        id: next_id("resp"),
        created_at: wire::now(),
        model: model.info.name.clone(),
        instructions: req.instructions,
        previous_response_id: req.previous_response_id,
        max_output_tokens: req.max_output_tokens,
        parallel_tool_calls: req.parallel_tool_calls.unwrap_or(true),
        reasoning: json!({"effort": effort, "summary": summary}),
        store_flag: req.store.unwrap_or(true),
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        text: echoed_text,
        tool_choice: echoed_choice,
        tools: tools.echoed,
        truncation,
        metadata,
        input_tokens,
        input_items,
    };
    Ok(Started {
        meta,
        stream: req.stream,
        parser,
        tools_on: !active_tools.is_empty(),
        thinking,
        parallel_tools: req.parallel_tool_calls.unwrap_or(true),
        tool_choice,
        allowed_tools: tools.names,
        forced_prefix,
        steps,
        store,
    })
}

impl Started {
    fn respond(self) -> Response {
        if !self.stream {
            return stream::whole(self);
        }
        let (out, events) = mpsc::channel();
        std::thread::spawn(move || stream::forward(self, &out));
        Response {
            status: 200,
            body: Body::Events(events),
        }
    }
}

crate::endpoint!("POST", "/v1/responses", "tessera:response_requests_total", "Requests to /v1/responses." => |ctx| create(ctx.slot, ctx.responses.clone(), ctx.request));
crate::endpoint!(prefix "/v1/responses/" => |ctx| route_stored(&**ctx.responses, &ctx.request.method, &ctx.request.path));

/// Routes stored `/v1/responses/{id}` read and delete requests.
fn route_stored(store: &dyn ResponseStore, method: &str, path: &str) -> Option<Response> {
    type Handler = fn(&dyn ResponseStore, &str) -> Response;
    let rest = path.strip_prefix("/v1/responses/")?;
    let (raw, run): (&str, Handler) = match method {
        "GET" => rest
            .strip_suffix("/input_items")
            .map_or((rest, get), |r| (r, input_items)),
        "DELETE" => (rest, delete),
        _ => return None,
    };
    let id = crate::decode_id(raw);
    if id.is_empty() || raw.contains('/') {
        return Some(refuse(404, "no such route", None).into());
    }
    Some(run(store, &id))
}

/// Handles `POST /v1/responses`.
pub(crate) fn create(slot: &Slot, store: Arc<dyn ResponseStore>, request: &Request) -> Response {
    let started = with_model(slot, |m| start(m, store, &request.body, ask(m, request)?));
    match started {
        Ok(s) => s.respond(),
        Err(refused) => refused.into(),
    }
}

fn stored<T>(
    id: &str,
    got: Result<Option<T>, StoreError>,
    ok: impl FnOnce(T) -> Response,
) -> Response {
    match got {
        Ok(Some(v)) => ok(v),
        Ok(None) => refuse(404, format!("Response with id `{id}` not found."), None).into(),
        Err(e) => refuse(500, format!("store error: {e}"), None).into(),
    }
}

/// Handles `GET /v1/responses/{id}`.
pub(crate) fn get(store: &dyn ResponseStore, id: &str) -> Response {
    stored(id, store.get(id), |rec| Response::json(200, &rec.response))
}

/// Handles `DELETE /v1/responses/{id}`.
pub(crate) fn delete(store: &dyn ResponseStore, id: &str) -> Response {
    let found = store.delete(id).map(|b| b.then_some(()));
    stored(id, found, |()| {
        Response::json(
            200,
            &json!({"id": id, "object": "response.deleted", "deleted": true}),
        )
    })
}

/// Handles `GET /v1/responses/{id}/input_items`.
pub(crate) fn input_items(store: &dyn ResponseStore, id: &str) -> Response {
    fn item_id(v: Option<&Value>) -> Option<&str> {
        v.and_then(|v| v.get("id")).and_then(Value::as_str)
    }
    stored(id, store.get(id), |rec| {
        let body = json!({
            "object": "list",
            "data": rec.input_items,
            "first_id": item_id(rec.input_items.first()),
            "last_id": item_id(rec.input_items.last()),
            "has_more": false,
        });
        Response::json(200, &body)
    })
}
