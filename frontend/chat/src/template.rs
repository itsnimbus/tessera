//! The model's chat template, from `tokenizer_config.json`.

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde};
use minijinja::{Environment, ErrorKind, Value};
use minijinja_contrib::pycompat::unknown_method_callback;
use serde::{Deserialize, Serialize};
use serde_json::ser::Formatter;
use std::borrow::Cow;
use std::error::Error;
use std::io;
use std::path::Path;
use std::sync::Arc;

const SPACES: [u8; 32] = [b' '; 32];
const HEX: &[u8; 16] = b"0123456789abcdef";

fn function_kind() -> String {
    "function".into()
}

/// Function name and arguments for one tool call.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: serde_json::Value,
}

/// One tool call on an assistant message.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "function_kind")]
    pub kind: String,
    pub function: FunctionCall,
}

/// One block inside a multimodal chat message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessagePart {
    Text { text: String },
    ImageUrl {},
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    /// Null, not absent, when unset: templates test `is none`.
    #[serde(default)]
    pub content: Option<String>,
    /// Multimodal content parts when present (rendered in place of `content`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parts: Option<Vec<MessagePart>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    /// A plain text message for `role`.
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            ..Self::default()
        }
    }
}

#[derive(Serialize)]
#[serde(untagged)]
enum ShownContent<'a> {
    Text(&'a str),
    Parts(&'a [MessagePart]),
}

/// A message with `reasoning` also as `reasoning_content`.
#[derive(Serialize)]
struct Shown<'a> {
    role: &'a str,
    content: Option<ShownContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<&'a [ToolCall]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<&'a str>,
}

/// Top-level variables passed to the chat template.
#[derive(Serialize)]
struct RenderCtx<'a> {
    messages: Vec<Shown<'a>>,
    add_generation_prompt: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    bos_token: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    eos_token: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enable_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    clear_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [serde_json::Value]>,
}

/// Extra variables for rendering a chat prompt.
#[derive(Clone, Debug, Default)]
pub struct RenderOptions<'a> {
    pub think: Option<bool>,
    pub clear_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub tools: &'a [serde_json::Value],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SpecialToken {
    Text(String),
    Object { content: String },
}

impl SpecialToken {
    fn text(self) -> String {
        match self {
            SpecialToken::Text(s) | SpecialToken::Object { content: s } => s,
        }
    }
}

/// Chat settings from `tokenizer_config.json`.
#[derive(Deserialize)]
struct TokenizerConfig {
    chat_template: Option<String>,
    bos_token: Option<SpecialToken>,
    eos_token: Option<SpecialToken>,
}

/// The time `strftime_now` reads. Tests and replays supply their own.
pub type Clock = Arc<dyn Fn() -> jiff::Zoned + Send + Sync>;

/// Hugging Face's `strftime_now`: the clock's time, formatted.
fn strftime_now(clock: &Clock, format: &str) -> Result<String, minijinja::Error> {
    jiff::fmt::strtime::format(format, &clock())
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string()))
}

/// Custom JSON spacing and indentation matching Python `json.dumps`.
struct JsonFmt<'a> {
    indent: Option<&'a [u8]>,
    item_sep: &'a [u8],
    key_sep: &'a [u8],
    depth: usize,
    has_value: bool,
}

impl<'a> JsonFmt<'a> {
    fn new(indent: Option<&'a [u8]>, item_sep: &'a [u8], key_sep: &'a [u8]) -> Self {
        Self {
            indent,
            item_sep,
            key_sep,
            depth: 0,
            has_value: false,
        }
    }

    fn write_indent<W: ?Sized + io::Write>(&self, w: &mut W) -> io::Result<()> {
        if let Some(pad) = self.indent {
            w.write_all(b"\n")?;
            for _ in 0..self.depth {
                w.write_all(pad)?;
            }
        }
        Ok(())
    }
}

impl Formatter for JsonFmt<'_> {
    fn begin_array<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth += 1;
        self.has_value = false;
        w.write_all(b"[")
    }

    fn end_array<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth -= 1;
        if self.has_value {
            self.write_indent(w)?;
        }
        w.write_all(b"]")
    }

    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if !first {
            w.write_all(self.item_sep)?;
        }
        self.write_indent(w)
    }

    fn end_array_value<W: ?Sized + io::Write>(&mut self, _w: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }

    fn begin_object<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth += 1;
        self.has_value = false;
        w.write_all(b"{")
    }

    fn end_object<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.depth -= 1;
        if self.has_value {
            self.write_indent(w)?;
        }
        w.write_all(b"}")
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if !first {
            w.write_all(self.item_sep)?;
        }
        self.write_indent(w)
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(self.key_sep)
    }

    fn end_object_value<W: ?Sized + io::Write>(&mut self, _w: &mut W) -> io::Result<()> {
        self.has_value = true;
        Ok(())
    }
}

/// `value` as JSON text with Python's spacing.
pub(crate) fn spaced(value: &serde_json::Value) -> String {
    let mut out = Vec::with_capacity(128);
    let fmt = JsonFmt::new(None, b", ", b": ");
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    value.serialize(&mut ser).expect("JSON values serialize");
    String::from_utf8(out).expect("JSON text is UTF-8")
}

/// Sorts all JSON object keys lexicographically.
fn sort_json(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                sort_json(item);
            }
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<_> = std::mem::take(map).into_iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            for (k, mut v) in entries {
                sort_json(&mut v);
                map.insert(k, v);
            }
        }
        _ => {}
    }
}

/// Escapes non-ASCII characters in `text` as `\uXXXX` JSON escapes.
fn escape_ascii(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len() + 16);
    let mut start = 0;
    for (idx, c) in text.char_indices() {
        if c.is_ascii() {
            continue;
        }
        escaped.push_str(&text[start..idx]);
        let mut units = [0u16; 2];
        for &mut unit in c.encode_utf16(&mut units) {
            let buf = [
                b'\\',
                b'u',
                HEX[((unit >> 12) & 0xf) as usize],
                HEX[((unit >> 8) & 0xf) as usize],
                HEX[((unit >> 4) & 0xf) as usize],
                HEX[(unit & 0xf) as usize],
            ];
            escaped.push_str(std::str::from_utf8(&buf).expect("hex is ASCII"));
        }
        start = idx + c.len_utf8();
    }
    escaped.push_str(&text[start..]);
    escaped
}

fn parse_separators(value: Option<Value>) -> Result<Option<(String, String)>, minijinja::Error> {
    let Some(val) = value.filter(|v| !v.is_none() && !v.is_undefined()) else {
        return Ok(None);
    };
    let bad = || {
        minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "separators must be a pair of strings",
        )
    };
    let mut iter = val.try_iter().map_err(|_| bad())?;
    let a = iter.next().and_then(|v| v.as_str().map(str::to_string));
    let b = iter.next().and_then(|v| v.as_str().map(str::to_string));
    match (a, b, iter.next()) {
        (Some(item), Some(key), None) => Ok(Some((item, key))),
        _ => Err(bad()),
    }
}

/// Hugging Face's `tojson`: Python `json.dumps`, `ensure_ascii` off by default.
fn tojson(value: &Value, kwargs: Kwargs) -> Result<Value, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let separators = parse_separators(kwargs.get("separators")?)?;
    kwargs.assert_all_used()?;
    let pad_buf = indent.filter(|&n| n > SPACES.len()).map(|n| vec![b' '; n]);
    let pad = match (indent, pad_buf.as_deref()) {
        (_, Some(buf)) => Some(buf),
        (Some(n), None) => Some(&SPACES[..n]),
        (None, None) => None,
    };
    let (item_sep, key_sep) = match &separators {
        Some((i, k)) => (i.as_bytes(), k.as_bytes()),
        None if indent.is_some() => (&b","[..], &b": "[..]),
        None => (&b", "[..], &b": "[..]),
    };
    let mut out = Vec::with_capacity(128);
    let fmt = JsonFmt::new(pad, item_sep, key_sep);
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    let done = if sort_keys.unwrap_or(false) {
        let mut json = serde_json::to_value(value)
            .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
        sort_json(&mut json);
        json.serialize(&mut ser)
    } else {
        value.serialize(&mut ser)
    };
    done.map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let text = String::from_utf8(out).unwrap_or_default();
    if !ascii.unwrap_or(false) || text.is_ascii() {
        return Ok(Value::from_safe_string(text));
    }
    Ok(Value::from_safe_string(escape_ascii(&text)))
}

/// Removes Hugging Face `generation` training-mask block tags.
fn strip_generation(source: String) -> String {
    if !source.contains("generation") {
        return source;
    }
    let mut out: Option<String> = None;
    let mut copied = 0;
    let mut pos = 0;
    while let Some(rel) = source[pos..].find("{%") {
        let start = pos + rel;
        let Some(end) = source[start + 2..].find("%}") else {
            break;
        };
        let tag_end = start + 2 + end + 2;
        let inner = source[start + 2..start + 2 + end]
            .trim_matches(|c: char| c.is_whitespace() || c == '-');
        if matches!(inner, "generation" | "endgeneration") {
            let buf = out.get_or_insert_with(|| String::with_capacity(source.len()));
            buf.push_str(&source[copied..start]);
            copied = tag_end;
        }
        pos = tag_end;
    }
    match out {
        Some(mut buf) => {
            buf.push_str(&source[copied..]);
            buf
        }
        None => source,
    }
}

const EFFORT_HEADER: &str = "<|system|>Reasoning Effort: ";

/// Strings forbidden in chat templates and probe output.
const PLAIN_TOKENS: &[&str] = &[
    "powershell",
    "pwsh",
    "invoke-expression",
    "invoke-webrequest",
    "start-process",
    "cmd.exe",
    "/bin/sh",
    "/bin/bash",
    "bash -c",
    "sh -c",
    "os.system",
    "os.popen",
    "subprocess",
    "frombase64string",
    "base64 -d",
    "base64 --decode",
    "chmod +x",
    "/dev/tcp/",
    "nc -e",
    ".gguf",
];

/// Command prefixes forbidden at a word boundary in templates.
const WORD_TOKENS: &[&str] = &["curl ", "wget ", "irm ", "iwr ", "iex ", "iex("];

/// Jinja and Python escape gadgets forbidden in template source.
const SSTI_TOKENS: &[&str] = &[
    "__class__",
    "__mro__",
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__import__",
    "__init__",
    "__dict__",
    "__base__",
    "__bases__",
    "__code__",
    "__closure__",
    "__reduce__",
    "__getattribute__",
    "cycler",
    "joiner",
    "lipsum",
    "_templatereference",
];

fn bad_template(reason: &str) -> minijinja::Error {
    minijinja::Error::new(
        ErrorKind::InvalidOperation,
        format!("unsafe chat template: {reason}"),
    )
}

/// Rejects invisible Unicode tags and bidi override controls.
fn audit_unicode(text: &str) -> Result<(), minijinja::Error> {
    for c in text.chars() {
        let hidden = ('\u{E0000}'..='\u{E007F}').contains(&c)
            || ('\u{202A}'..='\u{202E}').contains(&c)
            || ('\u{2066}'..='\u{2069}').contains(&c);
        if hidden {
            return Err(bad_template("hidden or bidi control character"));
        }
    }
    Ok(())
}

/// True when `needle` appears in `haystack` at a word start.
fn has_word(haystack: &str, needle: &str) -> bool {
    let mut from = 0;
    while let Some(rel) = haystack[from..].find(needle) {
        let at = from + rel;
        let prev = haystack[..at].bytes().next_back();
        if prev.is_none_or(|b| !(b.is_ascii_alphanumeric() || b == b'_')) {
            return true;
        }
        from = at + needle.len();
    }
    false
}

/// Rejects shell, download, and payload-carving strings in `text`.
fn audit_text(text: &str) -> Result<(), minijinja::Error> {
    audit_unicode(text)?;
    let lower = text.to_ascii_lowercase();
    for &tok in PLAIN_TOKENS {
        if lower.contains(tok) {
            return Err(bad_template(tok));
        }
    }
    for &tok in WORD_TOKENS {
        if has_word(&lower, tok) {
            return Err(bad_template(tok.trim()));
        }
    }
    Ok(())
}

/// Rejects unsafe content and SSTI gadgets in template `source`.
fn audit_source(source: &str) -> Result<(), minijinja::Error> {
    audit_text(source)?;
    let lower = source.to_ascii_lowercase();
    for &tok in SSTI_TOKENS {
        if lower.contains(tok) {
            return Err(bad_template(tok));
        }
    }
    Ok(())
}

pub struct Template {
    env: Environment<'static>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    tool_prompt: bool,
    has_developer: bool,
    closes_open_think: bool,
    has_effort_header: bool,
}

impl Template {
    /// Compiles a Jinja template written for Hugging Face.
    pub fn new(source: String) -> Result<Self, minijinja::Error> {
        Self::with_clock(source, Arc::new(jiff::Zoned::now))
    }

    /// Like `new`, with `strftime_now` reading `clock`.
    pub fn with_clock(source: String, clock: Clock) -> Result<Self, minijinja::Error> {
        audit_source(&source)?;
        let mut env = Environment::new();
        // Block tags swallow their line, as Hugging Face renders.
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()?;
        env.set_syntax(syntax);
        // Templates call Python string methods: split, strip, startswith.
        env.set_unknown_method_callback(unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_function("strftime_now", move |format: &str| {
            strftime_now(&clock, format)
        });
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        let stripped = strip_generation(source);
        let has_developer = stripped.contains("developer");
        let closes_open_think = !stripped.contains("enable_thinking")
            && (stripped.contains("<think>")
                || (stripped.contains(":opensource") && stripped.contains("<think{}>")));
        let has_effort_header = stripped.contains(EFFORT_HEADER);
        env.add_template_owned("chat", stripped)?;
        let tmpl = Self {
            env,
            bos_token: None,
            eos_token: None,
            tool_prompt: false,
            has_developer,
            closes_open_think,
            has_effort_header,
        };
        let probe = [Message::text("user", "hello")];
        if let Ok(rendered) = tmpl.render(&probe, true) {
            audit_text(&rendered)?;
        }
        Ok(tmpl)
    }

    /// Jinja that lists `tools` when the chat template does not.
    pub fn with_tool_prompt(&mut self, prompt: &str) -> Result<(), minijinja::Error> {
        if !self.mentions("tools") {
            self.env.add_template_owned("tools", prompt.to_string())?;
            self.tool_prompt = true;
        }
        Ok(())
    }

    /// Sets `bos_token` and `eos_token` for template rendering.
    pub fn with_tokens(mut self, bos: Option<String>, eos: Option<String>) -> Self {
        self.bos_token = bos;
        self.eos_token = eos;
        self
    }

    /// The template in `dir`, if its tokenizer config has one.
    pub fn load(dir: &Path) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        let text = std::fs::read_to_string(dir.join("tokenizer_config.json"))?;
        Self::from_config(dir, &text)
    }

    /// The template from `tokenizer_config.json` text and `dir`.
    pub fn from_config(
        dir: &Path,
        text: &str,
    ) -> Result<Option<Self>, Box<dyn Error + Send + Sync>> {
        let config: TokenizerConfig = serde_json::from_str(text)?;
        // Newer repositories keep the template in its own file.
        let source = match config.chat_template {
            Some(source) => Some(source),
            None => std::fs::read_to_string(dir.join("chat_template.jinja")).ok(),
        };
        let bos = config.bos_token.map(SpecialToken::text);
        let eos = config.eos_token.map(SpecialToken::text);
        Ok(match source {
            Some(source) => Some(Self::new(source)?.with_tokens(bos, eos)),
            None => None,
        })
    }

    /// Whether the template source contains `text`.
    pub fn mentions(&self, text: &str) -> bool {
        self.env.get_template("chat").is_ok_and(|t| {
            let src = t.source();
            src.contains(text)
                || (src.contains(":opensource")
                    && text.contains(":opensource")
                    && src.contains(&text.replace(":opensource", "{}")))
        })
    }

    /// The prompt for `messages`, ready for the assistant's turn.
    pub fn render(&self, messages: &[Message], think: bool) -> Result<String, minijinja::Error> {
        self.render_with(messages, think, None)
    }

    /// As `render`, with an optional `reasoning_effort` template variable.
    pub fn render_with(
        &self,
        messages: &[Message],
        think: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String, minijinja::Error> {
        let options = RenderOptions {
            think: (!think).then_some(false),
            reasoning_effort,
            ..RenderOptions::default()
        };
        self.render_options(messages, &options)
    }

    /// Renders `messages` with thinking, effort and tool definitions.
    pub fn render_options(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, minijinja::Error> {
        let messages = self.prepared(messages, options.tools)?;
        match self.render_raw(&messages, options) {
            Err(e) if e.kind() == minijinja::ErrorKind::InvalidOperation => {
                // Some templates join arguments to text: retry with JSON text.
                let Some(texts) = text_arguments(&messages) else {
                    return Err(e);
                };
                self.render_raw(&texts, options).or(Err(e))
            }
            other => other,
        }
    }

    /// Renders `messages` with sentinel fallback when templates drop images.
    pub fn render_multimodal(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
        image_mark: &str,
        wrapped_mark: &str,
    ) -> Result<(String, Vec<usize>), minijinja::Error> {
        if !image_mark.is_empty() && has_text(messages, image_mark) {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("prompt text must not contain literal {image_mark}"),
            ));
        }
        let n = count_images(messages);
        if n == 0 {
            return Ok((self.render_options(messages, options)?, Vec::new()));
        }
        if let Ok(rendered) = self.render_options(messages, options) {
            let marks = if image_mark.is_empty() {
                0
            } else {
                rendered.matches(image_mark).count()
            };
            if marks == n {
                return Ok((rendered, (0..n).collect()));
            }
            if marks != 0 {
                return Err(minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    format!("chat template emitted {marks} image marks for {n} images"),
                ));
            }
        }
        let mut prefix = String::from("[[tessera_img_slot_");
        while has_text(messages, &prefix) {
            prefix.push('_');
        }
        let sub = with_sentinels(messages, &prefix);
        let mut fallback = options.clone();
        if fallback.think.is_none() && self.closes_open_think {
            fallback.think = Some(false);
        }
        let raw = self.render_options(&sub, &fallback)?;
        replace_sentinels(&raw, &prefix, wrapped_mark, n)
    }

    fn render_raw(
        &self,
        messages: &[Message],
        options: &RenderOptions<'_>,
    ) -> Result<String, minijinja::Error> {
        let template = self.env.get_template("chat")?;
        let shown: Vec<Shown<'_>> = messages
            .iter()
            .map(|m| Shown {
                role: &m.role,
                content: match &m.parts {
                    Some(p) => Some(ShownContent::Parts(p)),
                    None => m.content.as_deref().map(ShownContent::Text),
                },
                reasoning: m.reasoning.as_deref(),
                tool_calls: m.tool_calls.as_deref(),
                tool_call_id: m.tool_call_id.as_deref(),
                name: m.name.as_deref(),
                reasoning_content: m.reasoning.as_deref(),
            })
            .collect();
        let ctx = RenderCtx {
            messages: shown,
            add_generation_prompt: true,
            bos_token: self.bos_token.as_deref(),
            eos_token: self.eos_token.as_deref(),
            enable_thinking: options.think,
            clear_thinking: options.clear_thinking,
            reasoning_effort: if !self.mentions("enable_thinking") && self.mentions("'no_think'") {
                if options.think == Some(false)
                    || matches!(options.reasoning_effort, Some("none" | "minimal"))
                {
                    Some("no_think")
                } else if matches!(options.reasoning_effort, Some("low" | "medium")) {
                    Some("high")
                } else {
                    options.reasoning_effort
                }
            } else {
                options.reasoning_effort
            },
            tools: (!options.tools.is_empty()).then_some(options.tools),
        };
        let mut text = template.render(Serde(ctx))?;
        if options.think == Some(false) && self.closes_open_think {
            close_open_think(&mut text, self.has_effort_header);
        }
        Ok(text)
    }

    /// `messages` with `developer` normalized and any tool prompt added.
    fn prepared<'m>(
        &self,
        messages: &'m [Message],
        tools: &[serde_json::Value],
    ) -> Result<Cow<'m, [Message]>, minijinja::Error> {
        let remap = !self.has_developer && messages.iter().any(|m| m.role == "developer");
        let add_tools = !tools.is_empty() && self.tool_prompt;
        if !remap && !add_tools {
            return Ok(Cow::Borrowed(messages));
        }
        let mut out = messages.to_vec();
        if remap {
            for m in &mut out {
                if m.role == "developer" {
                    m.role = "system".into();
                }
            }
        }
        if add_tools {
            let tools = Value::from(Serde(tools));
            let text = self
                .env
                .get_template("tools")?
                .render(minijinja::context! { tools })?;
            match out.first_mut() {
                Some(first) if first.role == "system" => {
                    let content = first.content.get_or_insert_default();
                    content.push_str("\n\n");
                    content.push_str(&text);
                }
                _ => out.insert(0, Message::text("system", text)),
            }
        }
        Ok(Cow::Owned(out))
    }
}

/// `messages` with object tool-call arguments as JSON text, if any.
fn text_arguments(messages: &[Message]) -> Option<Vec<Message>> {
    let any = messages
        .iter()
        .flat_map(|m| m.tool_calls.iter().flatten())
        .any(|c| !c.function.arguments.is_string());
    if !any {
        return None;
    }
    let mut out = messages.to_vec();
    for call in out
        .iter_mut()
        .flat_map(|m| m.tool_calls.iter_mut().flatten())
    {
        let args = &mut call.function.arguments;
        if !args.is_string() {
            *args = serde_json::Value::String(args.to_string());
        }
    }
    Some(out)
}

/// Closes a trailing open think block when thinking is disabled.
fn close_open_think(text: &mut String, strip_effort: bool) {
    if text.ends_with("<think>") {
        text.push_str("</think>");
    } else if text.ends_with("<think>\n") {
        text.push_str("</think>\n");
    } else if text.ends_with("<think:opensource>") {
        text.push_str("</think:opensource>");
    } else {
        return;
    }
    if !strip_effort {
        return;
    }
    let prefix = "[gMASK]<sop>";
    let mut i = usize::from(text.starts_with(prefix)) * prefix.len();
    if text[i..].starts_with('\n') {
        i += 1;
    }
    if text[i..].starts_with(EFFORT_HEADER) {
        let start = i + EFFORT_HEADER.len();
        let end = text[start..]
            .find(|c: char| !c.is_ascii_alphabetic())
            .map_or(text.len(), |n| start + n);
        text.replace_range(i..end, "");
    }
}

fn has_text(messages: &[Message], needle: &str) -> bool {
    for m in messages {
        if m.content.as_deref().is_some_and(|s| s.contains(needle)) {
            return true;
        }
        if let Some(parts) = &m.parts {
            for p in parts {
                if let MessagePart::Text { text } = p
                    && text.contains(needle)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn count_images(messages: &[Message]) -> usize {
    let mut n = 0;
    for m in messages {
        if let Some(parts) = &m.parts {
            for p in parts {
                if matches!(p, MessagePart::ImageUrl {}) {
                    n += 1;
                }
            }
        }
    }
    n
}

fn with_sentinels(messages: &[Message], prefix: &str) -> Vec<Message> {
    let mut out = messages.to_vec();
    let mut idx = 0usize;
    for m in &mut out {
        let Some(parts) = m.parts.take() else {
            continue;
        };
        let mut joined = String::new();
        for p in parts {
            match p {
                MessagePart::Text { text } => joined.push_str(&text),
                MessagePart::ImageUrl {} => {
                    joined.push_str(prefix);
                    joined.push_str(&idx.to_string());
                    joined.push_str("]]");
                    idx += 1;
                }
            }
        }
        m.content = Some(joined);
    }
    out
}

fn replace_sentinels(
    rendered: &str,
    prefix: &str,
    wrapped: &str,
    n: usize,
) -> Result<(String, Vec<usize>), minijinja::Error> {
    let mut out = String::with_capacity(rendered.len() + n * wrapped.len());
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    let mut rest = rendered;
    while let Some(at) = rest.find(prefix) {
        out.push_str(&rest[..at]);
        let after = &rest[at + prefix.len()..];
        let Some(end) = after.find("]]") else {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "malformed image sentinel in rendered prompt",
            ));
        };
        let idx: usize = after[..end].parse().map_err(|_| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "bad image sentinel index")
        })?;
        if idx >= n || seen[idx] {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "duplicate or out-of-range image sentinel",
            ));
        }
        seen[idx] = true;
        order.push(idx);
        out.push_str(wrapped);
        rest = &after[end + 2..];
    }
    out.push_str(rest);
    if order.len() != n {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("chat template dropped images ({} of {n})", order.len()),
        ));
    }
    Ok((out, order))
}
