//! Tool calls from parsed blocks, through `transform` templates.

use super::spec::BlockSpec;
use crate::template::{FunctionCall, ToolCall};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

type Captures = BTreeMap<String, String>;

/// The calls in a block whose body ends at `body_end`.
pub(super) fn parse_tool(spec: &BlockSpec, text: &str, body_end: usize) -> Option<Vec<ToolCall>> {
    let (captures, rest) = spec.open.strip(&text[..body_end])?;
    let open_len = body_end - rest.len();
    let parsed = spec.body.parse(&text[open_len..], rest.len())?;
    let shaped = match &spec.transform {
        Some(tmpl) => apply_transform(tmpl, &captures, &parsed),
        None => parsed,
    };
    match shaped {
        Value::Array(items) => items.into_iter().map(to_call).collect(),
        one => to_call(one).map(|call| vec![call]),
    }
}

/// The name inside a whole-string `{name}`.
fn placeholder(s: &str) -> Option<&str> {
    s.strip_prefix('{')?.strip_suffix('}')
}

/// `s`, or the capture that `{name}` names, if present.
fn fill<'a>(s: &'a str, captures: &'a Captures) -> Option<&'a str> {
    match placeholder(s) {
        Some(key) => captures.get(key).map(String::as_str),
        None => Some(s),
    }
}

fn resolve_path(root: &Value, path: &str) -> Option<Value> {
    let mut cur = root;
    for seg in path.split('.') {
        cur = cur.get(seg)?;
    }
    Some(cur.clone())
}

fn apply_transform(tmpl: &Value, captures: &Captures, content: &Value) -> Value {
    match tmpl {
        Value::String(s) if s == "{content}" => content.clone(),
        Value::String(s) => match placeholder(s).and_then(|k| k.strip_prefix("content.")) {
            Some(path) => resolve_path(content, path).unwrap_or(Value::Null),
            None => Value::String(fill(s, captures).unwrap_or(s).to_string()),
        },
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(apply_transform(item, captures, content));
            }
            Value::Array(out)
        }
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                out.insert(k.clone(), apply_transform(v, captures, content));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// The `function` object of a call, or the call itself.
fn function(obj: &Map<String, Value>) -> Option<&Map<String, Value>> {
    match obj.get("function") {
        Some(Value::Object(inner)) => Some(inner),
        None => Some(obj),
        _ => None,
    }
}

/// A call's id, kind, name and function object.
type Head<'a> = (Option<String>, String, String, &'a Map<String, Value>);

/// The call fields of `obj`, each string read by `read`.
fn head(obj: &Map<String, Value>, read: impl Fn(&Value) -> Option<String>) -> Option<Head<'_>> {
    let func = function(obj)?;
    let name = read(func.get("name")?)?;
    let id = obj.get("id").and_then(&read);
    let kind = obj.get("type").and_then(&read);
    Some((id, kind.unwrap_or_else(|| "function".into()), name, func))
}

fn to_call(value: Value) -> Option<ToolCall> {
    let Value::Object(obj) = value else {
        return None;
    };
    let (id, kind, name, func) = head(&obj, |v| v.as_str().map(str::to_string))?;
    let arguments = match func.get("arguments") {
        Some(Value::String(s)) => {
            serde_json::from_str(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        Some(Value::Null) | None => Value::Object(Map::new()),
        Some(other) => other.clone(),
    };
    Some(ToolCall {
        id,
        kind,
        function: FunctionCall { name, arguments },
    })
}

/// `(id, kind, name)` when `tmpl` maps `arguments` to `{content}`.
pub(super) fn transform_meta(
    tmpl: &Value,
    captures: &Captures,
) -> Option<(Option<String>, String, String)> {
    let Value::Object(obj) = tmpl else {
        return None;
    };
    let read = |v: &Value| fill(v.as_str()?, captures).map(str::to_string);
    let (id, kind, name, func) = head(obj, read)?;
    if func.get("arguments")?.as_str()? != "{content}" {
        return None;
    }
    Some((id, kind, name))
}

/// Field names `(name, arguments)` for a JSON-wrapped tool call.
pub(super) fn json_wrapper_keys(tmpl: Option<&Value>) -> Option<(&str, &str)> {
    let Some(tmpl) = tmpl else {
        return Some(("name", "arguments"));
    };
    let obj = tmpl.as_object()?;
    if obj.get("id").is_some() {
        return None;
    }
    if obj
        .get("type")
        .is_some_and(|v| v.as_str() != Some("function"))
    {
        return None;
    }
    if obj.get("function").and_then(Value::as_str) == Some("{content}") {
        return Some(("name", "arguments"));
    }
    let func = function(obj)?;
    let name_key = content_field(func.get("name")?.as_str()?)?;
    let args_key = content_field(func.get("arguments")?.as_str()?)?;
    Some((name_key, args_key))
}

fn content_field(s: &str) -> Option<&str> {
    let field = placeholder(s)?.strip_prefix("content.")?;
    (!field.is_empty() && !field.contains('.')).then_some(field)
}
