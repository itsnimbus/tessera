//! Built-in `response_template`s, and the block markers of any.

use super::call::json_wrapper_keys;
use super::{BlockSpec, Body, Opener, ResponseParser};
use crate::template::Template;
use include_dir::{Dir, include_dir};
use serde::Deserialize;
use std::error::Error;

/// Text the chat template must hold besides the opener.
#[derive(Deserialize)]
struct Needs {
    #[serde(default)]
    requires: Vec<String>,
}

/// One JSON file per built-in format, keyed by file stem.
static FORMATS: Dir = include_dir!("$CARGO_MANIFEST_DIR/formats");

/// The first format `chat` writes. Longer `requires` lists go first.
pub(super) fn pick(
    chat: &Template,
) -> Result<Option<(&'static str, ResponseParser)>, Box<dyn Error + Send + Sync>> {
    let mut formats = Vec::new();
    for file in FORMATS.files() {
        let Some(name) = file.path().file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if file.path().extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let json = file
            .contents_utf8()
            .ok_or_else(|| format!("formats/{}: not utf-8", file.path().display()))?;
        let needs: Needs = serde_json::from_str(json)?;
        formats.push((needs.requires, name, json));
    }
    formats.sort_by_key(|(requires, name, _)| (std::cmp::Reverse(requires.len()), *name));
    for (requires, name, json) in formats {
        let parser = ResponseParser::compile(serde_json::from_str(json)?)?;
        let opener = parser
            .tool_calls
            .as_ref()
            .and_then(|t| t.open.triggers().first().copied());
        let Some(opener) = opener else { continue };
        if chat.mentions(opener.trim()) && requires.iter().all(|s| chat.mentions(s)) {
            return Ok(Some((name, parser)));
        }
    }
    Ok(None)
}

/// Something for each marker that opens or closes a block.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Markers<T> {
    pub think_open: T,
    pub think_close: T,
    pub call_open: T,
    pub call_close: T,
}

impl ResponseParser {
    /// Each marker's texts. Pattern openers give their fixed start.
    pub fn markers(&self) -> Markers<Vec<&str>> {
        fn open(b: &Option<BlockSpec>) -> Vec<&str> {
            b.as_ref().map_or(Vec::new(), |b| b.open.triggers())
        }
        fn close(b: &Option<BlockSpec>) -> Vec<&str> {
            b.as_ref().map_or(Vec::new(), |b| b.close.consuming())
        }
        Markers {
            think_open: open(&self.thinking),
            think_close: close(&self.thinking),
            call_open: open(&self.tool_calls),
            call_close: close(&self.tool_calls),
        }
    }

    /// Prefix text that opens a tool call, optionally naming `name`.
    pub fn call_prefix(&self, name: Option<&str>) -> Option<String> {
        let block = self.tool_calls.as_ref()?;
        let outer = block.outer.as_ref().map_or("", |[o, _]| o.as_str());
        let Some(name) = name else {
            let trigger = block.open.triggers().into_iter().next()?;
            return Some(format!("{outer}{trigger}"));
        };
        if let Some(tmpl) = &block.call_prefix {
            return Some(format!("{outer}{}", tmpl.replace("{name}", name)));
        }
        match &block.open {
            Opener::Pattern {
                opt_prefix,
                prefix,
                regex,
            } if !prefix.is_empty() => {
                if let Some((name_key, args_key)) = json_wrapper_keys(block.transform.as_ref())
                    && matches!(block.body, Body::Json(_))
                {
                    let open = opt_prefix
                        .as_deref()
                        .map(|opt| format!("{opt}{name}{prefix}"))
                        .filter(|c| matches!(block.open.strip(c), Some((_, r)) if r.is_empty()))
                        .or_else(|| {
                            matches!(block.open.strip(prefix), Some((_, r)) if r.is_empty())
                                .then(|| prefix.clone())
                        });
                    if let Some(open) = open {
                        let nk = serde_json::to_string(name_key).ok()?;
                        let ak = serde_json::to_string(args_key).ok()?;
                        let quoted = serde_json::to_string(name).ok()?;
                        return Some(format!("{outer}{open}{{{nk}:{quoted},{ak}:"));
                    }
                }
                let cand = if prefix.ends_with("<function=") {
                    format!("{prefix}{name}>")
                } else if regex.as_str().contains("<function=(?P<name>") {
                    format!("{prefix}\n<function={name}>\n")
                } else {
                    format!("{prefix}{name}")
                };
                let (caps, rest) = block.open.strip(&cand)?;
                if caps.get("name").map(String::as_str) != Some(name) || !rest.trim().is_empty() {
                    return None;
                }
                Some(format!("{outer}{cand}"))
            }
            Opener::Literal(opens) if matches!(block.body, Body::Json(_)) => {
                let open = opens.first()?;
                let (name_key, args_key) = json_wrapper_keys(block.transform.as_ref())?;
                let nk = serde_json::to_string(name_key).ok()?;
                let ak = serde_json::to_string(args_key).ok()?;
                let quoted = serde_json::to_string(name).ok()?;
                Some(format!("{outer}{open}{{{nk}: {quoted}, {ak}: "))
            }
            _ => None,
        }
    }
}
