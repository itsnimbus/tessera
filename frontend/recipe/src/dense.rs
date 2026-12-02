//! Dense exlr8 shards with only the tensors a manifest reads.

use crate::hub::{Get, TRIES, get_range, http, in_lanes, part_of, read_range};
use crate::{Error, io};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;
use tessera_frontend_settings::resolve;

/// Code widths by layer, then by projection.
pub(crate) type Widths = BTreeMap<String, BTreeMap<String, u32>>;

/// The name prefix of per-layer dense shards.
pub(crate) const SHARD: &str = "dense/exlr8-dense-";

/// Spans closer than this are fetched as one.
const GAP: u64 = 1 << 16;

/// The `dense` widths of an exlr8 manifest, ignoring other shapes.
pub(crate) fn manifest_dense(text: &str) -> Widths {
    let mut out = Widths::new();
    let value: Value = serde_json::from_str(text).unwrap_or_default();
    let Some(layers) = value.get("dense").and_then(Value::as_object) else {
        return out;
    };
    for (layer, projections) in layers {
        let Some(projections) = projections.as_object() else {
            continue;
        };
        let mut widths = BTreeMap::new();
        for (projection, k) in projections {
            if let Some(k) = k.as_u64().and_then(|k| u32::try_from(k).ok()) {
                widths.insert(projection.clone(), k);
            }
        }
        out.insert(layer.clone(), widths);
    }
    out
}

/// Whether a layer with `widths` reads tensor `name`.
fn reads(widths: Option<&BTreeMap<String, u32>>, name: &str) -> bool {
    if name.starts_with("__pad.") {
        return false;
    }
    for (projection, k) in widths.into_iter().flatten() {
        let rest = name.strip_prefix(projection.as_str());
        let Some(rest) = rest.and_then(|r| r.strip_prefix(".k")) else {
            continue;
        };
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(width) = digits.parse::<u32>() {
            return width == *k;
        }
    }
    true
}

/// File spans of the tensors in `header` that `widths` reads.
pub(crate) fn spans(header: &[u8], widths: &Widths) -> Result<Vec<(u64, u64)>, String> {
    let map: BTreeMap<String, Value> = serde_json::from_slice(header).map_err(|e| e.to_string())?;
    let layer = map.get("__metadata__").and_then(|m| m.get("layer"));
    let mine = layer.and_then(Value::as_str).and_then(|l| widths.get(l));
    let base = 8 + header.len() as u64;
    let mut out = Vec::new();
    for (name, info) in &map {
        if name == "__metadata__" || !reads(mine, name) {
            continue;
        }
        let offsets = info.get("data_offsets").and_then(Value::as_array);
        let pair = offsets.and_then(|o| Some((o.first()?.as_u64()?, o.get(1)?.as_u64()?)));
        let (from, to) = pair.ok_or_else(|| format!("{name} has no data_offsets"))?;
        out.push((base + from, base + to));
    }
    Ok(join(out, GAP))
}

/// `spans` sorted, joined over gaps up to `gap`, without empties.
pub(crate) fn join(mut spans: Vec<(u64, u64)>, gap: u64) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (from, to) in spans {
        match joined.last_mut() {
            Some(last) if from <= last.1.saturating_add(gap) => last.1 = last.1.max(to),
            _ => joined.push((from, to)),
        }
    }
    joined.retain(|(from, to)| to > from);
    joined
}

/// The parts of `want` that `have` does not cover.
pub(crate) fn subtract(want: &[(u64, u64)], have: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for &(start, to) in want {
        let mut from = start;
        for &(a, b) in have {
            if b <= from || a >= to {
                continue;
            }
            if a > from {
                out.push((from, a));
            }
            from = from.max(b);
        }
        if from < to {
            out.push((from, to));
        }
    }
    out
}

/// The record of the spans in a partial file.
fn ranges_of(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".ranges");
    PathBuf::from(name)
}

/// Whether `path` is a partial file.
pub(crate) fn partial(path: &Path) -> bool {
    ranges_of(path).is_file()
}

/// The spans in a partial file.
fn held(path: &Path) -> Vec<(u64, u64)> {
    let text = std::fs::read_to_string(ranges_of(path)).unwrap_or_default();
    let mut spans = Vec::new();
    for line in text.lines() {
        if let Some((a, b)) = line.split_once(' ')
            && let (Ok(a), Ok(b)) = (a.parse(), b.parse())
        {
            spans.push((a, b));
        }
    }
    join(spans, 0)
}

/// One shard: its header and the spans still to fetch.
pub(crate) struct Plan {
    pub name: String,
    size: u64,
    /// The length prefix and header.
    head: Vec<u8>,
    pub missing: Vec<(u64, u64)>,
}

/// The header of a partial file at `path`.
fn local_head(path: &Path) -> Result<Vec<u8>, Error> {
    let mut file = std::fs::File::open(path).map_err(io(path))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len).map_err(io(path))?;
    let mut head = len.to_vec();
    head.resize(8 + u64::from_le_bytes(len) as usize, 0);
    file.read_exact(&mut head[8..]).map_err(io(path))?;
    Ok(head)
}

/// Plans for `shards` in `dir`. Whole files need none.
pub(crate) fn plan(
    (repo, commit): (&str, &str),
    shards: &[(&str, u64)],
    dir: &Path,
    widths: &Widths,
    token: Option<&str>,
) -> Result<Vec<Plan>, Error> {
    let plans = Mutex::new(Vec::new());
    in_lanes(shards, |&(name, size)| {
        let path = dir.join(name);
        let is_partial = partial(&path);
        if path.is_file() && !is_partial {
            return Ok(());
        }
        let head = match is_partial {
            true => local_head(&path)?,
            false => {
                let url = resolve(repo, commit, name);
                let mut head = read_range(&url, token, 0, 8)?;
                let len = u64::from_le_bytes(head[..8].try_into().unwrap_or_default());
                if 8 + len > size {
                    return Err(Error::Http(url, "short safetensors header".into()));
                }
                head.extend(read_range(&url, token, 8, len)?);
                head
            }
        };
        let bad = |e: String| Error::Http(name.into(), e);
        let want = spans(&head[8..], widths).map_err(bad)?;
        let missing = subtract(&want, &held(&path));
        let name = name.to_string();
        let plan = Plan {
            name,
            size,
            head,
            missing,
        };
        plans.lock().unwrap_or_else(|e| e.into_inner()).push(plan);
        Ok(())
    })?;
    Ok(plans.into_inner().unwrap_or_else(|e| e.into_inner()))
}

/// Fetches each plan's missing spans into its sparse file.
pub(crate) fn fill(
    (repo, commit): (&str, &str),
    plans: &[Plan],
    dir: &Path,
    get: Get,
) -> Result<(), Error> {
    in_lanes(plans, |plan| {
        let path = dir.join(&plan.name);
        let ranges = ranges_of(&path);
        if !path.is_file() {
            let part = part_of(&path);
            crate::hub::make_parent(&path)?;
            let mut file = std::fs::File::create(&part).map_err(io(&part))?;
            file.write_all(&plan.head).map_err(io(&part))?;
            file.set_len(plan.size).map_err(io(&part))?;
            std::fs::write(&ranges, b"").map_err(io(&ranges))?;
            std::fs::rename(&part, &path).map_err(io(&path))?;
        }
        let url = resolve(repo, commit, &plan.name);
        let open = std::fs::OpenOptions::new().write(true).open(&path);
        let mut file = open.map_err(io(&path))?;
        for &span in &plan.missing {
            copy(&url, &mut file, span, get)?;
            let log = std::fs::OpenOptions::new().append(true).open(&ranges);
            let mut log = log.map_err(io(&ranges))?;
            writeln!(log, "{} {}", span.0, span.1).map_err(io(&ranges))?;
        }
        let all = spans(&plan.head[8..], &Widths::new()).unwrap_or_default();
        if subtract(&all, &held(&path)).is_empty() {
            std::fs::remove_file(&ranges).map_err(io(&ranges))?;
        }
        Ok(())
    })
}

/// Bytes `from..to` of `url` into `file`, resuming after errors.
fn copy(
    url: &str,
    file: &mut std::fs::File,
    (from, to): (u64, u64),
    get: Get,
) -> Result<(), Error> {
    let mut at = from;
    let mut tries = 0;
    loop {
        let before = at;
        let Err(e) = copy_from(url, file, (&mut at, to), get) else {
            return Ok(());
        };
        tries = if at > before { 1 } else { tries + 1 };
        if tries >= TRIES {
            return Err(e);
        }
        eprintln!("tesserax: {e}: resuming");
        std::thread::sleep(Duration::from_secs(tries.into()));
    }
}

/// One request for bytes `at..to`, moving `at` on.
fn copy_from(
    url: &str,
    file: &mut std::fs::File,
    (at, to): (&mut u64, u64),
    get: Get,
) -> Result<(), Error> {
    let range = format!("bytes={at}-{}", to - 1);
    let response = get_range(url, get.token, Some(&range)).map_err(|e| http(url)(*e))?;
    if response.status() != 206 {
        return Err(Error::Http(
            url.into(),
            "the server ignored the byte range".into(),
        ));
    }
    let path = Path::new(url);
    file.seek(SeekFrom::Start(*at)).map_err(io(path))?;
    let mut reader = response.into_reader().take(to - *at);
    let mut buf = vec![0; 1 << 16];
    while *at < to {
        let n = reader.read(&mut buf).map_err(io(path))?;
        if n == 0 {
            return Err(Error::Http(url.into(), "the range ended early".into()));
        }
        file.write_all(&buf[..n]).map_err(io(path))?;
        *at += n as u64;
        if let Some(whole) = get.whole {
            whole.add(n as u64);
        }
    }
    Ok(())
}
