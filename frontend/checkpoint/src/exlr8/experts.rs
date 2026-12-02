//! Routed and shared exlr8 expert storage and manifest widths.

use super::format::{Xxh64, coded, read_checksums};
use super::qheal::View;
use crate::file::{Error, File};
use crate::offer::{Offer, Slice, Stored};
use std::collections::HashMap;
use tessera_engine::storage::Form;
use tessera_engine::trellis::{self, Codebook};

/// Channels one rotation block scale covers.
const BLOCK: usize = 128;

/// One expert MLP projection.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Proj {
    Gate = 0,
    Up = 1,
    Down = 2,
}

impl Proj {
    pub(crate) const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];
    pub(crate) const NO_GATE: [Self; 2] = [Self::Up, Self::Down];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
        }
    }

    pub(crate) fn named(name: &str) -> Option<Self> {
        match name {
            "gate" => Some(Self::Gate),
            "up" => Some(Self::Up),
            "down" => Some(Self::Down),
            _ => None,
        }
    }
}

/// A projection's width: one for the set or each expert.
pub(crate) enum Width {
    Uniform(u32),
    PerExpert(Vec<u32>),
}

/// Manifest widths for routed and shared experts, by layer.
#[derive(Default)]
pub(crate) struct Widths {
    map: HashMap<(usize, bool, Proj), Width>,
}

/// Trellis forms for one layer's routed and shared projections.
pub(crate) struct Forms {
    pub(crate) routed: [Option<&'static dyn Form>; 3],
    pub(crate) shared: Option<[Option<&'static dyn Form>; 3]>,
}

impl Widths {
    pub(crate) fn clear(&mut self) {
        self.map.clear();
    }

    pub(crate) fn layers(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self.map.keys().map(|&(l, _, _)| l).collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Width for `(layer, shared, proj)`, falling back to `default`.
    // A mixed set gives its widest.
    pub(crate) fn get(&self, layer: usize, shared: bool, proj: Proj, default: u32) -> u32 {
        let one = |w: &Width| match w {
            Width::Uniform(k) => *k,
            Width::PerExpert(each) => each.iter().copied().max().unwrap_or(default),
        };
        if let Some(w) = self.map.get(&(layer, shared, proj)) {
            return one(w);
        }
        if shared {
            let routed = self.map.get(&(layer, false, proj)).map_or(default, one);
            return shared_width(routed);
        }
        default
    }

    /// Each routed expert's width, where a set mixes them.
    pub(crate) fn mixed(&self, layer: usize, proj: Proj) -> Option<&[u32]> {
        match self.map.get(&(layer, false, proj))? {
            Width::Uniform(_) => None,
            Width::PerExpert(each) => Some(each),
        }
    }

    /// Parses manifest `"layers"` entries into `self`.
    pub(crate) fn parse(&mut self, value: &serde_json::Value) -> Result<(), String> {
        if value.is_null() {
            return Ok(());
        }
        let layers = value.as_object().ok_or("layers must be an object")?;
        for (key, spec) in layers {
            let layer: usize = key.parse().map_err(|_| format!("layer {key}"))?;
            let spec = spec
                .as_object()
                .ok_or_else(|| format!("layer {layer} must be an object"))?;
            self.read_group(layer, false, spec)?;
            if let Some(shared) = spec.get("shared")
                && !shared.is_null()
            {
                let shared = shared
                    .as_object()
                    .ok_or_else(|| format!("layer {layer}.shared must be an object"))?;
                self.read_group(layer, true, shared)?;
            }
        }
        Ok(())
    }

    fn read_group(
        &mut self,
        layer: usize,
        shared: bool,
        obj: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), String> {
        for p in Proj::ALL {
            let Some(val) = obj.get(p.name()) else {
                continue;
            };
            let width = match shared {
                true => uniform_width(val).map(Width::Uniform),
                false => expert_widths(val),
            };
            let width = width.map_err(|why| {
                let kind = if shared { "shared." } else { "" };
                format!("layer {layer} {kind}{}: {why}", p.name())
            })?;
            self.map.insert((layer, shared, p), width);
        }
        Ok(())
    }
}

/// A routed set's width, one for each expert.
fn expert_widths(val: &serde_json::Value) -> Result<Width, String> {
    let Some(items) = val.as_array().filter(|items| !items.is_empty()) else {
        return uniform_width(val).map(Width::Uniform);
    };
    let mut each = Vec::with_capacity(items.len());
    for item in items {
        each.push(uniform_width(item)?);
    }
    Ok(match each.iter().all(|k| *k == each[0]) {
        true => Width::Uniform(each[0]),
        false => Width::PerExpert(each),
    })
}

/// Half-bit width tag: `k2` (`k2=4`), `k1p5` (`k2=3`).
pub(crate) fn width_tag(k2: u32) -> String {
    if k2.is_multiple_of(2) {
        format!("k{}", k2 / 2)
    } else {
        format!("k{}p5", k2 / 2)
    }
}

/// Parses a `k2` or `k1p5` width tag into half-bits (`2*k`).
pub(crate) fn parse_tag(tag: &str) -> Option<u32> {
    let body = tag.strip_prefix('k')?;
    let (whole, half) = match body.strip_suffix("p5") {
        Some(w) => (w, 1u32),
        None => (body, 0u32),
    };
    let k: u32 = whole.parse().ok()?;
    let k2 = k.checked_mul(2)?.checked_add(half)?;
    (k2 >= 2).then_some(k2)
}

/// One uniform half-bit width from a scalar or nested array.
fn uniform_width(val: &serde_json::Value) -> Result<u32, String> {
    let mut seen = None;
    collect_width(val, &mut seen)?;
    seen.ok_or_else(|| "empty width list".into())
}

fn scalar_width(val: &serde_json::Value) -> Option<Result<u32, String>> {
    if let Some(n) = val.as_u64() {
        return Some(
            u32::try_from(n)
                .ok()
                .and_then(|k| k.checked_mul(2))
                .filter(|&k2| k2 >= 2)
                .ok_or_else(|| format!("invalid width {n}")),
        );
    }
    let f = val.as_f64()?;
    let twice = (f * 2.0).round();
    if !f.is_finite() || (f * 2.0 - twice).abs() > 1e-6 || twice < 2.0 || twice > u32::MAX as f64 {
        return Some(Err(format!("invalid width {f}")));
    }
    Some(Ok(twice as u32))
}

fn collect_width(val: &serde_json::Value, seen: &mut Option<u32>) -> Result<(), String> {
    if let Some(res) = scalar_width(val) {
        let k2 = res?;
        if let Some(prev) = *seen
            && prev != k2
        {
            return Err(format!(
                "mixed widths {} and {} in one matrix. \
                 Pick a manifest with one width for each matrix",
                width_tag(prev),
                width_tag(k2),
            ));
        }
        *seen = Some(k2);
        return Ok(());
    }
    let items = val.as_array().ok_or("expected numeric or array width")?;
    if items.is_empty() {
        return Err("empty width list".into());
    }
    for item in items {
        collect_width(item, seen)?;
    }
    Ok(())
}

/// A layer's index file: side data for every width.
pub(crate) fn index_file(layer: usize) -> String {
    format!("experts/exlr8-layer-{layer:03}.index")
}

/// A layer's trellis codes at half-bit width `k2`.
pub(crate) fn codes_file(layer: usize, k2: u32) -> String {
    format!("experts/exlr8-layer-{layer:03}.{}", width_tag(k2))
}

/// Default shared expert width when omitted (at least K3).
pub(crate) fn shared_width(k2: u32) -> u32 {
    k2.max(6)
}

/// A layer and its expert name, past `prefix`.
pub(crate) fn split<'a>(name: &'a str, prefix: &str) -> Option<(usize, &'a str)> {
    let rest = name.strip_prefix(prefix)?;
    let (layer, local) = rest.split_once('.')?;
    let local = local.strip_prefix("mlp.")?;
    let ours = local.starts_with("experts.") || local.starts_with("shared_experts.");
    ours.then_some((layer.parse().ok()?, local))
}

/// Whether `local` names a shared expert and which projection.
pub(crate) fn target(local: &str) -> Option<(bool, Proj)> {
    let (shared, rest) = match local.strip_prefix("shared_experts.") {
        Some(r) => (true, r),
        None => (false, local.strip_prefix("experts.")?),
    };
    let head = rest.split('.').next()?;
    let head = head.strip_suffix("_proj").unwrap_or(head);
    Some((shared, Proj::named(head)?))
}

/// Routed and shared dimensions read from a layer index file.
#[derive(Clone, Copy)]
pub(crate) struct Sizes {
    pub(crate) hidden: usize,
    pub(crate) shared_hidden: usize,
    pub(crate) experts: usize,
    pub(crate) ffn: usize,
    pub(crate) shared_ffn: usize,
}

/// Whether the layer index stores gated 3-projection experts.
pub(crate) fn has_gate(idx: &File) -> bool {
    idx.slices()
        .iter()
        .any(|s| s.name.ends_with(".gate.svh") && !s.name.starts_with("shared."))
}

/// Routed and shared widths, experts, and ffn from index.
pub(crate) fn sizes(idx: &File, probe_k2: u32, shared_k2: u32) -> Option<Sizes> {
    let hidden = idx.shape("signs.in")?[0];
    let shared_hidden = idx.shape("shared.signs.in").map_or(hidden, |s| s[0]);
    let p = if has_gate(idx) { "gate" } else { "up" };
    let &[experts, ffn] = idx.shape(&format!("{}.{p}.svh", width_tag(probe_k2)))? else {
        return None;
    };
    let shared_ffn = idx
        .shape(&format!("shared.{}.{p}.svh", width_tag(shared_k2)))
        .and_then(|s| (s.len() == 2).then_some(s[1]))
        .unwrap_or(ffn);
    Some(Sizes {
        hidden,
        shared_hidden,
        experts,
        ffn,
        shared_ffn,
    })
}

/// A projection's codebook, from its codes file tensor names.
pub(crate) fn codebook(codes: &File, shared: bool, proj: Proj) -> Result<Codebook, Error> {
    let head = if shared { "shared." } else { "" };
    Ok(coded(
        View::plain(codes),
        &format!("{head}trellis.{}", proj.name()),
    )?
    .1)
}

/// The layer's slices: codes as trellis sets, rotations as floats.
pub(crate) fn offered(
    idx: &File,
    prefix: &str,
    layer: usize,
    gate_k2: u32,
    shared_gate_k2: u32,
    forms: Forms,
) -> Vec<Slice> {
    let Some(s) = sizes(idx, gate_k2, shared_gate_k2) else {
        return Vec::new();
    };
    let at = format!("{prefix}{layer}.mlp.");
    let slice = |name: String, shape: Vec<usize>, stored| Slice {
        name: format!("{at}{name}"),
        shape,
        stored,
    };
    let mut out = Vec::new();
    for (p, shape, shared_shape) in [
        (
            Proj::Gate,
            [s.ffn, s.hidden],
            [s.shared_ffn, s.shared_hidden],
        ),
        (Proj::Up, [s.ffn, s.hidden], [s.shared_ffn, s.shared_hidden]),
        (
            Proj::Down,
            [s.hidden, s.ffn],
            [s.shared_hidden, s.shared_ffn],
        ),
    ] {
        let Some(rform) = forms.routed[p as usize] else {
            continue;
        };
        let name = p.name();
        let [rows, cols] = shape;
        let set = vec![s.experts, rows, cols];
        out.push(slice(
            format!("experts.{name}.weight"),
            set,
            Stored::Form(rform),
        ));
        let (into, from) = (format!("experts.{name}.su"), format!("experts.{name}.sv"));
        out.push(slice(into, vec![s.experts, cols], Stored::F32));
        out.push(slice(from, vec![s.experts, rows], Stored::F32));
        if let Some(sform) = forms.shared.and_then(|s| s[p as usize]) {
            let stem = format!("shared_experts.{name}_proj");
            out.push(slice(
                format!("{stem}.weight"),
                shared_shape.to_vec(),
                Stored::Form(sform),
            ));
            out.push(slice(
                format!("{stem}.suh"),
                vec![shared_shape[1]],
                Stored::F32,
            ));
            out.push(slice(
                format!("{stem}.svh"),
                vec![shared_shape[0]],
                Stored::F32,
            ));
        }
    }
    for side in ["signs_in", "signs_out"] {
        out.push(slice(
            format!("experts.{side}"),
            vec![s.hidden],
            Stored::F32,
        ));
    }
    out
}

/// Each value repeated over its block of channels.
fn repeated(values: &[f32]) -> Vec<f32> {
    values.iter().flat_map(|v| [*v; BLOCK]).collect()
}

/// The layer's signs, as floats.
fn signs(idx: View<'_>, prefix: &str, which: &str) -> Result<Vec<f32>, Error> {
    let bytes = idx.bytes(&format!("{prefix}signs.{which}"))?;
    Ok(bytes.iter().map(|b| f32::from(*b as i8)).collect())
}

/// A rotation table or vector, from the index file.
pub(crate) fn floats(idx: View<'_>, local: &str, k2: u32) -> Result<Vec<f32>, Error> {
    let half = |name: String| idx.floats(&name);
    let tag = width_tag(k2);
    let signed = |which: &str, v: Vec<f32>| -> Result<Vec<f32>, Error> {
        let prefix = if idx.shape(&format!("shared.signs.{which}")).is_some() {
            "shared."
        } else {
            ""
        };
        let s = signs(idx, prefix, which)?;
        Ok(v.iter().zip(s).map(|(a, b)| a * b).collect())
    };
    match local {
        "experts.signs_in" => signs(idx, "", "in"),
        "experts.signs_out" => signs(idx, "", "out"),
        "experts.gate.su" | "experts.up.su" => {
            let p = &local["experts.".len()..local.len() - 3];
            Ok(repeated(&half(format!("{tag}.{p}.su_block"))?))
        }
        "experts.gate.sv" | "experts.up.sv" => {
            let p = &local["experts.".len()..local.len() - 3];
            half(format!("{tag}.{p}.svh"))
        }
        "experts.down.su" => half(format!("{tag}.down.suh")),
        "experts.down.sv" => Ok(repeated(&half(format!("{tag}.down.sv_block"))?)),
        "shared_experts.gate_proj.suh" | "shared_experts.up_proj.suh" => {
            let p = &local["shared_experts.".len()..local.len() - "_proj.suh".len()];
            let block = repeated(&half(format!("shared.{tag}.{p}.su_block"))?);
            signed("in", block)
        }
        "shared_experts.gate_proj.svh" | "shared_experts.up_proj.svh" => {
            let p = &local["shared_experts.".len()..local.len() - "_proj.svh".len()];
            half(format!("shared.{tag}.{p}.svh"))
        }
        "shared_experts.down_proj.suh" => half(format!("shared.{tag}.down.suh")),
        "shared_experts.down_proj.svh" => {
            let block = repeated(&half(format!("shared.{tag}.down.sv_block"))?);
            signed("out", block)
        }
        _ => Err(Error::Missing(local.into())),
    }
}

/// Axis ranges to read from a routed expert set.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Cut {
    pub(crate) experts: Option<(usize, usize)>,
    pub(crate) inner: Option<(u32, usize, usize)>,
}

/// A set or shared matrix as half-bit `k2` trellis codes.
pub(crate) fn packed(
    codes: &File,
    local: &str,
    s: Sizes,
    k2: u32,
    cut: Cut,
) -> Result<Vec<u8>, Error> {
    let missing = || Error::Missing(local.into());
    let (tensor, p) = match local.strip_prefix("shared_experts.") {
        Some(rest) => (true, rest.strip_suffix("_proj.weight").ok_or_else(missing)?),
        None => {
            let rest = local.strip_prefix("experts.").ok_or_else(missing)?;
            (false, rest.strip_suffix(".weight").ok_or_else(missing)?)
        }
    };
    let (hidden, ffn) = if tensor {
        (s.shared_hidden, s.shared_ffn)
    } else {
        (s.hidden, s.ffn)
    };
    let head = if tensor { "shared." } else { "" };
    let name = coded(View::plain(codes), &format!("{head}trellis.{p}"))?.0;
    let matrix = (hidden * ffn * k2 as usize / 16) as u64;
    let inner = if p == "down" { 2 } else { 1 };
    let alloc = |ffn_out: usize, body: usize| match p {
        "down" => trellis::alloc_packed(ffn_out, hidden, trellis::INPUT_SIDE, body),
        _ => trellis::alloc_packed(hidden, ffn_out, 1, body),
    };
    let (e_first, e_count) = cut.experts.unwrap_or((0, s.experts));
    let (out, ffn_out) = match cut.inner {
        Some((ax, f, c)) if ax == inner && f.is_multiple_of(BLOCK) && c.is_multiple_of(BLOCK) => {
            let entry = (hidden * BLOCK * k2 as usize / 16) as u64;
            let (off, take) = ((f / BLOCK) as u64 * entry, (c / BLOCK) * entry as usize);
            let mut buf = alloc(c, e_count * take);
            for (i, m) in (e_first..e_first + e_count).enumerate() {
                let at = m as u64 * matrix + off;
                let dst = trellis::HEAD + i * take;
                codes.read_into(&name, at, &mut buf[dst..dst + take])?;
            }
            (buf, c)
        }
        _ if cut.experts.is_some() => {
            let (at, n) = (e_first as u64 * matrix, e_count * matrix as usize);
            let mut buf = alloc(ffn, n);
            codes.read_into(&name, at, &mut buf[trellis::HEAD..])?;
            (buf, ffn)
        }
        _ => {
            let len = codes.byte_len(&name)? as usize;
            let mut buf = alloc(ffn, len);
            codes.read_into(&name, 0, &mut buf[trellis::HEAD..])?;
            (buf, ffn)
        }
    };
    let entries = &out[trellis::HEAD..];
    let per = hidden * ffn_out * k2 as usize / 16;
    if !tensor && per >= 16 && entries.chunks_exact(per).any(|c| c[..16] == [0; 16]) {
        return Err(Error::Format(format!("{name}: zero-filled expert slice")));
    }
    Ok(out)
}

/// The distinct widths of a mixed set, in order.
pub(crate) fn distinct(widths: &[u32]) -> Vec<u32> {
    let mut out = widths.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

/// A routed table, each expert's row from its width.
pub(crate) fn mixed_floats(idx: View<'_>, local: &str, widths: &[u32]) -> Result<Vec<f32>, Error> {
    let mut out = Vec::new();
    for k in distinct(widths) {
        let table = floats(idx, local, k)?;
        let row = table.len() / widths.len();
        out.resize(table.len(), 0.0);
        for (e, _) in widths.iter().enumerate().filter(|(_, w)| **w == k) {
            out[e * row..(e + 1) * row].copy_from_slice(&table[e * row..(e + 1) * row]);
        }
    }
    Ok(out)
}

/// A mixed set, filled one codes file at a time.
pub(crate) struct Mixed {
    pub(crate) bytes: Vec<u8>,
    /// Each kept expert: its index, width and byte offset.
    kept: Vec<(usize, u32, usize)>,
    /// Bytes to skip and take, for each bit of width.
    span: [usize; 2],
    stem: String,
    matrix: usize,
}

impl Mixed {
    /// The buffer for `local`, optionally sliced on axes.
    pub(crate) fn new(local: &str, s: Sizes, widths: &[u32], cut: Cut) -> Result<Self, Error> {
        let named = local.strip_prefix("experts.");
        let p = named
            .and_then(|rest| rest.strip_suffix(".weight"))
            .ok_or_else(|| Error::Missing(local.into()))?;
        if widths.len() != s.experts {
            let found = widths.len();
            return Err(Error::Format(format!(
                "{local}: {found} widths for {} experts",
                s.experts
            )));
        }
        if widths.iter().any(|k2| !k2.is_multiple_of(2)) {
            return Err(Error::DType(format!(
                "{local}: mixed half-integer expert widths unsupported"
            )));
        }
        let inner = if p == "down" { 2 } else { 1 };
        let whole = s.hidden * s.ffn / 8;
        let range = match cut.experts {
            Some((f, c)) => f..f + c,
            None => 0..s.experts,
        };
        let (span, ffn_out) = match cut.inner {
            Some((ax, f, c))
                if ax == inner && f.is_multiple_of(BLOCK) && c.is_multiple_of(BLOCK) =>
            {
                let entry = s.hidden * BLOCK / 8;
                ([f / BLOCK * entry, c / BLOCK * entry], c)
            }
            _ => ([0, whole], s.ffn),
        };
        let picked = &widths[range.clone()];
        let bits: Vec<u32> = picked.iter().map(|k2| k2 / 2).collect();
        let (bytes, at) = match p {
            "down" => trellis::alloc_mixed(ffn_out, s.hidden, trellis::INPUT_SIDE, &bits),
            _ => trellis::alloc_mixed(s.hidden, ffn_out, 1, &bits),
        };
        let kept = range.zip(picked).zip(at).map(|((e, k2), at)| (e, *k2, at));
        Ok(Self {
            bytes,
            kept: kept.collect(),
            span,
            stem: format!("trellis.{p}"),
            matrix: whole,
        })
    }

    /// Reads the experts `codes` holds at half-bit width `k2`.
    pub(crate) fn fill(&mut self, codes: &File, k2: u32) -> Result<(), Error> {
        let k = (k2 / 2) as usize;
        let name = coded(View::plain(codes), &self.stem)?.0;
        let [skip, take] = self.span.map(|n| n * k);
        for &(e, _, at) in self.kept.iter().filter(|kept| kept.1 == k2) {
            let from = (e * self.matrix * k + skip) as u64;
            let dst = &mut self.bytes[at..at + take];
            codes.read_into(&name, from, dst)?;
            if take >= 16 && dst[..16] == [0; 16] {
                return Err(Error::Format(format!("{name}: zero-filled expert slice")));
            }
        }
        Ok(())
    }
}

/// Stored `(channel, block)` side vector names for one expert projection.
pub(crate) fn side_vectors(shared: bool, k2: u32, proj: Proj) -> (String, String) {
    let pre = if shared { "shared." } else { "" };
    let tag = width_tag(k2);
    let p = proj.name();
    match proj {
        Proj::Down => (
            format!("{pre}{tag}.down.suh"),
            format!("{pre}{tag}.down.sv_block"),
        ),
        _ => (
            format!("{pre}{tag}.{p}.svh"),
            format!("{pre}{tag}.{p}.su_block"),
        ),
    }
}

/// Identifies one expert projection for checksum verification.
#[derive(Clone, Copy)]
pub(crate) struct Spec {
    pub(crate) layer: usize,
    pub(crate) shared: bool,
    pub(crate) k: u32,
    pub(crate) proj: Proj,
}

/// Verifies unmodified base expert checksums for `spec`.
pub(crate) fn verify_base(
    spec: Spec,
    mix: Option<&[u32]>,
    idx: &File,
    codes: &File,
) -> Result<(), Error> {
    let Spec {
        layer,
        shared,
        k: k2,
        proj,
    } = spec;
    let pre = if shared { "shared." } else { "" };
    let wtag = width_tag(k2);
    let tag = format!("{pre}{wtag}.");
    let p = proj.name();
    let (chan_k, block_k) = side_vectors(shared, k2, proj);
    let &[e_count, inter] = idx
        .shape(&chan_k)
        .ok_or_else(|| Error::Missing(chan_k.clone()))?
    else {
        return Err(Error::Format(format!("{chan_k}: expected 2D shape")));
    };
    let &[b_e, blocks] = idx
        .shape(&block_k)
        .ok_or_else(|| Error::Missing(block_k.clone()))?
    else {
        return Err(Error::Format(format!("{block_k}: expected 2D shape")));
    };
    if e_count == 0 || b_e != e_count || inter == 0 || !inter.is_multiple_of(128) || blocks == 0 {
        return Err(Error::Format(format!(
            "layer {layer} {tag}{p}: invalid expert vector shapes"
        )));
    }
    if idx.dtype(&chan_k) != Some("F16") || idx.dtype(&block_k) != Some("F16") {
        return Err(Error::Format(format!(
            "layer {layer} {tag}{p}: expected F16 side vectors"
        )));
    }
    let units = inter / 128;
    let hidden = blocks * 128;
    let chan = idx.bytes(&chan_k)?;
    let block = idx.bytes(&block_k)?;
    if chan.len() != e_count * inter * 2 || block.len() != e_count * blocks * 2 {
        return Err(Error::Format(format!(
            "layer {layer} {tag}{p}: wrong side vector byte length"
        )));
    }
    let idx_k = format!("{tag}index");
    let gated = idx.shape(&format!("{tag}gate.svh")).is_some();
    let n_projs = if gated { 3 } else { 2 };
    let p_idx = match (gated, proj) {
        (true, p) => p as usize,
        (false, Proj::Up) => 0,
        (false, Proj::Down) => 1,
        (false, Proj::Gate) => {
            return Err(Error::Format(format!(
                "layer {layer} {tag}gate: absent in 2-projection index"
            )));
        }
    };
    if idx.dtype(&idx_k) != Some("I64") || idx.shape(&idx_k) != Some(&[e_count, n_projs, units, 2])
    {
        return Err(Error::Format(format!(
            "layer {layer} {idx_k}: missing or malformed expert index"
        )));
    }
    let index = idx.i64s(&idx_k)?;
    let want = read_checksums(idx, &format!("{tag}checksum"), &[e_count, n_projs, units])?;
    let mix_k = format!("{pre}trellis.{p}.mix");
    let (tensor, cids) = if codes.shape(&mix_k).is_some() {
        let cb_k = format!("{pre}trellis.codebook");
        let ids = codes.bytes(&cb_k)?;
        if ids.len() != e_count {
            return Err(Error::Format(format!("{cb_k}: expected {e_count} ids")));
        }
        (mix_k, Some(ids))
    } else {
        (
            coded(View::plain(codes), &format!("{pre}trellis.{p}"))?.0,
            None,
        )
    };
    let (data_a, data_b) = codes
        .data_range(&tensor)
        .ok_or_else(|| Error::Missing(tensor.clone()))?;
    let unit_bytes = 8usize
        .checked_mul(k2 as usize)
        .and_then(|v| v.checked_mul(hidden))
        .ok_or_else(|| Error::Format(format!("layer {layer} {tag}{p}: unit size overflow")))?;
    if let Some(each) = mix
        && each.len() != e_count
    {
        return Err(Error::Format(format!(
            "layer {layer} {tag}{p}: {} widths for {e_count} experts",
            each.len()
        )));
    }
    let mut raw = vec![0u8; unit_bytes];
    for j in 0..e_count {
        if mix.is_some_and(|each| each[j] != k2) {
            continue;
        }
        let blk = &block[j * blocks * 2..(j + 1) * blocks * 2];
        for u in 0..units {
            let slot = (j * n_projs + p_idx) * units + u;
            let off = u64::try_from(index[slot * 2])
                .map_err(|_| Error::Format(format!("{idx_k}: negative offset")))?;
            let len = u64::try_from(index[slot * 2 + 1])
                .map_err(|_| Error::Format(format!("{idx_k}: negative length")))?;
            if len != unit_bytes as u64
                || off < data_a
                || off.checked_add(len).is_none_or(|end| end > data_b)
            {
                return Err(Error::Format(format!(
                    "layer {layer} expert {j} {p} unit {u} {wtag}: lies outside {tensor}"
                )));
            }
            codes.read_into(&tensor, off - data_a, &mut raw)?;
            let c0 = (j * inter + 128 * u) * 2;
            let mut h = Xxh64::new();
            h.update(&raw);
            h.update(&chan[c0..c0 + 256]);
            h.update(blk);
            if let Some(ids) = &cids {
                h.update(&[ids[j]]);
            }
            let got = h.finish();
            if got != want[slot] {
                return Err(Error::Format(format!(
                    "layer {layer} expert {j} {p} unit {u} {wtag}: base checksum {got:#x} != {:#x}",
                    want[slot]
                )));
            }
        }
    }
    Ok(())
}
