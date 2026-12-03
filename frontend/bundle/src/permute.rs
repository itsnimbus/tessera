//! Load-time per-layer expert axis permutation for balanced EP sharding.

use std::collections::{BTreeSet, HashMap};
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::Filed;
use tessera_engine::trellis::{self, HEAD, MIX_ROW, MIX_TABLE};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

/// Environment variable naming an expert permutation spec.
pub(crate) const ENV: &str = "TESSERA_EXPERT_PERM";

/// How to build per-layer expert permutations at load time.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PermSpec {
    /// Interleave experts across `bins` ranks by `e % bins`.
    Mod(usize),
    /// Snake-pack experts by `router_bias` across `bins` ranks.
    Bias(usize),
    /// Explicit `new_idx -> old_idx` map keyed by checkpoint layer.
    Map(HashMap<usize, Vec<usize>>),
}

/// Metadata for one tensor slice permuted along axis 0.
#[derive(Clone)]
struct Entry {
    layer: usize,
    shape: Vec<usize>,
    stored: Stored,
}

/// Offer wrapper that permutes axis 0 of per-expert tensors.
pub(crate) struct PermuteOffer {
    inner: Box<dyn Offer>,
    experts: usize,
    perms: HashMap<usize, Vec<usize>>,
    entries: HashMap<String, Entry>,
}

/// Reads `TESSERA_EXPERT_PERM` from settings and wraps `inner` when enabled.
pub(crate) fn wrap_from_env(
    inner: Box<dyn Offer>,
    experts: usize,
    dense_layers: usize,
) -> Result<Box<dyn Offer>> {
    let Some(raw) = tessera_frontend_settings::current_expert_perm() else {
        return Ok(inner);
    };
    let spec_str = raw.trim();
    if spec_str.is_empty() || spec_str.eq_ignore_ascii_case("none") || spec_str == "identity" {
        return Ok(inner);
    }
    let spec = parse_spec(spec_str, experts, dense_layers, &inner.slices())?;
    let wrapped = PermuteOffer::new(inner, spec, experts, dense_layers)?;
    eprintln!(
        "tessera: expert permutation enabled ({spec_str}) for {} MoE layers",
        wrapped.perms.len()
    );
    Ok(Box::new(wrapped))
}

/// Parses a `mod:<n>`, `bias:<n>`, or JSON permutation spec.
pub(crate) fn parse_spec(
    raw: &str,
    experts: usize,
    dense_layers: usize,
    slices: &[Slice],
) -> Result<PermSpec> {
    if let Some(rest) = raw
        .strip_prefix("mod:")
        .or_else(|| raw.strip_prefix("stride:"))
    {
        let bins: usize = rest
            .parse()
            .map_err(|_| format!("{ENV}: invalid bin count {rest:?}"))?;
        if bins == 0 {
            return Err(format!("{ENV}: bin count must be positive").into());
        }
        return Ok(PermSpec::Mod(bins));
    }
    if let Some(rest) = raw.strip_prefix("bias:") {
        let bins: usize = rest
            .parse()
            .map_err(|_| format!("{ENV}: invalid bin count {rest:?}"))?;
        if bins == 0 {
            return Err(format!("{ENV}: bin count must be positive").into());
        }
        return Ok(PermSpec::Bias(bins));
    }
    let path = Path::new(raw);
    if !path.exists() {
        return Err(format!(
            "{ENV}: expected mod:<n>, bias:<n>, or existing JSON path; got {raw:?}"
        )
        .into());
    }
    let text = std::fs::read_to_string(path)?;
    parse_json(&text, experts, dense_layers, slices)
}

/// Parses a JSON permutation file into a checkpoint-layer map.
pub(crate) fn parse_json(
    text: &str,
    experts: usize,
    dense_layers: usize,
    slices: &[Slice],
) -> Result<PermSpec> {
    let val: serde_json::Value = serde_json::from_str(text)?;
    let moe_layers = discover_moe_layers(slices, experts, dense_layers);
    let mut map = HashMap::new();
    if let Some(arr) = val.as_array() {
        if arr.len() == moe_layers.len() {
            for (&layer, item) in moe_layers.iter().zip(arr) {
                map.insert(layer, parse_perm_array(item, experts, layer)?);
            }
        } else {
            for (layer, item) in arr.iter().enumerate() {
                if layer >= dense_layers && !item.is_null() {
                    map.insert(layer, parse_perm_array(item, experts, layer)?);
                }
            }
        }
        return Ok(PermSpec::Map(map));
    }
    let obj = val
        .as_object()
        .ok_or("expert permutation JSON must be an object or array")?;
    let layers_obj = match obj.get("layers") {
        Some(inner) => inner
            .as_object()
            .ok_or("expert permutation JSON \"layers\" must be an object")?,
        None => obj,
    };
    for (k, v) in layers_obj {
        let Ok(layer) = k.parse::<usize>() else {
            continue;
        };
        if layer < dense_layers {
            continue;
        }
        map.insert(layer, parse_perm_array(v, experts, layer)?);
    }
    if map.is_empty() {
        return Err("expert permutation JSON matched zero MoE layers".into());
    }
    Ok(PermSpec::Map(map))
}

fn parse_perm_array(val: &serde_json::Value, experts: usize, layer: usize) -> Result<Vec<usize>> {
    let arr = val
        .as_array()
        .ok_or_else(|| format!("layer {layer}: permutation must be an array"))?;
    let mut perm = Vec::with_capacity(arr.len());
    for item in arr {
        let idx = item
            .as_u64()
            .ok_or_else(|| format!("layer {layer}: permutation entry must be an integer"))?;
        perm.push(idx as usize);
    }
    validate_perm(&perm, experts, layer)?;
    Ok(perm)
}

/// Validates that `perm` is a bijection on `0..experts`.
pub(crate) fn validate_perm(perm: &[usize], experts: usize, layer: usize) -> Result<()> {
    if perm.len() != experts {
        return Err(format!(
            "layer {layer}: permutation length {} != {experts}",
            perm.len()
        )
        .into());
    }
    let mut seen = vec![false; experts];
    for &old in perm {
        if old >= experts {
            return Err(format!("layer {layer}: expert id {old} out of range 0..{experts}").into());
        }
        if seen[old] {
            return Err(format!("layer {layer}: duplicate expert id {old} in permutation").into());
        }
        seen[old] = true;
    }
    Ok(())
}

/// Builds a strided `e % bins` permutation for `experts` experts.
pub(crate) fn mod_perm(experts: usize, bins: usize) -> Vec<usize> {
    let mut perm = Vec::with_capacity(experts);
    for r in 0..bins {
        let mut e = r;
        while e < experts {
            perm.push(e);
            e += bins;
        }
    }
    perm
}

/// Builds a snake-packed permutation across `bins` ranks sorted by `scores`.
pub(crate) fn snake_perm(scores: &[f32], bins: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    let mut buckets: Vec<Vec<usize>> = (0..bins).map(|_| Vec::new()).collect();
    let period = bins * 2;
    for (i, e) in order.into_iter().enumerate() {
        let pos = i % period;
        let bin = if pos < bins { pos } else { period - 1 - pos };
        buckets[bin].push(e);
    }
    buckets.into_iter().flatten().collect()
}

/// Splits `model.layers.<l>.<tail>` or `layers.<l>.<tail>`.
fn split_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name
        .strip_prefix("model.layers.")
        .or_else(|| name.strip_prefix("layers."))?;
    let (num, tail) = rest.split_once('.')?;
    Some((num.parse().ok()?, tail))
}

/// True when `tail` names a router bias vector.
fn is_router_bias(tail: &str) -> bool {
    matches!(
        tail,
        "mlp.gate.e_score_correction_bias"
            | "mlp.gate.e_score_correction_bias.weight"
            | "feed_forward.router_bias"
            | "feed_forward.router_bias.weight"
    )
}

/// True when `tail` names a per-expert tensor.
fn is_per_expert_tail(tail: &str) -> bool {
    matches!(
        tail,
        "mlp.gate.linear"
            | "mlp.gate.linear.weight"
            | "mlp.gate.weight"
            | "feed_forward.gate_kernel"
            | "feed_forward.gate_kernel.weight"
            | "mlp.gate.e_score_correction_bias"
            | "mlp.gate.e_score_correction_bias.weight"
            | "feed_forward.router_bias"
            | "feed_forward.router_bias.weight"
            | "mlp.experts.post_expert_norm"
            | "mlp.experts.post_expert_norm.weight"
            | "feed_forward.expert_output_norm.scale"
            | "feed_forward.expert_output_norm.scale.weight"
            | "mlp.experts.up.weight"
            | "mlp.experts.up.su"
            | "mlp.experts.up.sv"
            | "mlp.experts.down.weight"
            | "mlp.experts.down.su"
            | "mlp.experts.down.sv"
            | "mlp.experts.gate.weight"
            | "mlp.experts.gate.su"
            | "mlp.experts.gate.sv"
            | "mlp.experts.up_proj"
            | "mlp.experts.up_proj.weight"
            | "mlp.experts.down_proj"
            | "mlp.experts.down_proj.weight"
            | "mlp.experts.gate_proj"
            | "mlp.experts.gate_proj.weight"
            | "feed_forward.up_proj"
            | "feed_forward.up_proj.weight"
            | "feed_forward.down_proj"
            | "feed_forward.down_proj.weight"
            | "feed_forward.gate_proj"
            | "feed_forward.gate_proj.weight"
    )
}

fn discover_moe_layers(slices: &[Slice], experts: usize, dense_layers: usize) -> Vec<usize> {
    let mut set = BTreeSet::new();
    for s in slices {
        if let Some((l, tail)) = split_layer(&s.name)
            && l >= dense_layers
            && s.shape.first().copied() == Some(experts)
            && is_per_expert_tail(tail)
        {
            set.insert(l);
        }
    }
    set.into_iter().collect()
}

pub(crate) fn check_range(
    name: &str,
    (first, count): (usize, usize),
    limit: usize,
) -> Read<(usize, usize)> {
    let ok = first.checked_add(count).is_some_and(|end| end <= limit);
    if !ok {
        return Err(CpError::Format(format!(
            "{name} range {first}..+{count} exceeds {limit}"
        )));
    }
    Ok((first, count))
}

fn read_u32(bytes: &[u8], at: usize) -> Read<u32> {
    let raw: [u8; 4] = bytes
        .get(at..at + 4)
        .ok_or_else(|| CpError::Format("truncated trellis header".into()))?
        .try_into()
        .expect("4 bytes");
    Ok(u32::from_le_bytes(raw))
}

fn read_u64(bytes: &[u8], at: usize) -> Read<u64> {
    let raw: [u8; 8] = bytes
        .get(at..at + 8)
        .ok_or_else(|| CpError::Format("truncated trellis mixed table".into()))?
        .try_into()
        .expect("8 bytes");
    Ok(u64::from_le_bytes(raw))
}

impl PermuteOffer {
    /// Wraps `inner` with validated per-layer expert permutations.
    pub(crate) fn new(
        inner: Box<dyn Offer>,
        spec: PermSpec,
        experts: usize,
        dense_layers: usize,
    ) -> Result<Self> {
        let slices = inner.slices();
        let moe_layers = discover_moe_layers(&slices, experts, dense_layers);
        let mut perms: HashMap<usize, Vec<usize>> = HashMap::new();
        match spec {
            PermSpec::Mod(bins) => {
                let p = mod_perm(experts, bins);
                for l in moe_layers {
                    perms.insert(l, p.clone());
                }
            }
            PermSpec::Bias(bins) => {
                let mut bias_names: HashMap<usize, String> = HashMap::new();
                for s in &slices {
                    if let Some((l, tail)) = split_layer(&s.name)
                        && l >= dense_layers
                        && s.shape == [experts]
                        && is_router_bias(tail)
                    {
                        bias_names.insert(l, s.name.clone());
                    }
                }
                if bias_names.is_empty() {
                    return Err("bias permutation requires router_bias tensors".into());
                }
                for l in moe_layers {
                    let p = match bias_names.get(&l) {
                        Some(name) => snake_perm(&inner.floats(name)?, bins),
                        None => mod_perm(experts, bins),
                    };
                    perms.insert(l, p);
                }
            }
            PermSpec::Map(map) => {
                for (l, p) in map {
                    validate_perm(&p, experts, l)?;
                    perms.insert(l, p);
                }
            }
        }
        let mut entries = HashMap::new();
        for s in &slices {
            if let Some((l, tail)) = split_layer(&s.name)
                && perms.contains_key(&l)
                && s.shape.first().copied() == Some(experts)
                && is_per_expert_tail(tail)
            {
                entries.insert(
                    s.name.clone(),
                    Entry {
                        layer: l,
                        shape: s.shape.clone(),
                        stored: s.stored,
                    },
                );
            }
        }
        Ok(Self {
            inner,
            experts,
            perms,
            entries,
        })
    }

    fn read_one_packed(
        &self,
        name: &str,
        old: usize,
        inner_axis: Option<(u32, usize, usize)>,
    ) -> Read<Vec<u8>> {
        match inner_axis {
            Some(ax) => self.inner.packed_axes(name, (old, 1), ax),
            None => self.inner.packed_axis(name, 0, (old, 1)),
        }
    }

    fn permute_trellis(
        &self,
        name: &str,
        form: &'static dyn tessera_engine::storage::Form,
        chosen: &[usize],
        inner_axis: Option<(u32, usize, usize)>,
    ) -> Read<Vec<u8>> {
        if chosen.is_empty() {
            return Err(CpError::Format(format!("{name}: empty expert slice")));
        }
        let first = self.read_one_packed(name, chosen[0], inner_axis)?;
        if first.len() < HEAD {
            return Err(CpError::Format(format!("{name}: truncated trellis buffer")));
        }
        let inp = read_u32(&first, 0)? as usize;
        let out_dim = read_u32(&first, 4)? as usize;
        let one_body = form.bytes(inp * out_dim) - form.bytes(0);
        let body_len = first.len() - HEAD;
        if body_len == one_body {
            let mut out = Vec::with_capacity(HEAD + chosen.len() * one_body);
            out.extend_from_slice(&first[..HEAD]);
            out.extend_from_slice(&first[HEAD..]);
            for &old in &chosen[1..] {
                let part = self.read_one_packed(name, old, inner_axis)?;
                if part.len() != HEAD + one_body {
                    return Err(CpError::Format(format!(
                        "{name}: expected {} bytes for expert {old}, got {}",
                        HEAD + one_body,
                        part.len()
                    )));
                }
                out.extend_from_slice(&part[HEAD..]);
            }
            return Ok(out);
        }
        if body_len == self.experts * one_body {
            let mut out = Vec::with_capacity(HEAD + chosen.len() * one_body);
            out.extend_from_slice(&first[..HEAD]);
            for &old in chosen {
                let at = HEAD + old * one_body;
                out.extend_from_slice(&first[at..at + one_body]);
            }
            return Ok(out);
        }
        Err(CpError::Format(format!(
            "{name}: unexpected trellis byte length {} (one={one_body})",
            first.len()
        )))
    }

    fn permute_trellis_mix(
        &self,
        name: &str,
        chosen: &[usize],
        inner_axis: Option<(u32, usize, usize)>,
    ) -> Read<Vec<u8>> {
        if chosen.is_empty() {
            return Err(CpError::Format(format!("{name}: empty mixed slice")));
        }
        let first = self.read_one_packed(name, chosen[0], inner_axis)?;
        let inp = read_u32(&first, 0)? as usize;
        let out_dim = read_u32(&first, 4)? as usize;
        let side = read_u32(&first, 8)?;
        let n_in_buf = read_u32(&first, HEAD)? as usize;
        if n_in_buf == self.experts {
            let mut widths = Vec::with_capacity(chosen.len());
            let mut spans = Vec::with_capacity(chosen.len());
            for &old in chosen {
                let row = MIX_TABLE + MIX_ROW * old;
                let off = read_u64(&first, row)? as usize;
                let k = read_u32(&first, row + 8)?;
                let len = inp * out_dim * k as usize / 8;
                widths.push(k);
                spans.push((off, len));
            }
            let (mut out, at) = trellis::alloc_mixed(inp, out_dim, side, &widths);
            for (dst_off, (src_off, len)) in at.into_iter().zip(spans) {
                out[dst_off..dst_off + len].copy_from_slice(&first[src_off..src_off + len]);
            }
            return Ok(out);
        }
        if n_in_buf != 1 {
            return Err(CpError::Format(format!(
                "{name}: expected 1 or {} mixed experts, got {n_in_buf}",
                self.experts
            )));
        }
        let mut parts = Vec::with_capacity(chosen.len());
        let mut widths = Vec::with_capacity(chosen.len());
        let push_one = |buf: Vec<u8>,
                        parts: &mut Vec<(Vec<u8>, usize, usize)>,
                        widths: &mut Vec<u32>|
         -> Read<()> {
            let off = read_u64(&buf, MIX_TABLE)? as usize;
            let k = read_u32(&buf, MIX_TABLE + 8)?;
            let len = inp * out_dim * k as usize / 8;
            if off + len > buf.len() {
                return Err(CpError::Format(format!("{name}: truncated mixed expert")));
            }
            widths.push(k);
            parts.push((buf, off, len));
            Ok(())
        };
        push_one(first, &mut parts, &mut widths)?;
        for &old in &chosen[1..] {
            let buf = self.read_one_packed(name, old, inner_axis)?;
            if read_u32(&buf, HEAD)? != 1 {
                return Err(CpError::Format(format!(
                    "{name}: expected 1 mixed expert for id {old}"
                )));
            }
            push_one(buf, &mut parts, &mut widths)?;
        }
        let (mut out, at) = trellis::alloc_mixed(inp, out_dim, side, &widths);
        for (dst_off, (buf, src_off, len)) in at.into_iter().zip(parts) {
            out[dst_off..dst_off + len].copy_from_slice(&buf[src_off..src_off + len]);
        }
        Ok(out)
    }

    fn permute_plain_packed(
        &self,
        name: &str,
        entry: &Entry,
        form: &'static dyn tessera_engine::storage::Form,
        chosen: &[usize],
        inner_axis: Option<(u32, usize, usize)>,
    ) -> Read<Vec<u8>> {
        if form.name().ends_with("_rot") {
            return Err(CpError::Format(format!(
                "{name}: cannot permute rotated form {}",
                form.name()
            )));
        }
        let head = form.bytes(0);
        if let Some((ax, f, c)) = inner_axis {
            let raw = self.inner.packed_axis(name, ax, (f, c))?;
            let body = raw
                .len()
                .checked_sub(head)
                .ok_or_else(|| CpError::Format(format!("{name}: truncated buffer")))?;
            if !body.is_multiple_of(self.experts) {
                return Err(CpError::Format(format!(
                    "{name}: body {body} not divisible by {}",
                    self.experts
                )));
            }
            let stride = body / self.experts;
            let mut out = Vec::with_capacity(head + chosen.len() * stride);
            out.extend_from_slice(&raw[..head]);
            for &old in chosen {
                let at = head + old * stride;
                out.extend_from_slice(&raw[at..at + stride]);
            }
            return Ok(out);
        }
        let inner_elems: usize = entry.shape[1..].iter().product();
        if !inner_elems.is_multiple_of(form.block()) {
            return Err(CpError::Format(format!(
                "{name}: inner elements {inner_elems} not aligned to {} block {}",
                form.name(),
                form.block()
            )));
        }
        let one_body = form.bytes(inner_elems) - head;
        if chosen.len() < self.experts && entry.shape.len() == 3 && !chosen.is_empty() {
            let probe = self
                .inner
                .packed_rows(name, (chosen[0], 1))
                .or_else(|_| self.inner.packed_axis(name, 0, (chosen[0], 1)));
            if let Ok(first) = probe {
                if first.len() == head + one_body {
                    let mut out = Vec::with_capacity(head + chosen.len() * one_body);
                    out.extend_from_slice(&first[..head]);
                    out.extend_from_slice(&first[head..]);
                    for &old in &chosen[1..] {
                        let part = self
                            .inner
                            .packed_rows(name, (old, 1))
                            .or_else(|_| self.inner.packed_axis(name, 0, (old, 1)))?;
                        out.extend_from_slice(&part[head..head + one_body]);
                    }
                    return Ok(out);
                }
                if first.len() == head + self.experts * one_body {
                    let mut out = Vec::with_capacity(head + chosen.len() * one_body);
                    out.extend_from_slice(&first[..head]);
                    for &old in chosen {
                        let at = head + old * one_body;
                        out.extend_from_slice(&first[at..at + one_body]);
                    }
                    return Ok(out);
                }
            }
        }
        let raw = self.inner.packed(name)?;
        let want = head + self.experts * one_body;
        if raw.len() != want {
            return Err(CpError::Format(format!(
                "{name}: expected {want} bytes, got {}",
                raw.len()
            )));
        }
        let mut out = Vec::with_capacity(head + chosen.len() * one_body);
        out.extend_from_slice(&raw[..head]);
        for &old in chosen {
            let at = head + old * one_body;
            out.extend_from_slice(&raw[at..at + one_body]);
        }
        Ok(out)
    }

    fn permute_packed(
        &self,
        name: &str,
        entry: &Entry,
        range: (usize, usize),
        inner_axis: Option<(u32, usize, usize)>,
    ) -> Read<Vec<u8>> {
        let (first, count) = check_range(name, range, self.experts)?;
        let perm = &self.perms[&entry.layer];
        let chosen = &perm[first..first + count];
        let Stored::Form(form) = entry.stored else {
            return Err(CpError::DType(format!("{name} has non-form storage")));
        };
        if form.name().starts_with("trellis_mix") {
            self.permute_trellis_mix(name, chosen, inner_axis)
        } else if form.name().starts_with("trellis_") && !form.name().ends_with("_rot") {
            self.permute_trellis(name, form, chosen, inner_axis)
        } else {
            self.permute_plain_packed(name, entry, form, chosen, inner_axis)
        }
    }
}

impl Offer for PermuteOffer {
    fn slices(&self) -> Vec<Slice> {
        self.inner.slices()
    }

    fn mixed_widths(&self, name: &str) -> Option<Vec<u32>> {
        let widths = self.inner.mixed_widths(name)?;
        let Some(entry) = self.entries.get(name) else {
            return Some(widths);
        };
        let perm = &self.perms[&entry.layer];
        Some(perm.iter().map(|&old| widths[old]).collect())
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let raw = self.inner.floats(name)?;
        let Some(entry) = self.entries.get(name) else {
            return Ok(raw);
        };
        let perm = &self.perms[&entry.layer];
        if !raw.len().is_multiple_of(self.experts) {
            return Err(CpError::Format(format!(
                "{name}: float len {} not divisible by {}",
                raw.len(),
                self.experts
            )));
        }
        let stride = raw.len() / self.experts;
        let mut out = Vec::with_capacity(raw.len());
        for &old in perm {
            out.extend_from_slice(&raw[old * stride..(old + 1) * stride]);
        }
        Ok(out)
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }

    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }

    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.entries.contains_key(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        match self.entries.get(name) {
            Some(entry) => self.permute_packed(name, entry, (0, self.experts), None),
            None => self.inner.packed(name),
        }
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        match self.entries.get(name) {
            Some(entry) => self.permute_packed(name, entry, rows, None),
            None => self.inner.packed_rows(name, rows),
        }
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        match self.entries.get(name) {
            Some(entry) => self.permute_packed(name, entry, rows, None),
            None => self.inner.packed_share(name, rows),
        }
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        match self.entries.get(name) {
            Some(entry) if axis == 0 => self.permute_packed(name, entry, range, None),
            Some(entry) => self.permute_packed(
                name,
                entry,
                (0, self.experts),
                Some((axis, range.0, range.1)),
            ),
            None => self.inner.packed_axis(name, axis, range),
        }
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        match self.entries.get(name) {
            Some(entry) => self.permute_packed(name, entry, axis0, Some(inner)),
            None => self.inner.packed_axes(name, axis0, inner),
        }
    }
}
