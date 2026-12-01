//! The choices lowering takes, as data a search can edit.

use crate::form::{Load, Pins, Site, Spot, in_scope, matches, named};
use crate::module::table::{acts, tabled, value};
use crate::module::{Entry, Target};
use crate::rule::{Rule, gather};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tessera_codegen::kept::{self, Layout};
use tessera_graph::{DType, Graph, NodeId, Op, PathSeg, Region, layers, sums_ranks};

/// Operand precision a matrix unit may round to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Compute {
    /// Keep f32 precision through multi-pass splits.
    #[default]
    Exact,
    /// Native 1-pass bf16 MMA with f32 accumulation.
    Bf16,
}

/// Choices to favor, bar and pin when lowering a model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    /// The form each weight, activation, kept row and output uses.
    #[serde(default)]
    pub pins: Pins,
    /// The dtype each cross-rank sum's parts cross as.
    #[serde(default)]
    pub sums: Wires,
    /// Operand precision for matrix-unit kernels.
    #[serde(default)]
    pub compute: Compute,
    /// Dtype overrides by spot. `settle` folds them in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dtype: Vec<Dtype>,
    /// Kernel shape values by `kernel:knob`.
    #[serde(default, skip_serializing_if = "Knobs::is_empty")]
    pub shape: Knobs,
    /// A rule to pick wherever it applies, whatever it costs.
    #[serde(default)]
    pub favor: Option<String>,
    /// Fail lowering unless `favor` covers at least one step.
    #[serde(default)]
    pub require_favored: bool,
    /// Kernels never to choose, by name.
    #[serde(default)]
    pub barred: Vec<String>,
    /// Choices for the nodes of some regions only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scoped: Vec<Scoped>,
    /// How launches go to the device.
    #[serde(default)]
    pub launch: Launching,
    /// Where kept rows lie, by slot and position.
    #[serde(default = "dense", with = "by_name")]
    pub kept: &'static dyn Layout,
    /// Shared paged KV row capacity across all slots.
    #[serde(default)]
    pub kept_rows: Option<usize>,
    /// Split `(kv_vram_rows, index_vram_rows)` for sparse MLA models.
    #[serde(default)]
    pub index_rows: Option<(usize, usize)>,
    /// Rules made at run time, beside the linked ones.
    #[serde(skip)]
    pub rules: Vec<&'static Rule>,
    /// Model config JSON passed to runtime rules.
    #[serde(skip)]
    pub config: Option<String>,
}

/// Kernel choices for the nodes of the regions `at` names.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scoped {
    /// A pattern over labels such as `layer.3.attention`. `*` is any run.
    pub at: String,
    /// A rule that wins here wherever it applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub favor: Option<String>,
    /// Rules and kernels never chosen here, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub barred: Vec<String>,
    /// A kernel whose way wins here wherever it is offered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pick: Option<String>,
    /// Matrix-unit operand precision here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute: Option<Compute>,
}

/// Each node's label: `head`, `layer.<k>[.<kind>]` or `tail`.
pub fn labels(g: &Graph) -> Vec<String> {
    let layers = layers(g);
    let first = layers
        .iter()
        .map(|(_, i)| g.regions[*i].start.0 as usize)
        .min()
        .unwrap_or(0);
    let mut out: Vec<String> = (0..g.nodes.len())
        .map(|i| if i < first { "head" } else { "tail" }.into())
        .collect();
    let mut set = |r: &Region, label: String| {
        for at in &mut out[r.start.0 as usize..r.end.0 as usize] {
            at.clone_from(&label);
        }
    };
    let kind = |r: &Region| format!("{:?}", r.kind).to_lowercase();
    let inside = |r: &Region, o: &Region| o.start <= r.start && r.end <= o.end && r != o;
    for (k, i) in &layers {
        let layer = &g.regions[*i];
        set(layer, format!("layer.{k}"));
        for r in g.regions.iter().filter(|r| inside(r, layer)) {
            set(r, format!("layer.{k}.{}", kind(r)));
        }
    }
    // A trimmed picking layer keeps only its blocks.
    for r in g.regions.iter().filter(|r| r.kind.block()) {
        let held = layers.iter().any(|(_, i)| inside(r, &g.regions[*i]));
        let before = layers.iter().filter(|(_, i)| g.regions[*i].end <= r.start);
        let last = before
            .max_by_key(|(_, i)| g.regions[*i].end)
            .map(|(k, _)| k + 1);
        if let Some(k) = last.filter(|_| !held) {
            set(r, format!("layer.{k}.{}", kind(r)));
        }
    }
    out
}

/// Wire dtypes for cross-rank sums, below model pins.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wires {
    /// The wire of sums no pattern names, else setup's.
    #[serde(default)]
    pub all: Option<DType>,
    /// Patterns over each sum's weight path. The last match wins.
    #[serde(default)]
    pub named: Vec<(String, DType)>,
    /// Scopes over each sum's region label, above `named`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spots: Vec<(String, DType)>,
}

impl Wires {
    /// Pins the sums of `g` the model left unpinned.
    pub fn pin(&self, mut g: Graph) -> Graph {
        let labels = (!self.spots.is_empty()).then(|| labels(&g));
        for at in 0..g.nodes.len() {
            let n = &g.nodes[at];
            if !sums_ranks(&n.op) || n.numerics.is_some_and(|m| m.wire.is_some()) {
                continue;
            }
            let name = source(&g, n.args[0]).map(PathSeg::dotted);
            let named =
                name.and_then(|name| self.named.iter().rev().find(|(p, _)| matches(p, &name)));
            let label = labels.as_ref().map(|l| l[at].as_str());
            let spot = label.and_then(|l| self.spots.iter().rev().find(|(p, _)| in_scope(p, l)));
            let wire = spot.or(named).map(|(_, w)| *w).or(self.all);
            if let (Some(wire), Some(num)) = (wire, &mut g.nodes[at].numerics) {
                num.wire = Some(wire);
            }
        }
        g
    }
}

/// The weight path of the first matmul below `id`.
fn source(g: &Graph, mut id: NodeId) -> Option<&[PathSeg]> {
    loop {
        let n = g.node(id);
        id = match &n.op {
            Op::Weight(w) => return Some(&g.weights[*w as usize].path),
            Op::Matmul => n.args[1],
            _ => *n.args.first()?,
        };
    }
}

fn dense() -> &'static dyn Layout {
    kept::DENSE
}

/// A layout in a recipe is its name.
mod by_name {
    use super::*;

    pub fn serialize<S: Serializer>(l: &&'static dyn Layout, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(l.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<&'static dyn Layout, D::Error> {
        let name = String::deserialize(d)?;
        kept::named(&name).ok_or_else(|| serde::de::Error::custom(format!("no layout {name}")))
    }
}

/// Launch-time choices, each taken where the device allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Launching {
    /// Record a whole plan once and replay it.
    pub graphs: bool,
    /// Let each generated kernel start before the last one ends.
    pub pdl: bool,
}

impl Default for Launching {
    fn default() -> Self {
        Self {
            graphs: true,
            pdl: true,
        }
    }
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            pins: Pins::default(),
            sums: Wires::default(),
            compute: Compute::default(),
            dtype: Vec::new(),
            shape: Knobs::default(),
            favor: None,
            require_favored: false,
            barred: Vec::new(),
            scoped: Vec::new(),
            launch: Launching::default(),
            kept: dense(),
            kept_rows: None,
            index_rows: None,
            rules: Vec::new(),
            config: None,
        }
    }
}

impl Recipe {
    /// Shares a paged KV pool of `rows` rows across slots.
    pub fn share_kept(&mut self, rows: usize) {
        self.kept_rows = Some(rows);
        if self.kept.page().is_none() {
            self.kept = kept::named("paged").expect("paged layout");
        }
    }

    /// Sizes sparse KV and dense index VRAM pools separately.
    pub fn share_index(&mut self, kv_rows: usize, index_rows: usize) {
        self.index_rows = Some((kv_rows, index_rows));
    }

    /// Folds the dtype rules into the pins, sums and compute.
    pub fn settle(&mut self) {
        for rule in std::mem::take(&mut self.dtype) {
            rule.apply(self);
        }
    }

    pub fn load(path: &Path) -> Result<Self, std::io::Error> {
        let text = std::fs::read_to_string(path)?;
        let mut recipe: Self = serde_json::from_str(&text).map_err(std::io::Error::other)?;
        recipe.settle();
        Ok(recipe)
    }
}

/// Each site a dtype rule can name, by its name.
pub const SITES: [(&str, Site); 7] = [
    ("norm", Site::Norm),
    ("softmax", Site::Softmax),
    ("logits", Site::Logits),
    ("router", Site::Router),
    ("residual", Site::Residual),
    ("attention", Site::Attention),
    ("matmul", Site::Matmul),
];

/// The setting one rule changes.
#[derive(Clone, Debug, PartialEq)]
enum Set {
    Activations(&'static dyn Load),
    Site(Site, &'static dyn Load),
    Kept(&'static dyn Load),
    Outputs(&'static dyn Load),
    Wire(DType),
    Operand(Compute),
}

/// One `[scope][@spot][:property]=dtype` override.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "(String, String)", into = "(String, String)")]
pub struct Dtype {
    spot: String,
    value: String,
    /// A region scope or weight path pattern. Empty fits all.
    path: String,
    set: Set,
}

fn is_region_label(pat: &str) -> bool {
    matches!(pat, "head" | "tail" | "layer") || pat.starts_with("layer.")
}

fn is_region_scope(pat: &str) -> bool {
    pat == "*" || pat.starts_with("*.") || is_region_label(pat)
}

fn push_spot(pins: &mut Pins, at: &str, set: Set) {
    let mut spot = Spot {
        at: at.into(),
        activations: None,
        kept: None,
        sites: BTreeMap::new(),
    };
    match set {
        Set::Activations(form) => spot.activations = Some(form),
        Set::Site(site, form) => {
            spot.sites.insert(site, form);
        }
        Set::Kept(form) => spot.kept = Some(form),
        _ => return,
    }
    pins.spots.push(spot);
}

fn store(value: &str) -> Result<&'static dyn Load, String> {
    match named(value) {
        Some(f) if f.stores() && f.dtype().is_float() => Ok(f),
        Some(_) => Err(format!("form {value} is not a writable float")),
        None => Err(format!("no form called {value}")),
    }
}

fn plain_store(value: &str) -> Result<&'static dyn Load, String> {
    match named(value) {
        Some(f) if crate::form::kept_writable(f) => Ok(f),
        Some(_) => Err(format!("form {value} is not a writable KV form")),
        None => Err(format!("no form called {value}")),
    }
}

fn wire(value: &str) -> Result<DType, String> {
    match value {
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::Bf16),
        "f16" => Ok(DType::F16),
        "fp8" => Ok(DType::Fp8),
        _ => Err(format!("no wire dtype called {value}")),
    }
}

fn operand(value: &str) -> Result<Compute, String> {
    match value {
        "f32" => Ok(Compute::Exact),
        "bf16" => Ok(Compute::Bf16),
        _ => Err(format!("no operand dtype called {value}")),
    }
}

impl Dtype {
    /// Parses a spot and its dtype.
    pub fn new(spot: &str, value: &str) -> Result<Self, String> {
        let (rest, property) = match spot.rsplit_once(':') {
            Some((rest, property)) => (rest, Some(property)),
            None => (spot, None),
        };
        let (path, kind) = match rest.rsplit_once('@') {
            Some((path, kind)) => (path, Some(kind)),
            None => (rest, None),
        };
        let site = |kind: &str| SITES.iter().find(|(name, _)| *name == kind).map(|s| s.1);
        let set = match (kind, property) {
            (Some("sum") | None, Some("wire")) | (Some("sum"), None) => Set::Wire(wire(value)?),
            (Some("matmul") | None, Some("operand")) => Set::Operand(operand(value)?),
            (Some("activation"), Some("store") | None) | (None, Some("store")) => {
                Set::Activations(store(value)?)
            }
            (Some("kept"), Some("store") | None) => Set::Kept(plain_store(value)?),
            (Some("output"), Some("store") | None) => Set::Outputs(store(value)?),
            (Some(kind), Some("store") | None) => match site(kind) {
                Some(site) => Set::Site(site, store(value)?),
                None => return Err(format!("no spot called {kind} in `{spot}`")),
            },
            _ => return Err(format!("`{spot}` names no dtype a rule can set")),
        };
        if !path.is_empty() {
            match set {
                Set::Outputs(_) => {
                    return Err(format!("`{spot}`: output dtype cannot take a scope"));
                }
                Set::Wire(_) => {}
                _ if !is_region_scope(path) => {
                    return Err(format!("`{spot}`: invalid region scope `{path}`"));
                }
                _ => {}
            }
        }
        Ok(Self {
            spot: spot.into(),
            value: value.into(),
            path: path.into(),
            set,
        })
    }

    /// Parses `spot=dtype`, the flag form.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.rsplit_once('=') {
            Some((spot, value)) => Self::new(spot, value),
            None => Err(format!("`{text}` is not spot=dtype")),
        }
    }

    /// Sets this rule's dtype in `recipe`.
    fn apply(&self, recipe: &mut Recipe) {
        if self.path.is_empty() {
            let pins = std::mem::take(&mut recipe.pins);
            let has_spots = !pins.spots.is_empty();
            recipe.pins = match self.set {
                Set::Activations(form) => pins.activations(form),
                Set::Site(site, form) => pins.site(site, form),
                Set::Kept(form) => pins.kept(form),
                Set::Outputs(form) => pins.outputs(form),
                Set::Wire(_) | Set::Operand(_) => pins,
            };
            if has_spots {
                push_spot(&mut recipe.pins, "*", self.set.clone());
            }
            match self.set {
                Set::Wire(wire) => {
                    recipe.sums.all = Some(wire);
                    recipe.sums.named.push(("*".into(), wire));
                    if !recipe.sums.spots.is_empty() {
                        recipe.sums.spots.push(("*".into(), wire));
                    }
                }
                Set::Operand(compute) => {
                    recipe.compute = compute;
                    if recipe.scoped.iter().any(|s| s.compute.is_some()) {
                        recipe.scoped.push(Scoped {
                            at: "*".into(),
                            compute: Some(compute),
                            ..Default::default()
                        });
                    }
                }
                _ => {}
            }
            return;
        }
        match self.set {
            Set::Activations(_) | Set::Site(_, _) | Set::Kept(_) => {
                push_spot(&mut recipe.pins, &self.path, self.set.clone());
            }
            Set::Wire(wire) if is_region_label(&self.path) => {
                recipe.sums.spots.push((self.path.clone(), wire));
            }
            Set::Wire(wire) => recipe.sums.named.push((self.path.clone(), wire)),
            Set::Operand(compute) => recipe.scoped.push(Scoped {
                at: self.path.clone(),
                compute: Some(compute),
                ..Default::default()
            }),
            Set::Outputs(_) => {}
        }
    }
}

impl TryFrom<(String, String)> for Dtype {
    type Error = String;

    fn try_from((spot, value): (String, String)) -> Result<Self, String> {
        Self::new(&spot, &value)
    }
}

impl From<Dtype> for (String, String) {
    fn from(d: Dtype) -> Self {
        (d.spot, d.value)
    }
}

/// One shape number a kernel reads, with its legal range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Knob {
    pub kernel: &'static str,
    pub name: &'static str,
    pub least: u64,
    pub most: u64,
    pub default: Option<u64>,
}

gather! {
    #[gather]
    pub static KNOBS: scattered_collect::ScatteredSlice<Knob>;
}

static GUEST_KNOBS: OnceLock<Mutex<Vec<Knob>>> = OnceLock::new();

/// Registers a runtime knob for validation and lookup.
pub fn register_knob(knob: Knob) {
    let mut guard = GUEST_KNOBS
        .get_or_init(Mutex::default)
        .lock()
        .expect("knobs");
    let same = |k: &Knob| k.kernel == knob.kernel && k.name == knob.name;
    if KNOBS.iter().any(same) {
        return;
    }
    if let Some(slot) = guard
        .iter_mut()
        .find(|k| k.kernel == knob.kernel && k.name == knob.name)
    {
        *slot = knob;
    } else {
        guard.push(knob);
    }
}

/// Every registered knob, static and guest, by kernel and name.
pub fn knobs() -> Vec<Knob> {
    let mut all: Vec<Knob> = KNOBS.iter().copied().collect();
    let guard = GUEST_KNOBS
        .get_or_init(Mutex::default)
        .lock()
        .expect("knobs");
    all.extend(guard.iter().copied());
    all.sort_by_key(|k| (k.kernel, k.name));
    all
}

/// Finds a registered static or guest knob.
pub fn find_knob(kernel: &str, name: &str) -> Option<Knob> {
    if let Some(k) = KNOBS.iter().find(|k| k.kernel == kernel && k.name == name) {
        return Some(*k);
    }
    let guard = GUEST_KNOBS
        .get_or_init(Mutex::default)
        .lock()
        .expect("knobs");
    guard
        .iter()
        .find(|k| k.kernel == kernel && k.name == name)
        .copied()
}

/// Each empty range, out-of-range default, and duplicate name.
pub fn knob_faults() -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = Vec::new();
    for k in KNOBS.iter() {
        let spot = (k.kernel, k.name);
        if k.least > k.most {
            out.push(format!("{}:{} has an empty range", k.kernel, k.name));
        }
        if let Some(val) = k.default
            && !(k.least..=k.most).contains(&val)
        {
            out.push(format!(
                "{}:{} default {val} is outside {}..={}",
                k.kernel, k.name, k.least, k.most
            ));
        }
        if seen.contains(&spot) {
            out.push(format!("{}:{} is declared twice", k.kernel, k.name));
        }
        seen.push(spot);
    }
    out
}

/// Declares a knob that shape rules may set.
#[macro_export]
macro_rules! knob {
    ($kernel:literal, $name:literal, $least:expr, $most:expr) => {
        $crate::knob!(@emit $kernel, $name, $least, $most, None);
    };
    ($kernel:literal, $name:literal, $least:expr, $most:expr, $default:expr) => {
        $crate::knob!(@emit $kernel, $name, $least, $most, Some($default));
    };
    (@emit $kernel:literal, $name:literal, $least:expr, $most:expr, $default:expr) => {
        const _: () = {
            $crate::rule::scatter! {
                #[scatter($crate::KNOBS)]
                static KNOB: $crate::Knob = $crate::Knob {
                    kernel: $kernel,
                    name: $name,
                    least: $least,
                    most: $most,
                    default: $default,
                };
            }
        };
    };
}

/// One plain knob read observed while explaining a plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KnobRead {
    pub rule: &'static str,
    pub kernel: String,
    pub name: String,
    pub value: Option<usize>,
    pub default: Option<u64>,
    pub from: &'static str,
    pub chosen: bool,
}

#[derive(Debug)]
struct KnobTrace {
    active: bool,
    rule: &'static str,
    reads: Vec<KnobRead>,
}

/// The plan scope a bound `Knobs` resolves against.
#[derive(Clone, Debug)]
struct Scope {
    rows: Option<u64>,
    chip: String,
}

/// Kernel shape values by `kernel:knob`. The last match wins.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(try_from = "Vec<(String, u64)>", into = "Vec<(String, u64)>")]
pub struct Knobs {
    entries: Vec<(String, u64)>,
    scope: Option<Scope>,
    trace: Option<Arc<Mutex<KnobTrace>>>,
}

impl PartialEq for Knobs {
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Knobs {
    /// Splits `kernel:knob=value[,tests]` without checking known knobs.
    pub fn split_flag(text: &str) -> Result<(&str, &str, u64), String> {
        let (head, tests) = match text.split_once(',') {
            Some((head, tests)) => (head, Some(tests)),
            None => (text, None),
        };
        let Some((spot, raw)) = head.rsplit_once('=') else {
            return Err(format!("`{text}` is not kernel:knob=value"));
        };
        let Some((kernel, name)) = spot.split_once(':') else {
            return Err(format!("`{text}` is not kernel:knob=value"));
        };
        let value = raw
            .parse::<u64>()
            .map_err(|_| format!("`{text}` is not kernel:knob=value"))?;
        if let Some(tests) = tests {
            Self::entry(&format!("{spot},{tests}"), value)?;
        }
        Ok((kernel, name, value))
    }

    /// The entry a `kernel:knob[,rows=4..8][,chip=name]` spot names.
    fn entry(spot: &str, value: u64) -> Result<(&str, Entry<'_>), String> {
        let bad = || format!("`{spot}` is not kernel:knob[,rows=first..last][,chip=name]");
        let mut parts = spot.split(',');
        let (kernel, name) = parts
            .next()
            .and_then(|p| p.split_once(':'))
            .ok_or_else(bad)?;
        let mut entry = Entry {
            name,
            value: value as usize,
            rows: None,
            chip: None,
            fault: "",
        };
        for part in parts {
            match part.split_once('=') {
                Some(("chip", chip)) if !chip.is_empty() => entry.chip = Some(chip),
                Some(("rows", span)) => {
                    let (from, to) = span.split_once("..").unwrap_or((span, span));
                    let ends = from.parse::<u64>().ok().zip(to.parse::<u64>().ok());
                    entry.rows = Some(ends.filter(|(from, to)| from <= to).ok_or_else(bad)?);
                }
                _ => return Err(bad()),
            }
        }
        Ok((kernel, entry))
    }

    /// Each entry set for `kernel`, in order.
    fn set_for<'a>(&'a self, kernel: &str) -> Vec<Entry<'a>> {
        let mut out = Vec::new();
        for (spot, value) in &self.entries {
            if let Ok((k, entry)) = Self::entry(spot, *value)
                && k == kernel
            {
                out.push(entry);
            }
        }
        out
    }

    /// Sets `kernel:knob[,rows=4..8][,chip=name]`. Both rows ends count.
    pub fn set(&mut self, spot: &str, value: u64) -> Result<(), String> {
        let (kernel, entry) = Self::entry(spot, value)?;
        let mut set = self.set_for(kernel);
        set.push(entry);
        // The flag as typed: the value, then the tests.
        let (head, tests) = spot.split_at(spot.find(',').unwrap_or(spot.len()));
        if !acts(None, [&[], &set], set.len() - 1) {
            return Err(format!("`{head}={value}{tests}` changes nothing"));
        }
        if let Some(chip) = entry.chip.filter(|chip| !tabled(chip, None)) {
            return Err(format!(
                "`{head}={value}{tests}`: chip `{chip}` is outside the platform tables"
            ));
        }
        match find_knob(kernel, entry.name) {
            Some(k) if (k.least..=k.most).contains(&value) => {
                self.entries.push((spot.into(), value));
                Ok(())
            }
            Some(k) => Err(format!("`{spot}` takes {} to {}", k.least, k.most)),
            None => Err(format!("no kernel knob called `{spot}`")),
        }
    }

    /// Parses `kernel:knob=value[,rows=first..last][,chip=name]`.
    pub fn parse(&mut self, text: &str) -> Result<(), String> {
        let (head, tests) = match text.split_once(',') {
            Some((head, tests)) => (head, format!(",{tests}")),
            None => (text, String::new()),
        };
        let pair = head.rsplit_once('=');
        match pair.and_then(|(spot, v)| Some((spot, v.parse().ok()?))) {
            Some((spot, value)) => self.set(&format!("{spot}{tests}"), value),
            None => Err(format!("`{text}` is not kernel:knob=value")),
        }
    }

    /// Binds `rows` and `chip` for `get` lookups.
    pub fn for_plan(&self, rows: Option<u64>, chip: &str) -> Self {
        Self {
            entries: self.entries.clone(),
            scope: Some(Scope {
                rows,
                chip: chip.into(),
            }),
            trace: None,
        }
    }

    /// As `for_plan`, recording plain `get` reads during explain.
    pub(crate) fn for_plan_traced(&self, rows: Option<u64>, chip: &str) -> Self {
        Self {
            entries: self.entries.clone(),
            scope: Some(Scope {
                rows,
                chip: chip.into(),
            }),
            trace: Some(Arc::new(Mutex::new(KnobTrace {
                active: true,
                rule: "",
                reads: Vec::new(),
            }))),
        }
    }

    /// Names the rule currently proposing under a traced scope.
    pub(crate) fn set_rule(&self, rule: &'static str) {
        if let Some(trace) = &self.trace
            && let Ok(mut guard) = trace.lock()
        {
            guard.rule = rule;
        }
    }

    /// Stops tracing and returns every recorded plain knob read.
    pub(crate) fn take_reads(&self) -> Vec<KnobRead> {
        let Some(trace) = &self.trace else {
            return Vec::new();
        };
        let Ok(mut guard) = trace.lock() else {
            return Vec::new();
        };
        guard.active = false;
        guard.rule = "";
        std::mem::take(&mut guard.reads)
    }

    /// The last entry for `knob` that holds at `target`.
    pub fn at(&self, kernel: &str, knob: &str, target: &Target) -> Option<usize> {
        value(knob, None, [&[], &self.set_for(kernel)], None, target)
    }

    fn lookup(&self, kernel: &str, knob: &str) -> Option<usize> {
        let chip = match &self.scope {
            Some(Scope {
                rows: Some(rows),
                chip,
            }) => {
                return self.at(kernel, knob, &Target { rows: *rows, chip });
            }
            Some(Scope { rows: None, chip }) => Some(chip.as_str()),
            None => None,
        };
        let mut out = None;
        for entry in self.set_for(kernel) {
            if entry.name != knob || entry.rows.is_some() {
                continue;
            }
            if entry.chip.is_none_or(|want| chip == Some(want)) {
                out = Some(entry.value);
            }
        }
        out
    }

    fn record(&self, kernel: &str, knob: &str, value: Option<usize>) {
        let Some(trace) = &self.trace else {
            return;
        };
        let Ok(mut guard) = trace.lock() else {
            return;
        };
        if !guard.active || guard.rule.is_empty() {
            return;
        }
        let rule = guard.rule;
        let dup = guard
            .reads
            .iter()
            .any(|r| r.rule == rule && r.kernel == kernel && r.name == knob && r.value == value);
        if dup {
            return;
        }
        let default = find_knob(kernel, knob).and_then(|k| k.default);
        let from = match (value, default) {
            (Some(_), _) => "recipe",
            (None, Some(_)) => "default",
            (None, None) => "unset",
        };
        guard.reads.push(KnobRead {
            rule,
            kernel: kernel.into(),
            name: knob.into(),
            value,
            default,
            from,
            chosen: false,
        });
    }

    /// The value of `kernel:knob` at this scope.
    pub fn get(&self, kernel: &str, knob: &str) -> Option<usize> {
        let out = self.lookup(kernel, knob);
        if self.trace.is_some() {
            self.record(kernel, knob, out);
        }
        out
    }

    /// Active `(kernel:knob, value)` pairs for this scope.
    pub fn resolved(&self) -> Vec<(String, u64)> {
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for (spot, value) in &self.entries {
            let Ok((kernel, entry)) = Self::entry(spot, *value) else {
                continue;
            };
            let key = (kernel, entry.name);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            if let Some(got) = self.lookup(kernel, entry.name) {
                out.push((format!("{kernel}:{}", entry.name), got as u64));
            }
        }
        out
    }

    /// These values, then `later`'s.
    pub fn then(&self, later: &Knobs) -> Knobs {
        Knobs {
            entries: self.entries.iter().chain(&later.entries).cloned().collect(),
            scope: later.scope.clone().or_else(|| self.scope.clone()),
            trace: later.trace.clone().or_else(|| self.trace.clone()),
        }
    }

    pub(crate) fn entries(&self) -> &[(String, u64)] {
        &self.entries
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl TryFrom<Vec<(String, u64)>> for Knobs {
    type Error = String;

    fn try_from(pairs: Vec<(String, u64)>) -> Result<Self, String> {
        let mut knobs = Knobs::default();
        for (spot, value) in pairs {
            knobs.set(&spot, value)?;
        }
        Ok(knobs)
    }
}

impl From<Knobs> for Vec<(String, u64)> {
    fn from(k: Knobs) -> Self {
        k.entries
    }
}
