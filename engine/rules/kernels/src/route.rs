//! The fused MoE router and small-width top-k site and kernel.

use tessera_graph::{Op, Order, Select, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key, sites,
};

const LANES: usize = 32;
/// The standalone top-k declines wider rows.
const TOPK_MAX_WIDTH: usize = 2048;

tessera_lower::kernel_base! {
    abstract {
        // Kernel names for the router and the top-k.
        names: [&'static str; 2],
        // Entries: wave F32/BF16, wave512, wide F32/BF16.
        entries: [&'static str; 5],
    }
    concrete {
        // One lane writes each picked entry.
        max_k: ROUTE_MAX_K = 32;
        // A thread holds two registers for each slot.
        slots: ROUTE_PER_LANE = 8, knob 1..=127;
        // A group holds at most 1024 threads.
        warps: ROUTE_WIDE_WARPS = 8, knob 1..=32;
        // Warps per CTA for the 512-wide wave kernel.
        wave512_warps: ROUTE_WAVE512_WARPS = 4, knob 1..=8;
    }
}

/// The match, launch shape and shared memory read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["max_k", "slots", "warps", "wave512_warps"]
}

#[derive(Clone, Copy, Debug)]
struct RouteSpec {
    rows: usize,
    width: usize,
    k: usize,
    first: usize,
    whole: usize,
    has_bias: bool,
    bias_bf16: bool,
    add_bf16: bool,
    scores_bf16: bool,
    unit_bf16: bool,
    out_bf16: bool,
    route_mode: bool,
    write_ids: bool,
    route_scale: f32,
}

impl RouteSpec {
    fn load_key(&self) -> u64 {
        load_key((
            self.rows,
            self.width,
            self.k,
            self.has_bias,
            self.bias_bf16,
            self.add_bf16,
            self.scores_bf16,
            self.unit_bf16,
            self.out_bf16,
            self.route_mode,
            self.write_ids,
        ))
    }

    /// True when BF16 I/O or rounding flags are set.
    fn extended_flags(&self) -> bool {
        self.scores_bf16 || self.out_bf16 || self.add_bf16 || self.unit_bf16
    }
}

/// Fused router or top-k in one backend's file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.names[usize::from(!self.spec.route_mode)],
    sizes = [self.spec.rows, self.spec.width, self.spec.k],
    work = self.spec.rows * self.spec.width * self.spec.k,
    guess = GUESS * 0.25,
    accepts = route_accepts,
    emits = route_emits,
    needs = self.port.module.needs(self.group_bytes(), self.threads()),
    order = Order::PerConfig,
    source = self.port.source(self.tune, self.port.entries[self.entry_idx()]),
    launches = route_launches,
    load = route_load,
    load_key = load_key((self.spec.load_key(), self.port.names, self.tune)),
)]
struct Route {
    spec: RouteSpec,
    port: &'static Port,
    tune: Tune,
}

impl Route {
    /// Width fits the register-resident 512-wide wave path.
    fn wave512(&self) -> bool {
        let cap = self.tune.slots() * LANES;
        self.spec.width > cap.max(256) && self.spec.width <= 512
    }

    /// The row exceeds one lane group's registers.
    fn wide(&self) -> bool {
        !self.wave512() && self.spec.width > self.tune.slots() * LANES
    }

    fn entry_idx(&self) -> usize {
        if self.wave512() {
            2
        } else if self.wide() {
            if self.spec.extended_flags() { 4 } else { 3 }
        } else if self.spec.extended_flags() {
            1
        } else {
            0
        }
    }

    fn threads(&self) -> usize {
        if self.wave512() {
            self.tune.wave512_warps() * LANES
        } else if self.wide() {
            self.tune.warps() * LANES
        } else {
            LANES
        }
    }

    /// The picked scores, plus the wide entry's reduction.
    fn group_bytes(&self) -> usize {
        let max_k = self.tune.max_k();
        if self.wave512() {
            0
        } else if self.wide() {
            8 * (self.tune.warps() + max_k)
        } else {
            4 * max_k
        }
    }
}

fn route_accepts(k: &Route, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => {
            form.name()
                == if k.spec.scores_bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        1 if k.spec.has_bias => {
            form.name()
                == if k.spec.bias_bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        _ => true,
    }
}

fn route_emits(k: &Route, form: &dyn Stored) -> bool {
    if k.spec.route_mode {
        form.name()
            == if k.spec.out_bf16 {
                BF16_FORM.name()
            } else {
                F32_FORM.name()
            }
    } else {
        form.name() == "u32"
    }
}

fn route_load(k: &Route, _: usize) -> Option<Load> {
    let s = &k.spec;
    let threads = k.threads();
    let trips = if k.wide() {
        (s.k * s.width.div_ceil(threads)) as f64
    } else {
        s.k as f64
    };
    let sb = if s.scores_bf16 { 2 } else { 4 };
    let mut reads = vec![(sb * s.rows * s.width) as f64];
    if s.has_bias {
        let bw = if s.bias_bf16 { 2 } else { 4 };
        reads.push((bw * s.width) as f64);
    }
    let gate_b = if s.route_mode {
        if s.out_bf16 { 2 } else { 4 }
    } else {
        0
    };
    let id_b = if s.write_ids { 4 } else { 0 };
    let total_threads = if k.wave512() {
        s.rows * LANES
    } else {
        s.rows * threads
    };
    Some(Load {
        threads: total_threads,
        group: threads,
        trips,
        reads,
        written: ((gate_b + id_b) * s.rows * s.k) as f64,
        flight: 256.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

fn route_launches(k: &Route, step: &Step) -> Vec<Launch> {
    let s = &k.spec;
    let bias = if s.has_bias {
        step.read(1)
    } else {
        step.read(0)
    };
    let (out_gates, out_ids) = if !s.route_mode {
        (step.out(), step.out())
    } else if s.write_ids {
        (step.out(), step.out_at(1))
    } else {
        (step.out(), step.out())
    };
    let mode_flags = if s.extended_flags() {
        usize::from(s.route_mode)
            | (usize::from(s.scores_bf16) << 8)
            | (usize::from(s.out_bf16) << 9)
            | (usize::from(s.add_bf16) << 10)
            | (usize::from(s.unit_bf16) << 11)
    } else {
        usize::from(s.route_mode)
    };
    let args = vec![
        step.read(0),
        bias,
        out_gates,
        out_ids,
        Arg::value(&s.route_scale),
        Arg::count(s.rows),
        Arg::count(s.width),
        Arg::count(s.k),
        Arg::count(s.first),
        Arg::count(s.whole),
        Arg::count(usize::from(s.has_bias)),
        Arg::count(usize::from(s.bias_bf16)),
        Arg::count(mode_flags),
        Arg::count(usize::from(s.write_ids)),
    ];
    let across = if k.wave512() {
        s.rows.div_ceil(k.tune.wave512_warps())
    } else {
        s.rows
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: k.threads(),
    };
    vec![Launch { args, shape }]
}

fn form_is_bf16(name: &str) -> Option<bool> {
    match name {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// Matches `scores` or unshared `scores + bias`.
fn match_bias(tree: &Tree, top_x: T, scores: T, width: usize) -> Option<Option<(T, bool, bool)>> {
    if top_x == scores {
        return Some(None);
    }
    let &[left, right] = tree.inner(top_x, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let add_bf16 = form_is_bf16(tree.node(top_x).form.name())?;
    for (s, b) in [(left, right), (right, left)] {
        if s != scores {
            continue;
        }
        let bn = tree.node(b);
        if tree.elements(b) != width || bn.shape.last() != Some(&width) {
            continue;
        }
        let Some(bf16) = form_is_bf16(bn.form.name()) else {
            continue;
        };
        return Some(Some((b, bf16, add_bf16)));
    }
    None
}

/// Matches `[Scale(s)] -> UnitSum -> Take(scores, TopK(scores [+ bias]))`.
fn match_fused_route(tree: &Tree, at: T, port: &'static Port, tune: Tune) -> Option<Draft> {
    let node = tree.node(at);
    let out_bf16 = form_is_bf16(node.form.name())?;
    let (unit_id, route_scale) = match node.term {
        Term::Stage(Stage::Scale(scale)) => {
            let inner = node.args[0];
            if tree.root(inner) {
                return None;
            }
            (inner, scale)
        }
        Term::Stage(Stage::UnitSum) => (at, 1.0f32),
        _ => return None,
    };
    let un = tree.node(unit_id);
    if un.term != Term::Stage(Stage::UnitSum) {
        return None;
    }
    let unit_form_bf16 = form_is_bf16(un.form.name())?;
    let unit_bf16 = unit_id != at && unit_form_bf16;
    let take_id = un.args[0];
    let &[scores, ids] = tree.inner(take_id, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    let take_bf16 = form_is_bf16(tree.node(take_id).form.name())?;
    let scores_bf16 = form_is_bf16(tree.node(scores).form.name())?;
    if take_bf16 && !scores_bf16 {
        return None;
    }
    let top: sites::Top = tree.site(ids)?;
    if top.rows == 0
        || top.width == 0
        || top.k == 0
        || top.k > tune.max_k()
        || top.k > top.width
        || top.first != 0
        || top.whole != top.width
    {
        return None;
    }
    if tree.elements(scores) != top.rows * top.width
        || tree.node(scores).shape.last() != Some(&top.width)
    {
        return None;
    }
    let bias = match_bias(tree, top.x, scores, top.width)?;
    let (has_bias, bias_bf16, add_bf16, reads) = match bias {
        Some((b, bf16, add_bf)) => (true, bf16, add_bf, vec![scores, b]),
        None => (false, false, false, vec![scores]),
    };
    let write_ids = tree.root(ids);
    let spec = RouteSpec {
        rows: top.rows,
        width: top.width,
        k: top.k,
        first: top.first,
        whole: top.whole,
        has_bias,
        bias_bf16,
        add_bf16,
        scores_bf16,
        unit_bf16,
        out_bf16,
        route_mode: true,
        write_ids,
        route_scale,
    };
    let mut draft = Draft::new(Route { spec, port, tune }, reads, top.rows * top.k);
    if write_ids {
        draft = draft.also(ids, top.rows * top.k);
    }
    Some(draft)
}

/// Drafts the router or top-k with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let site: Option<sites::Top> = tree.site(at);
    let target = Target {
        rows: site.map_or(0, |top| top.rows as u64),
        chip: &tree.chip,
    };
    let tune = port.tune(&tree.knobs, &target);
    if let Some(draft) = match_fused_route(tree, at, port, tune) {
        return Some(Ok(vec![draft]));
    }
    let top: sites::Top = tree.site(at)?;
    if top.rows == 0 || top.width == 0 || top.k == 0 {
        return Some(Err("empty top_k dimensions".into()));
    }
    if top.k > tune.max_k() || top.width > TOPK_MAX_WIDTH {
        return Some(Err(format!(
            "width {} or k {} outside wave top_k",
            top.width, top.k
        )));
    }
    let Some(scores_bf16) = form_is_bf16(tree.node(top.x).form.name()) else {
        return Some(Err("route requires f32 or bf16 input".into()));
    };
    let spec = RouteSpec {
        rows: top.rows,
        width: top.width,
        k: top.k,
        first: top.first,
        whole: top.whole,
        has_bias: false,
        bias_bf16: false,
        add_bf16: false,
        scores_bf16,
        unit_bf16: false,
        out_bf16: false,
        route_mode: false,
        write_ids: true,
        route_scale: 1.0,
    };
    Some(Ok(vec![Draft::new(
        Route { spec, port, tune },
        [top.x],
        top.rows * top.k,
    )]))
}
