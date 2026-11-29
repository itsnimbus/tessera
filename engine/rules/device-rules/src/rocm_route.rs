//! Native ROCm wave32 fused MoE router and small-width top-k rule.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::{Op, Order, Select, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree, load_key,
    sites,
};

const KERNEL: &str = include_str!("rocm_route.cu");
const MAX_K: usize = 32;
const WAVE_MAX_WIDTH: usize = 256;
const TOPK_MAX_WIDTH: usize = 2048;
const WAVE_SMEM: usize = MAX_K * 4;
const WIDE_SMEM: usize = (8 + MAX_K) * 8;

pub fn rocm_route_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_route.kernel", KERNEL))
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
    route_mode: bool,
    write_ids: bool,
    route_scale: f32,
}

impl RouteSpec {
    fn entry(&self) -> &'static str {
        if self.width <= WAVE_MAX_WIDTH {
            "rocm_route_wave"
        } else {
            "rocm_route_wide"
        }
    }

    fn threads(&self) -> usize {
        if self.width <= WAVE_MAX_WIDTH {
            32
        } else {
            256
        }
    }

    fn smem(&self) -> usize {
        if self.width <= WAVE_MAX_WIDTH {
            WAVE_SMEM
        } else {
            WIDE_SMEM
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.route_mode { "rocm_moe_route" } else { "rocm_topk_small" },
    sizes = [self.0.rows, self.0.width, self.0.k],
    work = self.0.rows * self.0.width * self.0.k,
    guess = GUESS * 0.25,
    accepts = route_accepts,
    emits = route_emits,
    needs = route_needs(&self.0),
    order = Order::PerConfig,
    source = Source::rocm(rocm_route_source(), self.0.entry()),
    launches = route_launches,
    load = route_load,
    load_key = load_key((
        self.0.rows,
        self.0.width,
        self.0.k,
        self.0.has_bias,
        self.0.bias_bf16,
        self.0.route_mode,
        self.0.write_ids,
    )),
)]
struct RocmRoute(RouteSpec);

fn route_accepts(k: &RocmRoute, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == F32_FORM.name(),
        1 if k.0.has_bias => {
            form.name()
                == if k.0.bias_bf16 {
                    BF16_FORM.name()
                } else {
                    F32_FORM.name()
                }
        }
        _ => true,
    }
}

fn route_emits(k: &RocmRoute, form: &dyn Stored) -> bool {
    if k.0.route_mode {
        f32_only(k, form)
    } else {
        form.name() == "u32"
    }
}

fn route_needs(s: &RouteSpec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: s.smem(),
        group_threads: s.threads(),
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn route_load(k: &RocmRoute, _: usize) -> Option<Load> {
    let s = &k.0;
    let threads = s.threads();
    let trips = if s.width <= WAVE_MAX_WIDTH {
        s.k as f64
    } else {
        (s.k * s.width.div_ceil(256)) as f64
    };
    let mut reads = vec![(4 * s.rows * s.width) as f64];
    if s.has_bias {
        let bw = if s.bias_bf16 { 2 } else { 4 };
        reads.push((bw * s.width) as f64);
    }
    let out_cnt = usize::from(s.route_mode) + usize::from(s.write_ids);
    Some(Load {
        threads: s.rows * threads,
        group: threads,
        trips,
        reads,
        written: (4 * out_cnt * s.rows * s.k) as f64,
        flight: 256.0,
        group_bytes: s.smem() as f64,
        ..Load::default()
    })
}

fn route_launches(k: &RocmRoute, step: &Step) -> Vec<Launch> {
    let s = &k.0;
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
        Arg::count(usize::from(s.route_mode)),
        Arg::count(usize::from(s.write_ids)),
    ];
    let shape = Shape::Grid {
        across: s.rows,
        down: 1,
        threads: s.threads(),
    };
    vec![Launch { args, shape }]
}

/// Checks if `top_x` is `scores` or unshared `scores + bias[width]`.
fn match_bias(tree: &Tree, top_x: T, scores: T, width: usize) -> Option<Option<(T, bool)>> {
    if top_x == scores {
        return Some(None);
    }
    let &[left, right] = tree.inner(top_x, &Term::Stage(Stage::Add))? else {
        return None;
    };
    if tree.node(top_x).form.name() != F32_FORM.name() {
        return None;
    }
    for (s, b) in [(left, right), (right, left)] {
        if s != scores {
            continue;
        }
        let bn = tree.node(b);
        if tree.elements(b) != width || bn.shape.last() != Some(&width) {
            continue;
        }
        let bf16 = match bn.form.name() {
            "f32" => false,
            "bf16" => true,
            _ => continue,
        };
        return Some(Some((b, bf16)));
    }
    None
}

/// Matches `[Scale(s)] -> UnitSum -> Take(scores, TopK(scores [+ bias]))`.
fn match_fused_route(tree: &Tree, at: T) -> Option<Draft> {
    let node = tree.node(at);
    if node.form.name() != F32_FORM.name() {
        return None;
    }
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
    if un.term != Term::Stage(Stage::UnitSum) || un.form.name() != F32_FORM.name() {
        return None;
    }
    let take_id = un.args[0];
    let &[scores, ids] = tree.inner(take_id, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    if tree.node(take_id).form.name() != F32_FORM.name()
        || tree.node(scores).form.name() != F32_FORM.name()
    {
        return None;
    }
    let top: sites::Top = tree.site(ids)?;
    if top.rows == 0
        || top.width == 0
        || top.k == 0
        || top.k > MAX_K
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
    let (has_bias, bias_bf16, reads) = match bias {
        Some((b, bf16)) => (true, bf16, vec![scores, b]),
        None => (false, false, vec![scores]),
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
        route_mode: true,
        write_ids,
        route_scale,
    };
    let mut draft = Draft::new(RocmRoute(spec), reads, top.rows * top.k);
    if write_ids {
        draft = draft.also(ids, top.rows * top.k);
    }
    Some(draft)
}

fn check_route(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if let Some(draft) = match_fused_route(tree, at) {
        return Some(Ok(vec![draft]));
    }
    let top: sites::Top = tree.site(at)?;
    if top.rows == 0 || top.width == 0 || top.k == 0 {
        return Some(Err("empty top_k dimensions".into()));
    }
    if top.k > MAX_K || top.width > TOPK_MAX_WIDTH {
        return Some(Err(format!(
            "width {} or k {} outside wave top_k",
            top.width, top.k
        )));
    }
    if tree.node(top.x).form.name() != F32_FORM.name() {
        return Some(Err("rocm_route requires f32 input".into()));
    }
    let spec = RouteSpec {
        rows: top.rows,
        width: top.width,
        k: top.k,
        first: top.first,
        whole: top.whole,
        has_bias: false,
        bias_bf16: false,
        route_mode: false,
        write_ids: true,
        route_scale: 1.0,
    };
    Some(Ok(vec![Draft::new(
        RocmRoute(spec),
        [top.x],
        top.rows * top.k,
    )]))
}

rocm_rule!("rocm_route", check = check_route);
