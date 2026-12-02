//! Fused CUDA HyperConn pre-mix kernels: down+inject and up-mix.

use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree,
    load_key,
};

mod up_mix;

const THREADS: usize = 256;
const DOWN_INJ_SMEM: usize = 3 * (128 + 128) * 32 * 2;
const UP_MIX_SMEM: usize = 2 * (128 + 64) * 32 * 4;
const HC_STREAMS: usize = 4;
const MIN_ROWS: usize = 32;
const MAX_ROWS: usize = 1 << 24;
const MAX_DIM: usize = 1 << 20;
const MAX_DOWN_INJ_COLS: usize = 512;

mod base {
    use super::{Draft, T, Tree, check_hc_down_inject};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            hcm_threads: HCM_THREADS = 256;
            hcm_groups: HCM_GROUPS = 2;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["hcm_threads", "hcm_groups"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        check_hc_down_inject(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "hc_mix.cu",
    base = base,
    rule = "cuda_hc_down_inject",
}

/// Fused CUDA HyperConn down and inject projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_down_inject",
    sizes = [self.rows, self.k, self.n_dn, self.n_inj],
    work = self.rows * (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_di_accepts,
    emits = hc_di_emits,
    emits_at = hc_di_emits_at,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, DOWN_INJ_SMEM, THREADS) },
    source = PORT.source(
        self.tune,
        if flag_bf16(self.flags, 0) {
            "cuda_hc_down_inject_bf16"
        } else {
            "cuda_hc_down_inject_f32"
        },
    ),
    launches = hc_di_launches,
    load = hc_di_load,
    load_key = load_key((self.rows, self.k, self.n_dn, self.n_inj, self.flags, self.tune)),
)]
struct HcDownInject {
    rows: usize,
    k: usize,
    n_dn: usize,
    n_inj: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    /// Bitmask: bit0=hn_bf16, bit1=inj_bf16, bit2=down_bf16.
    flags: u8,
    tune: base::Tune,
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    let name = form.name();
    if name == BF16_FORM.name() {
        Some(true)
    } else if name == F32_FORM.name() {
        Some(false)
    } else {
        None
    }
}

fn flag_bf16(flags: u8, bit: u8) -> bool {
    ((flags >> bit) & 1) != 0
}

fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    let elem_bytes = if flag_bf16(flags, bit) { 2 } else { 4 };
    (elem_bytes * elems) as f64
}

fn hc_di_accepts(k: &HcDownInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        1 | 2 => f.name() == BF16_FORM.name(),
        _ => false,
    }
}

fn hc_di_emits(k: &HcDownInject, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 1))
}

fn hc_di_emits_at(k: &HcDownInject, output: usize, f: &dyn Stored) -> bool {
    match output {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        1 => form_bf16(f) == Some(flag_bf16(k.flags, 2)),
        _ => false,
    }
}

fn hc_di_launches(k: &HcDownInject, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (k.n_dn + k.n_inj).div_ceil(128),
        down: k.rows.div_ceil(128),
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out_at(0),
        step.out_at(1),
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
        Arg::count(usize::from(k.flags)),
    ];
    vec![Launch { args, shape }]
}

fn hc_di_load(k: &HcDownInject, _: usize) -> Option<Load> {
    let n_tiles = (k.n_dn + k.n_inj).div_ceil(128);
    let groups = n_tiles * k.rows.div_ceil(128);
    let trips = k.k.div_ceil(32) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads: vec![
            flag_bytes(k.flags, 0, k.rows * k.k),
            (2 * k.n_dn * k.k) as f64,
            (2 * k.n_inj * k.k) as f64,
        ],
        written: flag_bytes(k.flags, 1, k.rows * k.n_inj) + flag_bytes(k.flags, 2, k.rows * k.n_dn),
        flight: 512.0,
        group_bytes: DOWN_INJ_SMEM as f64,
        trip: Ops {
            bf16_flops: (2 * 128 * 128 * 32 / THREADS) as f64,
            ..Ops::default()
        },
    })
}

fn match_scaled_mm(tree: &Tree, at: T) -> Option<(T, T, usize, usize, usize, f32)> {
    let sc = tree.node(at);
    let Term::Stage(Stage::Scale(scale)) = sc.term else {
        return None;
    };
    let mat_id = sc.args[0];
    if tree.root(mat_id) {
        return None;
    }
    let mat = tree.node(mat_id);
    if mat.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x_id, w_id) = (mat.args[0], mat.args[1]);
    if !tree.leaf(w_id) || tree.node(w_id).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x_id).form)?;
    if !x_bf16 && tree.compute_at(mat_id) != Compute::Bf16 {
        return None;
    }
    let [n, k] = tree.node(w_id).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || k > MAX_DIM || !k.is_multiple_of(32) {
        return None;
    }
    if tree.node(x_id).shape.last() != Some(&k) || tree.node(at).shape.last() != Some(&n) {
        return None;
    }
    let total_x = tree.elements(x_id);
    if total_x == 0 || !total_x.is_multiple_of(k) {
        return None;
    }
    let rows = total_x / k;
    if !(MIN_ROWS..=MAX_ROWS).contains(&rows) || tree.elements(at) != rows * n {
        return None;
    }
    Some((x_id, w_id, rows, n, k, scale))
}

fn check_hc_down_inject(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Stage(Stage::Scale(s2_inj)) = node.term else {
        return None;
    };
    let inj_bf16 = form_bf16(node.form)?;
    let sig_id = node.args[0];
    if tree.root(sig_id) {
        return None;
    }
    let sig = tree.node(sig_id);
    if sig.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let sc_inj_id = sig.args[0];
    if tree.root(sc_inj_id) {
        return None;
    }
    let (hn_id, w_inj_id, rows, n_inj, k, s1_inj) = match_scaled_mm(tree, sc_inj_id)?;
    if n_inj > 64 || tree.elements(at) != rows * n_inj {
        return None;
    }
    let hn_bf16 = form_bf16(tree.node(hn_id).form)?;

    for i in ((hn_id.0 + 1)..at.0).rev() {
        let down_id = T(i);
        let dnode = tree.node(down_id);
        if dnode.term != Term::Stage(Stage::Act(Act::Silu)) {
            continue;
        }
        let Some(dn_bf16) = form_bf16(dnode.form) else {
            continue;
        };
        let sc_dn_id = dnode.args[0];
        if tree.root(sc_dn_id) {
            continue;
        }
        let Some((dx, w_dn_id, drows, n_dn, dk, s1_dn)) = match_scaled_mm(tree, sc_dn_id) else {
            continue;
        };
        if dx != hn_id
            || drows != rows
            || dk != k
            || n_dn < 32
            || n_dn + n_inj > MAX_DOWN_INJ_COLS
            || tree.elements(down_id) != rows * n_dn
        {
            continue;
        }
        if tree.outputs.iter().any(|(o, _)| *o == down_id)
            || ((down_id.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&down_id))
        {
            continue;
        }
        let flags = u8::from(hn_bf16) | (u8::from(inj_bf16) << 1) | (u8::from(dn_bf16) << 2);
        let target = Target {
            rows: rows as u64,
            chip: &tree.chip,
        };
        let kernel = HcDownInject {
            rows,
            k,
            n_dn,
            n_inj,
            s1_dn,
            s1_inj,
            s2_inj,
            flags,
            tune: port.tune(&tree.knobs, &target),
        };
        let draft =
            Draft::new(kernel, [hn_id, w_dn_id, w_inj_id], rows * n_inj).also(down_id, rows * n_dn);
        return Some(Ok(vec![draft]));
    }
    None
}
