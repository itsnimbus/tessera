//! Fused CUDA HyperConn up-mix projection kernel rule.

use super::{
    HC_STREAMS, MAX_DIM, MAX_ROWS, MIN_ROWS, PORT, THREADS, UP_MIX_SMEM, base, flag_bf16,
    flag_bytes, form_bf16,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree,
    load_key,
};

/// Fused CUDA `mean_hc(hn * sigmoid(down @ w_up))` for 4-stream HyperConn.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_up_mix",
    sizes = [self.rows, self.hidden, self.k],
    work = self.rows * HC_STREAMS * self.hidden * self.k,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_up_mix_accepts,
    emits = hc_up_mix_emits,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, UP_MIX_SMEM, THREADS) },
    source = PORT.source(
        self.tune,
        if flag_bf16(self.flags, 0) {
            "cuda_hc_up_mix_bf16"
        } else {
            "cuda_hc_up_mix_f32"
        },
    ),
    launches = hc_up_mix_launches,
    load = hc_up_mix_load,
    load_key = load_key((self.rows, self.hidden, self.k, self.flags, self.tune)),
)]
struct HcUpMix {
    rows: usize,
    hidden: usize,
    k: usize,
    /// Bitmask: bit0=down_bf16, bit1=hn_bf16, bit2=out_bf16.
    flags: u8,
    tune: base::Tune,
}

fn hc_up_mix_accepts(k: &HcUpMix, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        1 => f.name() == BF16_FORM.name(),
        2 => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        _ => false,
    }
}

fn hc_up_mix_emits(k: &HcUpMix, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 2))
}

fn hc_up_mix_launches(k: &HcUpMix, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.hidden / 32,
        down: k.rows.div_ceil(64),
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hidden),
        Arg::count(k.k),
        Arg::count(usize::from(k.flags)),
    ];
    vec![Launch { args, shape }]
}

fn hc_up_mix_load(k: &HcUpMix, _: usize) -> Option<Load> {
    let groups = (k.hidden / 32) * k.rows.div_ceil(64);
    let trips = k.k.div_ceil(64) as f64;
    let w_elems = HC_STREAMS * k.hidden * k.k;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads: vec![
            flag_bytes(k.flags, 0, k.rows * k.k),
            (2 * w_elems) as f64,
            flag_bytes(k.flags, 1, k.rows * HC_STREAMS * k.hidden),
        ],
        written: flag_bytes(k.flags, 2, k.rows * k.hidden),
        flight: 512.0,
        group_bytes: UP_MIX_SMEM as f64,
        trip: Ops {
            bf16_flops: (2 * 64 * 128 * 64 / THREADS) as f64,
            ..Ops::default()
        },
    })
}

fn check_hc_up_mix(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let Term::Op(Op::Mean(axis)) = node.term else {
        return None;
    };
    let o_bf16 = form_bf16(node.form)?;
    let res_id = node.args[0];
    if tree.root(res_id) {
        return None;
    }
    let res = tree.node(res_id);
    let Term::Op(Op::View(View::Reshape(_))) = res.term else {
        return None;
    };
    let rrank = res.shape.len();
    if rrank < 2 || axis as usize != rrank - 2 {
        return None;
    }
    let (hc, hidden) = (res.shape[rrank - 2], res.shape[rrank - 1]);
    if hc != HC_STREAMS || hidden == 0 || hidden > MAX_DIM || !hidden.is_multiple_of(32) {
        return None;
    }
    let mul_id = res.args[0];
    if tree.root(mul_id) {
        return None;
    }
    let mul = tree.node(mul_id);
    if mul.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let total_hc = tree.elements(mul_id);
    if total_hc == 0 || !total_hc.is_multiple_of(hc * hidden) {
        return None;
    }
    let rows = total_hc / (hc * hidden);
    if !(MIN_ROWS..=MAX_ROWS).contains(&rows) || tree.elements(at) != rows * hidden {
        return None;
    }

    let (a, b) = (mul.args[0], *mul.args.get(1)?);
    for (sig_id, hn_id) in [(a, b), (b, a)] {
        if tree.root(sig_id) {
            continue;
        }
        let sig = tree.node(sig_id);
        if sig.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
            continue;
        }
        if tree.node(hn_id).shape != sig.shape {
            continue;
        }
        let mat_id = sig.args[0];
        if tree.root(mat_id) {
            continue;
        }
        let mat = tree.node(mat_id);
        if mat.term != Term::Op(Op::Matmul) {
            continue;
        }
        let (down_id, w_id) = (mat.args[0], mat.args[1]);
        if !tree.leaf(w_id) || tree.node(w_id).form.name() != BF16_FORM.name() {
            continue;
        }
        let [n, k] = tree.node(w_id).shape[..] else {
            continue;
        };
        if n != hc * hidden || k == 0 || k > MAX_DIM || !k.is_multiple_of(16) {
            continue;
        }
        if tree.node(down_id).shape.last() != Some(&k)
            || tree.elements(down_id) != rows * k
            || tree.elements(mat_id) != total_hc
            || tree.elements(hn_id) != total_hc
        {
            continue;
        }
        let (Some(d_bf16), Some(h_bf16)) = (
            form_bf16(tree.node(down_id).form),
            form_bf16(tree.node(hn_id).form),
        ) else {
            continue;
        };
        if !d_bf16 && tree.compute_at(mat_id) != Compute::Bf16 {
            continue;
        }
        let flags = u8::from(d_bf16) | (u8::from(h_bf16) << 1) | (u8::from(o_bf16) << 2);
        let target = Target {
            rows: rows as u64,
            chip: &tree.chip,
        };
        let kernel = HcUpMix {
            rows,
            hidden,
            k,
            flags,
            tune: PORT.tune(&tree.knobs, &target),
        };
        return Some(Ok(vec![Draft::new(
            kernel,
            [down_id, w_id, hn_id],
            rows * hidden,
        )]));
    }
    None
}

cuda_rule!("cuda_hc_up_mix", check = check_hc_up_mix);
