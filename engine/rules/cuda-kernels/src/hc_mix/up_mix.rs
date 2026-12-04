//! Fused CUDA HyperConn up-mix projection kernel rule.

use super::{
    HC_STREAMS, MAX_DIM, MAX_ROWS, PORT, THREADS, UP_MIX_SMEM, base, flag_bf16, flag_bytes,
    form_bf16,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const DEC_M1_COL_TILE: usize = 2;
const DEC_COL_TILE: usize = 8;

fn dec_col_tile(mr: usize) -> usize {
    if mr == 1 {
        DEC_M1_COL_TILE
    } else {
        DEC_COL_TILE
    }
}

fn dec_mr(rows: usize, down_bf16: bool) -> Option<usize> {
    match rows {
        1 => Some(1),
        2..=8 => Some(8),
        9..=16 if down_bf16 => Some(16),
        _ => None,
    }
}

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
    needs = hc_up_mix_needs(self),
    source = hc_up_mix_source(self),
    launches = hc_up_mix_launches,
    load = hc_up_mix_load,
    load_key = load_key((self.rows, self.hidden, self.k, self.flags, self.w_mxfp8, self.tune)),
)]
struct HcUpMix {
    rows: usize,
    hidden: usize,
    k: usize,
    /// Bitmask: bit0=down_bf16, bit1=hn_bf16, bit2=out_bf16.
    flags: u8,
    w_mxfp8: bool,
    tune: base::Tune,
}

fn hc_up_mix_needs(k: &HcUpMix) -> Needs {
    let smem = dec_mr(k.rows, flag_bf16(k.flags, 0))
        .map_or(UP_MIX_SMEM, |mr| mr * HC_STREAMS * dec_col_tile(mr) * 4);
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, smem, THREADS)
    }
}

fn hc_up_mix_source(k: &HcUpMix) -> Source {
    let down_bf16 = flag_bf16(k.flags, 0);
    let sym = match (k.w_mxfp8, dec_mr(k.rows, down_bf16), down_bf16) {
        (false, Some(1), true) => "cuda_hc_up_mix_dec_bf16_m1",
        (false, Some(8), true) => "cuda_hc_up_mix_dec_bf16_m8",
        (false, Some(_), true) => "cuda_hc_up_mix_dec_bf16_m16",
        (false, Some(1), false) => "cuda_hc_up_mix_dec_f32_m1",
        (false, Some(_), false) => "cuda_hc_up_mix_dec_f32_m8",
        (false, None, true) => "cuda_hc_up_mix_bf16",
        (false, None, false) => "cuda_hc_up_mix_f32",
        (true, Some(1), true) => "cuda_hc_up_mix_mx8_dec_bf16_m1",
        (true, Some(8), true) => "cuda_hc_up_mix_mx8_dec_bf16_m8",
        (true, Some(_), true) => "cuda_hc_up_mix_mx8_dec_bf16_m16",
        (true, Some(1), false) => "cuda_hc_up_mix_mx8_dec_f32_m1",
        (true, Some(_), false) => "cuda_hc_up_mix_mx8_dec_f32_m8",
        (true, None, true) => "cuda_hc_up_mix_mx8_bf16",
        (true, None, false) => "cuda_hc_up_mix_mx8_f32",
    };
    PORT.source(k.tune, sym)
}

fn hc_up_mix_accepts(k: &HcUpMix, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
        1 => f.name() == if k.w_mxfp8 { "mxfp8" } else { BF16_FORM.name() },
        2 => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        _ => false,
    }
}

fn hc_up_mix_emits(k: &HcUpMix, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 2))
}

fn hc_up_mix_launches(k: &HcUpMix, step: &Step) -> Vec<Launch> {
    let (across, down) = if let Some(mr) = dec_mr(k.rows, flag_bf16(k.flags, 0)) {
        (k.hidden / dec_col_tile(mr), 1)
    } else {
        (k.hidden / 32, k.rows.div_ceil(64))
    };
    let shape = Shape::Grid {
        across,
        down,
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
    let w_bytes = if k.w_mxfp8 {
        (HC_STREAMS * k.hidden * (k.k / 32) * 33) as f64
    } else {
        (2 * HC_STREAMS * k.hidden * k.k) as f64
    };
    let reads = vec![
        flag_bytes(k.flags, 0, k.rows * k.k),
        w_bytes,
        flag_bytes(k.flags, 1, k.rows * HC_STREAMS * k.hidden),
    ];
    let written = flag_bytes(k.flags, 2, k.rows * k.hidden);
    let trips = k.k.div_ceil(64) as f64;
    if let Some(mr) = dec_mr(k.rows, flag_bf16(k.flags, 0)) {
        let tile = dec_col_tile(mr);
        let groups = k.hidden / tile;
        let dec_trips = if mr == 1 {
            k.k.div_ceil(256) as f64
        } else {
            trips
        };
        return Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: dec_trips,
            reads,
            written,
            flight: 512.0,
            group_bytes: (mr * HC_STREAMS * tile * 4) as f64,
            trip: Ops {
                float: (8 * k.rows) as f64,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        });
    }
    let groups = (k.hidden / 32) * k.rows.div_ceil(64);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads,
        written,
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
    if rows == 0 || rows > MAX_ROWS || tree.elements(at) != rows * hidden {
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
        if !tree.leaf(w_id) {
            continue;
        }
        let w_mxfp8 = match tree.node(w_id).form.name() {
            "mxfp8" => true,
            n if n == BF16_FORM.name() => false,
            _ => continue,
        };
        let [n, k] = tree.node(w_id).shape[..] else {
            continue;
        };
        let k_align = if w_mxfp8 { 32 } else { 16 };
        if n != hc * hidden || k == 0 || k > MAX_DIM || !k.is_multiple_of(k_align) {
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
        if dec_mr(rows, d_bf16).is_none()
            && !d_bf16
            && !w_mxfp8
            && tree.compute_at(mat_id) != Compute::Bf16
        {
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
            w_mxfp8,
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
