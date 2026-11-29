//! Native ROCm WMMA ragged prefill attention with sinks and bias.

use crate::rocm_decode::{RaggedMeta, parse_ragged, sunk_args};
use tessera_device::{ROCM_LACKS, f32_only, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

const KERNEL: &str = include_str!("rocm_sunk.cu");
const WARPS: usize = 4;
const BQ: usize = WARPS * 16;
const BK: usize = 32;
const THREADS: usize = WARPS * 32;
const MIN_ROWS: usize = 16;

tessera_device::device_module!(pub rocm_sunk_source = Rocm("rocm_sunk.kernel", KERNEL, crate::LOCAL));

fn sunk_entry(width: usize, kv_form: &str) -> Option<&'static str> {
    match (width, kv_form) {
        (64, "f32") => Some("rocm_flash_sunk_64_f32"),
        (64, "bf16") => Some("rocm_flash_sunk_64_bf16"),
        (128, "f32") => Some("rocm_flash_sunk_128_f32"),
        (128, "bf16") => Some("rocm_flash_sunk_128_bf16"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct SunkSpec {
    m: RaggedMeta,
    entry: &'static str,
}

impl SunkSpec {
    fn smem(&self) -> usize {
        let q = BQ * (self.m.width + 8) * 2;
        let k_stage = (BK * (self.m.width + 8) + (BQ + BK) * 16) * 2;
        let rb_stage = (WARPS * 16 * 48) * 4;
        let v_stage = self.m.width * BK * 2;
        let stage = k_stage.max(rb_stage).max(v_stage);
        let meta = (BQ * 4) * 4;
        q + stage + meta
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_sunk_rocm",
    sizes = [self.0.m.rows.most(), self.0.m.keys.most(), self.0.m.heads, self.0.m.width],
    work = self.0.m.rows.most() * self.0.m.heads * self.0.m.seen() * self.0.m.width,
    guess = GUESS * 0.25,
    accepts = self.0.m.accepts(input, form),
    emits = f32_only,
    needs = pf_needs(&self.0),
    order = Order::PerConfig,
    source = Source::rocm(rocm_sunk_source(), self.0.entry),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key((
        self.0.m.rows,
        self.0.m.keys,
        self.0.m.heads,
        self.0.m.kv_heads,
        self.0.m.width,
        self.0.m.window,
        self.0.m.kv_form.name(),
    )),
)]
struct RocmFlashSunk(SunkSpec);

fn pf_needs(s: &SunkSpec) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: s.smem(),
        group_threads: THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn pf_load(k: &RocmFlashSunk, len: usize) -> Option<Load> {
    let m = &k.0.m;
    let rows = m.rows.most().max(1);
    let blocks = rows.div_ceil(BQ);
    let groups = blocks * m.heads;
    let seen = m.seen();
    let q_bytes = (4 * len) as f64;
    let kv_bytes = (m.kv_form.bytes(seen * m.kv_heads * m.width) * blocks) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(BK) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: (4 * len) as f64,
        flight: 1024.0,
        group_bytes: k.0.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn pf_launches(k: &RocmFlashSunk, step: &Step) -> Vec<Launch> {
    let m = &k.0.m;
    let args = sunk_args(m, step, None, m.sink_mode);
    let shape = Shape::Grid {
        across: m.rows.most().div_ceil(BQ) * m.heads,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_sunk(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged(tree, at)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    let rows_n = m.rows.most();
    if rows_n < MIN_ROWS {
        return Some(Err(format!("rows {rows_n} below {MIN_ROWS}")));
    }
    let Some(entry) = sunk_entry(m.width, m.kv_form.name()) else {
        return Some(Err(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        )));
    };
    let spec = SunkSpec { m, entry };
    Some(Ok(vec![Draft::new(
        RocmFlashSunk(spec),
        reads,
        rows_n * m.heads * m.width,
    )]))
}

rocm_rule!("flash_sunk_rocm", check = check_sunk);
