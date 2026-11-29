//! Native ROCm WMMA ragged prefill attention with sinks and bias.

use crate::rocm_decode::{RaggedMeta, kept_mode, parse_ragged};
use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

const KERNEL: &str = include_str!("rocm_sunk.cu");
const WARPS: usize = 4;
const BQ: usize = WARPS * 16;
const BK: usize = 32;
const THREADS: usize = WARPS * 32;
const MIN_ROWS: usize = 16;
const VERIFY_MAX_ROWS: usize = 32;
const LONG_VERIFY_SEEN: usize = 512;

pub fn rocm_sunk_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_sunk.kernel", KERNEL))
}

fn sunk_entry(width: usize, kv_form: &str, has_rel: bool) -> Option<&'static str> {
    match (width, kv_form, has_rel) {
        (64, "f32", false) => Some("rocm_flash_sunk_64_f32"),
        (64, "bf16", false) => Some("rocm_flash_sunk_64_bf16"),
        (64, "fp8", false) => Some("rocm_flash_sunk_64_fp8"),
        (128, "f32", false) => Some("rocm_flash_sunk_128_f32"),
        (128, "bf16", false) => Some("rocm_flash_sunk_128_bf16"),
        (128, "fp8", false) => Some("rocm_flash_sunk_128_fp8"),
        (256, "f32", false) => Some("rocm_flash_sunk_256_f32"),
        (256, "bf16", false) => Some("rocm_flash_sunk_256_bf16"),
        (256, "fp8", false) => Some("rocm_flash_sunk_256_fp8"),
        (64, "f32", true) => Some("rocm_flash_sunk_64_f32_rel"),
        (64, "bf16", true) => Some("rocm_flash_sunk_64_bf16_rel"),
        (64, "fp8", true) => Some("rocm_flash_sunk_64_fp8_rel"),
        (128, "f32", true) => Some("rocm_flash_sunk_128_f32_rel"),
        (128, "bf16", true) => Some("rocm_flash_sunk_128_bf16_rel"),
        (128, "fp8", true) => Some("rocm_flash_sunk_128_fp8_rel"),
        (256, "f32", true) => Some("rocm_flash_sunk_256_f32_rel"),
        (256, "bf16", true) => Some("rocm_flash_sunk_256_bf16_rel"),
        (256, "fp8", true) => Some("rocm_flash_sunk_256_fp8_rel"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct SunkSpec {
    m: RaggedMeta,
    entry: &'static str,
}

impl SunkSpec {
    fn bk(&self) -> usize {
        if self.m.width >= 256 { 16 } else { BK }
    }

    fn smem(&self) -> usize {
        let bk = self.bk();
        let q = BQ * self.m.width * 2;
        let kv_stage = (bk * self.m.width + self.m.width * bk) * 2;
        let rel_lo = (bk * self.m.width * 2).max((WARPS * 16 * (16 + bk)) * 4);
        let rel_stage = rel_lo + (BQ + bk) * 16 * 2;
        let meta = (BQ * 4) * 4;
        q + kv_stage.max(rel_stage).max(meta)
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
        trips: seen.div_ceil(k.0.bk()) as f64,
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
    let (kmode, kparam, pshift, pmask) = kept_mode(m.kept, m.context).expect("checked kept");
    let mut args = m.buffer_args(step);
    args.extend([
        Arg::value(&m.scale),
        Arg::size(m.rows),
        Arg::size(m.keys),
        Arg::count(m.heads),
        Arg::count(m.kv_heads),
        Arg::count(m.window.0.min(u32::MAX as usize)),
        Arg::count(m.window.1.min(u32::MAX as usize)),
        Arg::count(m.sink_mode),
        Arg::count(m.rel_win),
        Arg::count(m.rel_mode as usize),
        Arg::count(kmode),
        Arg::count(kparam),
        Arg::count(pshift),
        Arg::count(pmask),
    ]);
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
    if rows_n < MIN_ROWS || (rows_n <= VERIFY_MAX_ROWS && m.seen() > LONG_VERIFY_SEEN) {
        return Some(Err(format!("rows {rows_n} outside prefill range")));
    }
    let Some(entry) = sunk_entry(m.width, m.kv_form.name(), m.rel_win > 0) else {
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
