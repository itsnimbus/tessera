//! Trellis MMA kernels: small-batch and prefill from pre-rotated blocks.

use super::{
    DTR_SMEM, dtr_needs, is_k2_form, prefill_dtr_defs, prefill_source_with, trellis_source_with,
};
use crate::io_defs;
use tessera_graph::Order;
use tessera_linear::io::{
    BLOCK, RocmSource, THREADS, epi_accepts, epi_args, push_epi_reads, rocm_needs,
    weight_x_accepts, x_accepts,
};
use tessera_linear::launch_args;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step};

const ROCM_SMEM_T1: usize = 24 * 1024;
const ROCM_SMEM_T2: usize = 32 * 1024;
const ROCM_SMEM_PRE: usize = 21_504;
/// x rows the ROCm `_v1`, `_v3`, `_n1`, `_n2` entries stage.
const ROCM_NARROW_ROWS: [usize; 4] = [1, 3, 4, 8];

fn dtr_entry(t: &TrellisMma) -> &'static str {
    if is_k2_form(t.bits, t.book) {
        return match t.tile {
            8 => "dtr_k2_gen1",
            16 => "dtr_k2_gen2",
            _ => "dtr_k2_gen4",
        };
    }
    match (t.tile, t.bits, t.book, t.turned, t.ks > 1) {
        (8, 8, 0, true, true) => "dtr_k4_t1s",
        (8, 8, 0, true, false) => "dtr_k4_t1",
        (8, 8, 0, false, true) => "dtr_k4_p1s",
        (8, 8, 0, false, false) => "dtr_k4_p1",
        (16, 8, 0, true, true) => "dtr_k4_t2s",
        (16, 8, 0, true, false) => "dtr_k4_t2",
        (32, 8, 0, true, true) => "dtr_k4_t4s",
        (32, 8, 0, true, false) => "dtr_k4_t4",
        (8, _, _, _, _) => "dtr_gen1",
        (16, _, _, _, _) => "dtr_gen2",
        (_, _, _, _, _) => "dtr_gen4",
    }
}

fn rocm_small_entry(t: &TrellisMma) -> &'static str {
    let generic = if t.tile == 16 {
        "rocm_dtr_gen1"
    } else {
        "rocm_dtr_gen2"
    };
    let set = match (t.bits, t.book, t.turned) {
        (4, 0, true) => [
            "rocm_dtr_k4_t1",
            "rocm_dtr_k4_t1s",
            "rocm_dtr_k4_v1",
            "rocm_dtr_k4_v1s",
            "rocm_dtr_k4_v3",
            "rocm_dtr_k4_v3s",
            "rocm_dtr_k4_n1",
            "rocm_dtr_k4_n1s",
            "rocm_dtr_k4_n2",
            "rocm_dtr_k4_n2s",
        ],
        (4, 0, false) => [
            "rocm_dtr_k4_p1",
            "rocm_dtr_k4_p1s",
            "rocm_dtr_k4_p1",
            "rocm_dtr_k4_p1s",
            "rocm_dtr_k4_p1",
            "rocm_dtr_k4_p1s",
            "rocm_dtr_k4_p1",
            "rocm_dtr_k4_p1s",
            "rocm_dtr_k4_p1",
            "rocm_dtr_k4_p1s",
        ],
        (3, 2, true) => [
            "rocm_dtr_k3_pmcgx_t1",
            "rocm_dtr_k3_pmcgx_t1s",
            "rocm_dtr_k3_pmcgx_v1",
            "rocm_dtr_k3_pmcgx_v1s",
            "rocm_dtr_k3_pmcgx_v3",
            "rocm_dtr_k3_pmcgx_v3s",
            "rocm_dtr_k3_pmcgx_n1",
            "rocm_dtr_k3_pmcgx_n1s",
            "rocm_dtr_k3_pmcgx_n2",
            "rocm_dtr_k3_pmcgx_n2s",
        ],
        (2, 2, true) => [
            "rocm_dtr_k2_pmcgx_t1",
            "rocm_dtr_k2_pmcgx_t1s",
            "rocm_dtr_k2_pmcgx_v1",
            "rocm_dtr_k2_pmcgx_v1s",
            "rocm_dtr_k2_pmcgx_v3",
            "rocm_dtr_k2_pmcgx_v3s",
            "rocm_dtr_k2_pmcgx_n1",
            "rocm_dtr_k2_pmcgx_n1s",
            "rocm_dtr_k2_pmcgx_n2",
            "rocm_dtr_k2_pmcgx_n2s",
        ],
        _ => return generic,
    };
    let mut rows = 0;
    for (at, &most) in ROCM_NARROW_ROWS.iter().enumerate().rev() {
        if t.m <= most {
            rows = 2 * (at + 1);
        }
    }
    match (t.tile, t.ks > 1, t.bits, t.turned) {
        (16, split, _, _) => set[usize::from(split) + rows],
        (32, false, 4, true) => "rocm_dtr_k4_t2",
        (32, true, 4, true) => "rocm_dtr_k4_t2s",
        _ => generic,
    }
}

fn rocm_small_needs(tile: usize) -> Needs {
    rocm_needs(
        if tile == 16 {
            ROCM_SMEM_T1
        } else {
            ROCM_SMEM_T2
        },
        THREADS,
        true,
    )
}

/// 32-bit registers in one SM, sm_50 through sm_12x.
const SM_REGISTERS: usize = 64 * 1024;

/// The fewest resident threads of any SM from sm_80 on.
const SM_THREADS: usize = 1536;

/// The fewest shared bytes of any SM from sm_80 on.
const SM_SHARED: usize = 100 * 1024;

/// Registers per thread `dtr_gen1` holds without spills.
const GEN1_REGISTERS: usize = 80;

/// Groups of `dtr_gen1` one SM keeps resident.
fn gen1_groups() -> usize {
    let by_registers = SM_REGISTERS / (THREADS * GEN1_REGISTERS);
    by_registers
        .min(SM_THREADS / THREADS)
        .min(SM_SHARED / DTR_SMEM)
}

fn dtr_source(t: &TrellisMma) -> Source {
    let entry = dtr_entry(t);
    let def = match entry {
        "dtr_k4_t1s" | "dtr_k4_t1" | "dtr_k4_p1s" | "dtr_k4_p1" => "DTR_T1_BLK",
        "dtr_k4_t2s" | "dtr_k4_t2" => "DTR_T2_BLK",
        "dtr_k4_t4s" | "dtr_k4_t4" => "DTR_T4_BLK",
        _ => "DTR_GEN_BLK",
    };
    let fit = (entry == "dtr_gen1").then(gen1_groups);
    let mut defs = Vec::new();
    if let Some(v) = t.min_blocks.map(|v| v as usize).or(fit) {
        defs.push((def, v));
    }
    defs.push(("MMA_ONLY_KIND", 1));
    if is_k2_form(t.bits, t.book) {
        defs.push(("MMA_ONLY_K2_GEN", 1));
    }
    trellis_source_with(entry, io_defs(defs, t.x_bf16, t.y_bf16, false))
}

fn trellis_name(form: &dyn Stored, rocm: bool, turned: bool, pre: Option<bool>) -> &'static str {
    let base = match (rocm, turned, pre) {
        (true, true, None) => "rocm_trellis_turned",
        (true, false, None) => "rocm_trellis_mma",
        (false, true, None) => "trellis_turned",
        (false, false, None) => "trellis_mma",
        (true, true, Some(_)) => "rocm_trellis_pf",
        (true, false, Some(_)) => "rocm_trellis_plain_pf",
        (false, true, Some(true)) => "trellis_turned_pf",
        (false, false, Some(true)) => "trellis_mma_pf",
        (false, true, Some(false)) => "trellis_turned_f16",
        (false, false, Some(false)) => "trellis_mma_f16",
    };
    form.suffixed(base)
}

macro_rules! dtr_mma_kernel {
    (
        $(#[$meta:meta])*
        struct $name:ident {
            name: $kname:expr,
            accepts: $accepts:ident,
            emits: $emits:ident,
            rocm_needs: $rneeds:expr,
            cuda_smem: $csmem:expr,
            rocm_entry: $rentry:path,
            cuda_source: $csource:ident,
            launches: $launches:ident,
            load: $load:ident,
            extra: { $($field:ident : $fty:ty,)* }
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, Kernel)]
        #[launch(
            name = ($kname)(self),
            sizes = [self.m, self.n, self.k],
            work = self.m * self.n * self.k,
            accepts = $accepts,
            emits = $emits,
            needs = if self.rocm.is_some() { ($rneeds)(self) } else { dtr_needs(($csmem)(self)) },
            order = Order::PerConfig,
            source = if let Some(src) = self.rocm.0 {
                tessera_lower::Source::rocm(src, $rentry(self))
            } else {
                $csource(self)
            },
            launches = $launches,
            load = $load,
            load_key = tessera_lower::load_key((
                (self.m, self.n, self.k, self.ks, self.tile, self.min_blocks),
                (self.bits, self.book, self.turned, self.y_bf16, self.rocm.is_some()),
                ($(self.$field,)*),
                self.form.name(),
            )),
            unproven,
        )]
        pub struct $name {
            pub m: usize,
            pub n: usize,
            pub k: usize,
            pub ks: usize,
            pub tile: usize,
            pub min_blocks: Option<u32>,
            pub bits: u32,
            pub book: u32,
            pub turned: bool,
            pub y_bf16: bool,
            pub rocm: RocmSource,
            $(pub $field: $fty,)*
            pub form: &'static dyn Stored,
        }

        fn $emits(k: &$name, form: &dyn Stored) -> bool {
            x_accepts(k.y_bf16, form)
        }
    };
}

dtr_mma_kernel! {
    /// Dense trellis matmul with warp-per-tile MMA and split-K.
    struct TrellisMma {
        name: |t: &TrellisMma| trellis_name(t.form, t.rocm.is_some(), t.turned, None),
        accepts: mma_accepts,
        emits: mma_emits,
        rocm_needs: |t: &TrellisMma| rocm_small_needs(t.tile),
        cuda_smem: |_: &TrellisMma| DTR_SMEM,
        rocm_entry: rocm_small_entry,
        cuda_source: dtr_source,
        launches: mma_launches,
        load: mma_load,
        extra: {
            x_bf16: bool,
        }
    }
}

fn mma_accepts(k: &TrellisMma, input: usize, form: &dyn Stored) -> bool {
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn trellis_mma_load(
    form: &dyn Stored,
    dims: [usize; 4],
    tile: usize,
    x_elem: usize,
    y_elem: usize,
    scales: &[usize],
) -> Option<Load> {
    let [m, n, k, ks] = dims;
    let groups = (n / BLOCK) * ks * m.div_ceil(tile);
    let mut reads = vec![form.bytes(n * k) as f64, (x_elem * m * k) as f64];
    reads.extend(scales.iter().map(|&len| (4 * len) as f64));
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k / BLOCK / ks) as f64,
        reads,
        written: (y_elem * ks * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn mma_load(t: &TrellisMma, _: usize) -> Option<Load> {
    let fused = !t.rocm.is_some() && t.ks > 1;
    let scales: &[usize] = match (t.turned, t.ks == 1 || fused) {
        (true, true) => &[t.k, t.n],
        (true, false) => &[t.k],
        (false, _) => &[],
    };
    let x_elem = if t.x_bf16 { 2 } else { 4 };
    let y_elem = if t.y_bf16 { 2 } else { 4 };
    trellis_mma_load(
        t.form,
        [t.m, t.n, t.k, t.ks],
        t.tile,
        x_elem,
        y_elem,
        scales,
    )
}

fn mma_launches(t: &TrellisMma, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (t.n / BLOCK) * t.ks,
        down: t.m.div_ceil(t.tile),
        threads: THREADS,
    };
    let sizes = [t.m, t.n, t.k, t.ks];
    let arg_bits = if t.rocm.is_some() || is_k2_form(t.bits, t.book) {
        t.bits
    } else {
        t.bits / 2
    };
    let mut args = launch_args(step, sizes, arg_bits, t.book, t.turned);
    if !t.rocm.is_some() {
        if t.turned && t.ks > 1 {
            args[3] = step.read(3);
        }
        let (part, cnt) = if t.ks > 1 {
            (step.out_at(1), step.out_at(2))
        } else {
            (step.out(), step.out())
        };
        args.push(part);
        args.push(cnt);
    }
    vec![Launch { args, shape }]
}

fn dtr_pre_entry(t: &TrellisPreMma) -> &'static str {
    if is_k2_form(t.bits, t.book) {
        return match (t.book, t.bits, t.tile) {
            (3, 3, 128) => "dtr_pre_pmul_k3_16",
            (3, 3, 64) => "dtr_pre_pmul_k3_8",
            (3, 3, _) => "dtr_pre_pmul_k3_4",
            (3, 4, 128) => "dtr_pre_pmul_k4_16",
            (3, 4, 64) => "dtr_pre_pmul_k4_8",
            (3, 4, _) => "dtr_pre_pmul_k4_4",
            (3, 5, 128) => "dtr_pre_pmul_k5_16",
            (3, 5, 64) => "dtr_pre_pmul_k5_8",
            (3, 5, _) => "dtr_pre_pmul_k5_4",
            (3, 6, 128) => "dtr_pre_pmul_k6_16",
            (3, 6, 64) => "dtr_pre_pmul_k6_8",
            (3, 6, _) => "dtr_pre_pmul_k6_4",
            (3, _, 128) => "dtr_pre_pmul_k8_16",
            (3, _, 64) => "dtr_pre_pmul_k8_8",
            (3, _, _) => "dtr_pre_pmul_k8_4",
            (_, 3, 128) => "dtr_pre_pmcgx_k3_16",
            (_, 3, 64) => "dtr_pre_pmcgx_k3_8",
            (_, 3, _) => "dtr_pre_pmcgx_k3_4",
            (_, _, 128) => "dtr_pre_pmcgx_k5_16",
            (_, _, 64) => "dtr_pre_pmcgx_k5_8",
            (_, _, _) => "dtr_pre_pmcgx_k5_4",
        };
    }
    match (t.tile, t.bits, t.book, t.turned, t.ks > 1, t.rot_out) {
        (128, 8, 0, true, false, true) => "dtr_pre_k4_t16r",
        (128, 8, 0, true, true, _) => "dtr_pre_k4_t16s",
        (128, 8, 0, true, false, false) => "dtr_pre_k4_t16",
        (64, 8, 0, true, false, true) => "dtr_pre_k4_t8r",
        (64, 8, 0, true, true, _) => "dtr_pre_k4_t8s",
        (64, 8, 0, true, false, false) => "dtr_pre_k4_t8",
        (32, 8, 0, true, false, true) => "dtr_pre_k4_t4r",
        (32, 8, 0, true, true, _) => "dtr_pre_k4_t4s",
        (32, 8, 0, true, false, false) => "dtr_pre_k4_t4",
        (tile, ..) => {
            let (k2, book) = pgen_branch(t);
            PGEN[pre_nt(tile).ilog2() as usize - 2][k2 as usize / 2 - 2][book as usize]
        }
    }
}

/// Rows of one prefill tile thread group.
fn pre_nt(tile: usize) -> usize {
    match tile {
        128 => 16,
        64 => 8,
        _ => 4,
    }
}

/// The `k2` and `book` gen branch for `t`.
fn pgen_branch(t: &TrellisPreMma) -> (u32, u32) {
    let k2 = if matches!(t.bits, 4 | 6) { t.bits } else { 8 };
    let book = if matches!(t.book, 1 | 2) { t.book } else { 0 };
    (k2, book)
}

/// Gen entry names in `prefill.cu`, by `nt`, `k2` and `book`.
macro_rules! pgen_names {
    ($($nt:literal),*) => { [$(pgen_names!(@k2 $nt, 4, 6, 8)),*] };
    (@k2 $nt:literal, $($k:literal),*) => { [$(pgen_names!(@book $nt, $k, 0, 1, 2)),*] };
    (@book $nt:literal, $k:literal, $($b:literal),*) => {
        [$(concat!("dtr_pre_gen", $nt, "_k", $k, "_b", $b)),*]
    };
}

const PGEN: [[[&str; 3]; 3]; 3] = pgen_names!(4, 8, 16);

fn rocm_pre_entry(t: &TrellisPreMma) -> &'static str {
    match (t.tile, t.bits, t.book, t.turned, t.ks > 1, t.rot_out) {
        (256, 4, 0, true, false, true) => "rocm_dtr_pre_k4_t16r",
        (256, 4, 0, true, false, false) => "rocm_dtr_pre_k4_t16",
        (128, 4, 0, true, false, true) => "rocm_dtr_pre_k4_t8r",
        (128, 4, 0, true, true, _) => "rocm_dtr_pre_k4_t8s",
        (128, 4, 0, true, false, false) => "rocm_dtr_pre_k4_t8",
        (64, 4, 0, true, false, true) => "rocm_dtr_pre_k4_t4r",
        (64, 4, 0, true, true, _) => "rocm_dtr_pre_k4_t4s",
        (64, 4, 0, true, false, false) => "rocm_dtr_pre_k4_t4",
        (256, _, _, _, _, _) => "rocm_dtr_pre_gen16",
        (128, _, _, _, _, _) => "rocm_dtr_pre_gen8",
        (_, _, _, _, _, _) => "rocm_dtr_pre_gen4",
    }
}

fn dtr_pre_source(t: &TrellisPreMma) -> Source {
    let entry = dtr_pre_entry(t);
    let k2 = is_k2_form(t.bits, t.book);
    let def = match entry {
        "dtr_pre_k4_t16" | "dtr_pre_k4_t16s" | "dtr_pre_k4_t16r" => "DTR_T16_BLK",
        "dtr_pre_k4_t8" | "dtr_pre_k4_t8s" | "dtr_pre_k4_t8r" => "DTR_T8_BLK",
        "dtr_pre_k4_t4" | "dtr_pre_k4_t4s" | "dtr_pre_k4_t4r" => "DTR_T4_BLK",
        _ => match t.tile {
            128 => "PTR_GEN16_BLK",
            64 => "DTR_GEN8_BLK",
            _ => "DTR_GEN4_BLK",
        },
    };
    let only_k4 = !k2 && !entry.contains("_gen");
    let mut defs = prefill_dtr_defs(
        t.mx8,
        only_k4,
        t.min_blocks.map(|v| (def, v)),
        false,
        t.y_bf16,
        t.o_bf16,
    );
    if !only_k4 {
        defs.push(("PRE_ONLY_DTR_GEN", 1));
        defs.push(("PRE_ONLY_NT", pre_nt(t.tile)));
        if k2 {
            defs.push(("PRE_ONLY_K2_GEN", 1));
        }
        // One branch: the K2 form's own, else the gen dispatch's.
        let (bits, book) = if k2 { (t.bits, t.book) } else { pgen_branch(t) };
        defs.push(("PRE_ONLY_BOOK", book as usize));
        defs.push(("PRE_ONLY_K2", bits as usize));
    }
    prefill_source_with(entry, defs)
}

dtr_mma_kernel! {
    /// Prefill dense trellis matmul from pre-rotated input blocks.
    struct TrellisPreMma {
        name: |t: &TrellisPreMma| trellis_name(t.form, t.rocm.is_some(), t.turned, Some(t.mx8)),
        accepts: pre_mma_accepts,
        emits: pre_mma_emits,
        rocm_needs: |_: &TrellisPreMma| rocm_needs(ROCM_SMEM_PRE, THREADS, true),
        cuda_smem: |t: &TrellisPreMma| match (t.tile, t.mx8) {
            (32, true) => 25_088,
            (32, false) => 32_768,
            (_, true) => 33_792,
            (_, false) => 49_152,
        },
        rocm_entry: rocm_pre_entry,
        cuda_source: dtr_pre_source,
        launches: pre_mma_launches,
        load: pre_mma_load,
        extra: {
            mx8: bool,
            mode: u32,
            o_bf16: bool,
            rot_out: bool,
        }
    }
}

fn pre_mma_accepts(k: &TrellisPreMma, input: usize, form: &dyn Stored) -> bool {
    let other_at = 2 + usize::from(k.turned && k.ks == 1);
    if k.ks == 1 && input >= other_at {
        return epi_accepts(k.mode, input, other_at, k.o_bf16, form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn pre_mma_load(t: &TrellisPreMma, _: usize) -> Option<Load> {
    let scales: &[usize] = match (t.turned, t.ks) {
        (true, 1) => &[t.n],
        _ => &[],
    };
    let x_elem = if t.mx8 { 1 } else { 2 };
    let y_elem = if t.rot_out {
        x_elem
    } else if t.y_bf16 {
        2
    } else {
        4
    };
    let mut load = trellis_mma_load(
        t.form,
        [t.m, t.n, t.k, t.ks],
        t.tile,
        x_elem,
        y_elem,
        scales,
    )?;
    if t.ks == 1 {
        push_epi_reads(&mut load.reads, t.mode, t.o_bf16, t.m, t.n);
        if t.rot_out {
            load.reads.push((4 * t.n) as f64);
        }
    }
    Some(load)
}

fn pre_mma_launches(t: &TrellisPreMma, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: (t.n / BLOCK) * t.ks,
        down: t.m.div_ceil(t.tile),
        threads: THREADS,
    };
    let has_svh = t.turned && t.ks == 1;
    let svh = if has_svh { step.read(2) } else { step.read(0) };
    let (other, bias) = epi_args(step, 2 + usize::from(has_svh), t.mode, t.ks == 1, t.rot_out);
    let arg_bits = if t.rocm.is_some() || is_k2_form(t.bits, t.book) {
        t.bits
    } else {
        t.bits / 2
    };
    let args = vec![
        step.read(0),
        step.read(1),
        svh,
        other,
        bias,
        step.out(),
        Arg::count(t.m),
        Arg::count(t.n),
        Arg::count(t.k),
        Arg::value(&arg_bits),
        Arg::value(&t.book),
        Arg::count(usize::from(t.turned)),
        Arg::value(&t.mode),
        Arg::count(t.ks),
    ];
    vec![Launch { args, shape }]
}
