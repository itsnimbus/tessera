//! Fused ROCm picked trellis gate+up+SwiGLU kernels and lowering.

use crate::rocm_moe::{
    MAX_GROUP_EXPERTS, ROCM_SMEM, RocmPickGroup, max_pick_subtiles, max_pick_tiles, meta_len,
    pick_ks,
};
use std::sync::OnceLock;
use tessera_device::{Backend, f32_only, flatten_for};
use tessera_device_linear::{BLOCK, THREADS, rocm_needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree};
use tessera_mem::trellis::{parse_form, parse_mix_form};

const ROCM_MOE_GLU: &str = include_str!("rocm_moe_glu.cu");
const GLU_PREP_SMEM: usize = 8 * 1024;

pub(crate) fn rocm_moe_glu_source() -> &'static str {
    static GLU: OnceLock<&'static str> = OnceLock::new();
    GLU.get_or_init(|| flatten_for(Backend::Rocm, "rocm_moe_glu.kernel", ROCM_MOE_GLU))
}

fn glu_name(bm: usize, ks: usize) -> &'static str {
    match (bm, ks > 1) {
        (0, false) => "rocm_picked_glu_t",
        (0, true) => "rocm_picked_glu_sk_t",
        (8, false) => "rocm_picked_glu_grp_t",
        (8, true) => "rocm_picked_glu_grp_sk_t",
        (_, _) => "rocm_picked_glu_pf_t",
    }
}

fn glu_entry(bm: usize) -> &'static str {
    match bm {
        0 => "rocm_pick_glu_pmcgx_t",
        8 => "rocm_pick_glu_grp_pmcgx_t",
        16 => "rocm_pick_glu_pf16_pmcgx",
        _ => "rocm_pick_glu_pf32_pmcgx",
    }
}

fn glu_smem(bm: usize) -> usize {
    if bm == 0 {
        ROCM_SMEM
    } else {
        20 * 1024 + 4 * bm + 128
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.gsite.form.suffixed(glu_name(self.bm, self.ks)),
    sizes = [self.gsite.rows, self.gsite.n, self.gsite.k],
    work = 2 * self.gsite.rows * self.gsite.n * self.gsite.k,
    accepts = glu_accepts,
    emits = self.gsite.emits(form),
    needs = rocm_needs(glu_smem(self.bm), THREADS, self.bm >= 16),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_glu_source(), glu_entry(self.bm)),
    launches = glu_launches,
    load = glu_load,
    load_key = tessera_lower::load_key((
        self.gsite.rows,
        self.gsite.n,
        self.gsite.k,
        self.gsite.repeat,
        self.gsite.post,
        self.usite.post,
        self.gsite.form.name(),
        self.usite.form.name(),
        self.bm,
        self.ks,
    )),
    unproven,
)]
struct RocmPickGlu {
    gsite: Coded,
    usite: Coded,
    gbits: u32,
    ubits: u32,
    bm: usize,
    ks: usize,
}

fn glu_accepts(k: &RocmPickGlu, input: usize, form: &dyn Stored) -> bool {
    if k.bm >= 16 {
        return match input {
            1 => form.name() == k.gsite.form.name(),
            2 => form.name() == k.usite.form.name(),
            _ => form.name() == "f32",
        };
    }
    match input {
        1 => form.name() == k.gsite.form.name(),
        2 => form.name() == k.usite.form.name(),
        3 => {
            if k.bm == 0 {
                form.name() == "u32"
            } else {
                form.name() == "f32"
            }
        }
        _ => form.name() == "f32",
    }
}

fn glu_load(k: &RocmPickGlu, _: usize) -> Option<Load> {
    let s = k.gsite;
    let out = s.rows * s.n;
    let (w_elems, x_bytes, meta_bytes) = if k.bm == 0 {
        (out * s.k, 4 * (s.rows / s.repeat) * s.k, 4 * s.rows)
    } else if k.bm == 8 {
        let active = (s.rows * s.count / (s.count + s.rows / 2).max(1)).max(s.rows.div_ceil(8));
        (
            active * s.n * s.k,
            4 * (s.rows / s.repeat) * s.k,
            4 * meta_len(s.rows, s.count, k.bm),
        )
    } else {
        let passes = s.rows.div_ceil(s.count.max(1)).div_ceil(k.bm);
        (
            s.count * passes * s.n * s.k,
            4 * s.rows * s.k,
            4 * meta_len(s.rows, s.count, k.bm),
        )
    };
    let w_bytes = (s.form.bytes(w_elems) + k.usite.form.bytes(w_elems)) as f64;
    let threads = if k.bm == 0 {
        out / BLOCK * k.ks * THREADS
    } else {
        max_pick_tiles(s.rows, s.count, k.bm) * (s.n / BLOCK) * k.ks * THREADS
    };
    let written = if k.ks > 1 {
        (8 * k.ks * out) as f64
    } else {
        (4 * out) as f64
    };
    let mut load = Load {
        threads,
        group: THREADS,
        trips: (2 * ((s.k / BLOCK) / k.ks).max(1)) as f64,
        reads: vec![w_bytes, x_bytes as f64, meta_bytes as f64],
        written,
        group_bytes: glu_smem(k.bm) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn glu_launches(k: &RocmPickGlu, step: &Step) -> Vec<Launch> {
    let s = k.gsite;
    let u = k.usite;
    if k.bm >= 16 {
        let tiles = max_pick_tiles(s.rows, s.count, k.bm);
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.out(),
            Arg::count(s.rows),
            Arg::count(s.n),
            Arg::count(s.k),
            Arg::count(s.count),
            Arg::value(&k.gbits),
            Arg::value(&k.ubits),
            Arg::value(&s.post),
            Arg::value(&s.cap),
            Arg::value(&u.post),
            Arg::value(&u.cap),
        ];
        return vec![Launch {
            args,
            shape: Shape::grid((s.n / BLOCK, tiles), THREADS),
        }];
    }
    let y = if k.bm == 0 {
        s.rows
    } else {
        max_pick_tiles(s.rows, s.count, k.bm)
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.k),
        Arg::count(s.count),
        Arg::count(s.repeat),
        Arg::count(s.first),
        Arg::value(&k.gbits),
        Arg::value(&k.ubits),
        Arg::value(&s.post),
        Arg::value(&s.cap),
        Arg::value(&u.post),
        Arg::value(&u.cap),
        Arg::count(k.ks),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(((s.n / BLOCK) * k.ks, y), THREADS),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_glu_reduce",
    sizes = [self.gsite.rows, self.gsite.n, self.ks],
    work = 2 * self.ks * self.gsite.rows * self.gsite.n,
    accepts = glu_red_accepts,
    emits = f32_only,
    needs = rocm_needs(0, 32, false),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_glu_source(), "rocm_pick_glu_reduce"),
    launches = glu_red_launches,
    load = glu_red_load,
    unproven,
)]
struct RocmPickGluReduce {
    gsite: Coded,
    usite: Coded,
    ks: usize,
}

fn glu_red_accepts(_: &RocmPickGluReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == "u32",
        _ => form.name() == "f32",
    }
}

fn glu_red_load(r: &RocmPickGluReduce, _: usize) -> Option<Load> {
    let s = r.gsite;
    let out = s.rows * s.n;
    Some(Load {
        threads: (s.n / BLOCK) * s.rows * 32,
        group: 32,
        trips: r.ks as f64,
        reads: vec![(8 * r.ks * out) as f64, (4 * s.rows) as f64],
        written: (4 * out) as f64,
        ..Load::default()
    })
}

fn glu_red_launches(r: &RocmPickGluReduce, step: &Step) -> Vec<Launch> {
    let s = r.gsite;
    let u = r.usite;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.count),
        Arg::count(s.first),
        Arg::count(r.ks),
        Arg::value(&s.post),
        Arg::value(&s.cap),
        Arg::value(&u.post),
        Arg::value(&u.cap),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((s.n / BLOCK, s.rows), 32),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_picked_glu_prep",
    sizes = [self.rows, self.k, self.count],
    work = 2 * self.rows * self.k,
    accepts = glu_prep_accepts,
    emits = f32_only,
    needs = rocm_needs(GLU_PREP_SMEM, THREADS, true),
    order = Order::PerConfig,
    source = Source::rocm(rocm_moe_glu_source(), "rocm_pick_glu_prep"),
    launches = glu_prep_launches,
    load = glu_prep_load,
    unproven,
)]
struct RocmPickGluPrep {
    rows: usize,
    k: usize,
    count: usize,
    repeat: usize,
    bm: usize,
}

fn glu_prep_accepts(_: &RocmPickGluPrep, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn glu_prep_load(p: &RocmPickGluPrep, _: usize) -> Option<Load> {
    let tiles = max_pick_tiles(p.rows, p.count, p.bm);
    Some(Load {
        threads: (p.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (p.bm / 16) as f64,
        reads: vec![(4 * (p.rows / p.repeat) * p.k) as f64],
        written: (4 * p.rows * p.k) as f64,
        group_bytes: GLU_PREP_SMEM as f64,
        ..Load::default()
    })
}

fn glu_prep_launches(p: &RocmPickGluPrep, step: &Step) -> Vec<Launch> {
    let tiles = max_pick_tiles(p.rows, p.count, p.bm);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
        Arg::count(p.rows),
        Arg::count(p.k),
        Arg::count(p.count),
        Arg::count(p.repeat),
        Arg::count(p.bm),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((p.k / BLOCK, tiles), THREADS),
    }]
}

/// Fuses paired rotated PMCGX gate and up with SwiGLU.
pub(crate) fn try_propose_glu(
    tree: &Tree,
    gsite: Coded,
    greads: &[T],
    gbits: u32,
    gbook: u32,
) -> Option<Vec<Draft>> {
    if !gsite.turned || gbook != 2 || !matches!(gsite.post, 2 | 4) {
        return None;
    }
    let other = *greads.get(5)?;
    if tree.root(other) {
        return None;
    }
    let (usite, ureads) = Coded::find_capped(tree, other, BLOCK)?;
    if !usite.turned || usite.any_bf16() || !matches!(usite.post, 0 | 3) {
        return None;
    }
    let (ubits, ubook) = parse_form(usite.form.name())
        .or_else(|| parse_mix_form(usite.form.name()).map(|b| (0, b)))?;
    let same = ubook == gbook
        && greads[0] == ureads[0]
        && greads[2] == ureads[2]
        && gsite.rows == usite.rows
        && gsite.n == usite.n
        && gsite.k == usite.k
        && gsite.count == usite.count
        && gsite.repeat == usite.repeat
        && gsite.first == usite.first;
    if !same {
        return None;
    }
    // Keep BM >= 64 on E4m3Cache-accelerated pf64/pf128.
    if gsite.count <= MAX_GROUP_EXPERTS && gsite.rows >= 64 && gsite.rows >= gsite.count * 6 {
        if gsite.rows > gsite.count * 24 {
            return None;
        }
        let bm = if gsite.rows > gsite.count * 10 {
            32
        } else {
            16
        };
        let mlen = meta_len(gsite.rows, gsite.count, bm);
        let pre_len = 2 * max_pick_subtiles(gsite.rows, gsite.count) * 8 * gsite.k;
        let group = RocmPickGroup {
            rows: gsite.rows,
            count: gsite.count,
            first: gsite.first,
            bm,
        };
        let prep = RocmPickGluPrep {
            rows: gsite.rows,
            k: gsite.k,
            count: gsite.count,
            repeat: gsite.repeat,
            bm,
        };
        let kernel = RocmPickGlu {
            gsite,
            usite,
            gbits,
            ubits,
            bm,
            ks: 1,
        };
        return Some(vec![
            Draft::new(group, [Read::Node(greads[2])], mlen),
            Draft::new(
                prep,
                [
                    Read::Node(greads[0]),
                    Read::Draft(0),
                    Read::Node(greads[3]),
                    Read::Node(ureads[3]),
                ],
                pre_len,
            ),
            Draft::new(
                kernel,
                [
                    Read::Draft(1),
                    Read::Node(greads[1]),
                    Read::Node(ureads[1]),
                    Read::Draft(0),
                    Read::Node(greads[4]),
                    Read::Node(ureads[4]),
                ],
                gsite.rows * gsite.n,
            ),
        ]);
    }
    let reduce_draft = |part: usize, ks: usize| {
        Draft::new(
            RocmPickGluReduce { gsite, usite, ks },
            [
                Read::Draft(part),
                Read::Node(greads[2]),
                Read::Node(greads[4]),
                Read::Node(ureads[4]),
            ],
            gsite.rows * gsite.n,
        )
    };
    let bm = if gsite.count <= MAX_GROUP_EXPERTS && gsite.rows >= 16 {
        8
    } else {
        0
    };
    let ks = pick_ks(gsite.rows, gsite.n, gsite.k, bm);
    let out_len = if ks > 1 { 2 * ks } else { 1 } * gsite.rows * gsite.n;
    let kernel = RocmPickGlu {
        gsite,
        usite,
        gbits,
        ubits,
        bm,
        ks,
    };
    if bm == 8 {
        let mlen = meta_len(gsite.rows, gsite.count, bm);
        let group = RocmPickGroup {
            rows: gsite.rows,
            count: gsite.count,
            first: gsite.first,
            bm,
        };
        let mut drafts = vec![
            Draft::new(group, [Read::Node(greads[2])], mlen),
            Draft::new(
                kernel,
                [
                    Read::Node(greads[0]),
                    Read::Node(greads[1]),
                    Read::Node(ureads[1]),
                    Read::Draft(0),
                    Read::Node(greads[3]),
                    Read::Node(greads[4]),
                    Read::Node(ureads[3]),
                    Read::Node(ureads[4]),
                ],
                out_len,
            ),
        ];
        if ks > 1 {
            drafts.push(reduce_draft(1, ks));
        }
        return Some(drafts);
    }
    let mut drafts = vec![Draft::new(
        kernel,
        [
            Read::Node(greads[0]),
            Read::Node(greads[1]),
            Read::Node(ureads[1]),
            Read::Node(greads[2]),
            Read::Node(greads[3]),
            Read::Node(greads[4]),
            Read::Node(ureads[3]),
            Read::Node(ureads[4]),
        ],
        out_len,
    )];
    if ks > 1 {
        drafts.push(reduce_draft(0, ks));
    }
    Some(drafts)
}
