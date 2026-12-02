//! Shared helpers for CUDA QSA Tensor-Core tests.

#![allow(dead_code)]

use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::{
    DType, Dim,
    DimName::{self, Context, Rows, Seqs},
    EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::{
    Compute, Device, Limits, Pins, Settings,
    form::{BF16_FORM, F32_FORM, FP8_FORM},
    kept, lower,
};
use tessera_run::{open, overrides::entry};
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

pub const HEADS: DimName = DimName::named("IndexHeads");
pub const DIM: DimName = DimName::named("IndexDim");
pub const BDIM: DimName = DimName::named("IndexBlockDim");
pub const TC_ENTRY: &str = "tessera_qsa_batch_tc";
pub const FP8_ENTRY: &str = "tessera_qsa_batch_fp8";

pub struct Ctx<'a>(
    pub &'a Settings,
    pub fn(&Device) -> Device,
    pub &'static str,
);

pub fn sz(s: u64, c: u64, r: u64) -> [(DimName, u64); 3] {
    [(Seqs, s), (Context, c), (Rows, r)]
}

pub fn weights(g: &Graph, dims: &[(DimName, u64)], n: &mut Noise) -> Vec<Tensor> {
    g.weights
        .iter()
        .map(|w| fill(g, &w.ty, dims, n).unwrap())
        .collect()
}

pub fn chunk(g: &Graph, ps: &[(usize, usize)], n: &mut Noise) -> Vec<Tensor> {
    let len = ps.len();
    let r = [(Rows, len as u64)];
    let q = fill(g, &TensorType::new([Rows, HEADS, DIM], DType::F32), &r, n).unwrap();
    let k = fill(g, &TensorType::new([Rows, DIM], DType::F32), &r, n).unwrap();
    let sl = Tensor::u32(vec![len], ps.iter().map(|p| p.0 as u32).collect());
    let po = Tensor::u32(vec![len], ps.iter().map(|p| p.1 as u32).collect());
    vec![q, k, sl, po]
}

pub fn cuda_dev(arch: &str) -> Device {
    let limits = Limits {
        group_bytes: 48 << 10,
        dynamic_group_bytes: 99 << 10,
        ..Limits::assumed()
    };
    let plat = Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: format!("NVIDIA {arch}"),
        driver: String::new(),
        limits,
        units: 48,
        bandwidth: 273e9,
        integrated: arch == "sm_121",
        memory: 32 << 30,
    });
    Device::guess(&Settings::default()).on(plat)
}

pub fn tc_dev(d: &Device) -> Device {
    d.clone().with_compute(Compute::Bf16)
}

pub fn fp8_dev(d: &Device) -> Device {
    let mut out = d.clone().with_compute(Compute::Bf16);
    out.knobs.parse("fast_qsa:fp8_score=1").unwrap();
    out
}

pub fn cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        block_cache: None,
    }
}

pub fn build_qsa([s, c, r, h, d]: [u64; 5], q: Qsa, cached: bool, sq: bool) -> Graph {
    let mut dims = vec![
        Dim::fixed(HEADS, h),
        Dim::fixed(DIM, d),
        Dim::bounded(Seqs, s),
        Dim::bounded(Context, c),
        Dim::bounded(Rows, r),
    ];
    if cached {
        dims.push(Dim::fixed(BDIM, d / u64::from(q.compress)));
    }
    let m = Model::new(dims);
    let f32_1 = TensorType::new([DIM], DType::F32);
    let kn = m.weight(&[PathSeg::Field("k_norm".into())], f32_1);
    let pt = |role, ty| Port { role, ty };
    let u32_r = TensorType::new([Rows], DType::U32);
    let [qi, kr, sl, po] = m.entry(
        EntryKind::Step,
        [
            pt(
                Role::Tokens,
                TensorType::new([Rows, HEADS, DIM], DType::F32),
            ),
            pt(Role::Tokens, TensorType::new([Rows, DIM], DType::F32)),
            pt(Role::Slots, u32_r.clone()),
            pt(Role::Positions, u32_r),
        ],
    );
    let q_in = if sq { qi.scale(1.0) } else { qi };
    let by = [&sl, &po];
    let k_all = kr.append(
        &m.kept(TensorType::new([Seqs, Context, DIM], DType::F32)),
        by,
    );
    let out = if cached {
        let bk = m.kept(TensorType::new([Seqs, Context, BDIM], DType::F32));
        m.qsa_rows_cached(q, [&q_in, &k_all, &kn], by, &bk)
    } else {
        m.qsa_rows(q, [&q_in, &k_all, &kn], by)
    };
    m.finish([(Role::Keys, &out)])
}

pub fn entry_of(p: &tessera_lower::Plan) -> String {
    let s = p
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_batch")
        .unwrap();
    entry(&s.kernel.source()).to_string()
}

pub fn open_with(
    p: tessera_lower::Plan,
    s: &Settings,
    w: &[Tensor],
    pages: Option<&[u32]>,
    rev: bool,
) -> Box<dyn tessera_run::Run> {
    let tables = [p.table, p.index_table];
    let mut r = open(p, s).unwrap();
    for slot in tables.into_iter().flatten() {
        let raw = pages
            .map(|v| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
            .or_else(|| {
                rev.then(|| {
                    (0..slot.len as u32)
                        .rev()
                        .flat_map(u32::to_le_bytes)
                        .collect()
                })
            });
        if let Some(b) = raw {
            r.held_mut().upload(slot, &b).unwrap();
        }
    }
    for (i, t) in w.iter().enumerate() {
        r.load(i as u32, t.view()).unwrap();
    }
    r
}

pub fn check_layouts(arch: &str, alt: fn(&Device) -> Device, want: &str) {
    let d = sz(2, 64, 32);
    for c in [false, true] {
        let g = build_qsa([2, 64, 32, 4, 128], cfg(4, 16, 64), c, false);
        for kv in [F32_FORM, BF16_FORM, FP8_FORM] {
            for lay in [
                kept::DENSE,
                &kept::PAGED16 as &'static dyn kept::Layout,
                kept::RING,
            ] {
                let mut de = cuda_dev(arch).pinned(Pins::default().kept(kv));
                de.kept = lay;
                assert_eq!(
                    entry_of(&lower(&g, 0, &d, &de).unwrap()),
                    "tessera_qsa_batch_v2"
                );
                assert_eq!(entry_of(&lower(&g, 0, &d, &alt(&de)).unwrap()), want);
            }
        }
    }
    let ga = build_qsa([2, 64, 16, 4, 128], cfg(4, 64, 64), true, false);
    let dev = alt(&cuda_dev(arch).pinned(Pins::all(BF16_FORM).kept(FP8_FORM)));
    let p = lower(&ga, 0, &sz(2, 64, 16), &dev).unwrap();
    assert_eq!(entry_of(&p), "tessera_qsa_batch_v2");
    let st = p
        .steps
        .iter()
        .find(|s| s.kernel.name() == "fast_qsa_batch")
        .unwrap();
    assert_eq!(st.kernel.launches(st).len(), 1);
}

impl Ctx<'_> {
    pub fn pair(
        &self,
        g: &Graph,
        dims: &[(DimName, u64)],
        w: &[Tensor],
        f: &[Tensor],
        de: &Device,
    ) -> (Vec<usize>, Vec<usize>) {
        let pe = lower(g, 0, dims, de).unwrap();
        let pa = lower(g, 0, dims, &(self.1)(de)).unwrap();
        assert_eq!(entry_of(&pe), "tessera_qsa_batch_v2");
        assert_eq!(entry_of(&pa), self.2);
        let vs: Vec<_> = f.iter().map(Tensor::view).collect();
        let e = open_with(pe, self.0, w, None, false).run(&vs).unwrap()[0]
            .indices()
            .unwrap();
        let a = open_with(pa, self.0, w, None, false).run(&vs).unwrap()[0]
            .indices()
            .unwrap();
        (e, a)
    }

    pub fn shapes(
        &self,
        cases: &[(u64, u64, u64, u64, Qsa, bool)],
        seed: u64,
        mut ok: impl FnMut(&[usize], &[usize], Qsa, usize),
    ) {
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(BF16_FORM);
        let de = Device::guess(self.0).pinned(pins);
        for (ci, &(seqs, ctx, h, d, q, c)) in cases.iter().enumerate() {
            let dims = sz(seqs, ctx, seqs * ctx);
            let g = build_qsa([seqs, ctx, seqs * ctx, h, d], q, c, true);
            let mut n = Noise(seed + ci as u64 * 17);
            let w = weights(&g, &dims, &mut n);
            let ps: Vec<_> = (0..seqs as usize)
                .flat_map(|i| (0..ctx as usize).map(move |p| (i, p)))
                .collect();
            let f = chunk(&g, &ps, &mut n);
            let (e, a) = self.pair(&g, &dims, &w, &f, &de);
            ok(&a, &e, q, ci);
        }
    }

    pub fn ragged(
        &self,
        cs: &[bool],
        psets: &[Pins],
        mut ok: impl FnMut(&[usize], &[usize], bool, &Pins, &str),
    ) {
        let (q, dims) = (cfg(4, 12, 64), sz(2, 128, 36));
        let gc = build_qsa([2, 128, 36, 4, 128], q, true, true);
        let gu = build_qsa([2, 128, 36, 4, 128], q, false, true);
        let mut n = Noise(709);
        let w = weights(&gc, &dims, &mut n);
        let ps = [
            (0..18).flat_map(|p| [(0, p), (1, p)]).collect::<Vec<_>>(),
            (18..36).flat_map(|p| [(1, p), (0, p)]).collect(),
            (36..54).flat_map(|p| [(0, p), (1, p)]).collect(),
            (0..18)
                .flat_map(|i| [(0, if i < 10 { 54 + i } else { i - 10 }), (1, i % 8)])
                .collect(),
        ];
        let chunks: Vec<_> = ps.iter().map(|p| chunk(&gc, p, &mut n)).collect();
        for &c in cs {
            let g = if c { &gc } else { &gu };
            for lay in [
                kept::DENSE,
                &kept::PAGED16 as &'static dyn kept::Layout,
                kept::RING,
            ] {
                for pins in psets {
                    let mut de = Device::guess(self.0).pinned(pins.clone());
                    de.kept = lay;
                    let pe = lower(g, 0, &dims, &de).unwrap();
                    let pa = lower(g, 0, &dims, &(self.1)(&de)).unwrap();
                    assert_eq!(entry_of(&pa), self.2);
                    let rev = lay.page().is_some();
                    let mut re = open_with(pe, self.0, &w, None, rev);
                    let mut ra = open_with(pa, self.0, &w, None, rev);
                    for (ci, f) in chunks.iter().enumerate() {
                        let vs: Vec<_> = f.iter().map(Tensor::view).collect();
                        let e = re.run(&vs).unwrap()[0].indices().unwrap();
                        let a = ra.run(&vs).unwrap()[0].indices().unwrap();
                        ok(&a, &e, c, pins, &format!("c={c} {} ch={ci}", lay.name()));
                    }
                }
            }
        }
        for dr in [1usize, 8] {
            let d = sz(1, 128, dr as u64);
            let gd = build_qsa([1, 128, dr as u64, 4, 128], q, true, true);
            let mut de = Device::guess(self.0).pinned(psets[0].clone());
            de.kept = &kept::PAGED16;
            let mut re = open_with(lower(&gd, 0, &d, &de).unwrap(), self.0, &w, None, true);
            let mut ra = open_with(
                lower(&gd, 0, &d, &(self.1)(&de)).unwrap(),
                self.0,
                &w,
                None,
                true,
            );
            let (mut all_e, mut all_a) = (Vec::new(), Vec::new());
            for st in 0..(32 / dr).min(24) {
                let pairs: Vec<_> = (0..dr).map(|i| (0, st * dr + i)).collect();
                let f = chunk(&gc, &pairs, &mut n);
                let vs: Vec<_> = f.iter().map(Tensor::view).collect();
                all_e.extend(re.run(&vs).unwrap()[0].indices().unwrap());
                all_a.extend(ra.run(&vs).unwrap()[0].indices().unwrap());
            }
            ok(&all_a, &all_e, true, &psets[0], &format!("dec r={dr}"));
        }
    }
}

pub fn check_edge(extreme: bool, ctx: Option<&Ctx<'_>>) {
    let (n, h, d) = (32usize, 5usize, 32usize);
    let g = build_qsa(
        [1, n as u64, n as u64, h as u64, d as u64],
        cfg(4, 8, 0),
        false,
        false,
    );
    let norm = [Tensor::f32(vec![d], vec![0.0; d])];
    let (mut kr, mut qi) = (vec![0.0f32; n * d], vec![0.0f32; n * h * d]);
    for b in 0..8 {
        for o in 0..4 {
            kr[(b * 4 + o) * d + b] = 1.0;
        }
    }
    for r in 0..n {
        qi[(r * h) * d + 3] = 4.0;
        qi[(r * h) * d + 1] = 2.0;
        qi[(r * h + 4) * d + 2] = 1.0;
    }
    qi[(20 * h + 1) * d] = f32::NAN;
    qi[(20 * h + 2) * d] = f32::NEG_INFINITY;
    qi[21 * h * d..22 * h * d].fill(-1.0);
    // Row 22 (complete=5): +Inf on scored block 4 ranks first.
    qi[(22 * h + 1) * d + 4] = f32::INFINITY;
    if extreme {
        qi[23 * h * d..25 * h * d].fill(0.0);
        qi[(23 * h) * d + 4] = 1e18;
        qi[(23 * h) * d + 2] = 5e17;
        qi[(24 * h) * d + 4] = 4e-12;
        qi[(24 * h) * d + 5] = 2e-12;
    }
    let f = [
        Tensor::f32(vec![n, h, d], qi),
        Tensor::f32(vec![n, d], kr),
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (0..n as u32).collect()),
    ];
    let interp = run_kept(&g, &norm, &mut Store::default(), 0, &f).unwrap()[0]
        .indices()
        .unwrap();
    assert_eq!(
        &interp[22 * 11..22 * 11 + 8],
        &[16, 17, 18, 19, 12, 13, 14, 15]
    );
    if extreme {
        assert_eq!(
            &interp[23 * 11..23 * 11 + 8],
            &[16, 17, 18, 19, 8, 9, 10, 11]
        );
        assert_eq!(
            &interp[24 * 11..24 * 11 + 8],
            &[16, 17, 18, 19, 20, 21, 22, 23]
        );
    }
    if let Some(c) = ctx {
        let de = Device::guess(c.0).pinned(Pins::all(F32_FORM));
        let (ge, ga) = c.pair(&g, &sz(1, 32, 32), &norm, &f, &de);
        assert_eq!(ga, ge);
        assert_eq!(ga, interp);
    }
}
