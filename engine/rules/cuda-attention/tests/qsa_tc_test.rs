//! CUDA BF16 Tensor-Core QSA (`tessera_qsa_batch_tc`) selection and parity tests.

mod common;

use common::{cuda_dev, upload_reversed_tables};
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_device::Backend;
use tessera_graph::{DType::*, DimName::*, TensorType as Ty, *};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::{
    Compute, Device, Pins, Plan, Settings, Step,
    form::{BF16_FORM, F32_FORM, FP8_FORM, Load},
    kept, lower,
};
use tessera_run::{Run, open, overrides::entry};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

type Dn = (DimName, u64);
const H: DimName = DimName::named("IndexHeads");
const D: DimName = DimName::named("IndexDim");
const BD: DimName = DimName::named("IndexBlockDim");
const V2: &str = "tessera_qsa_batch_v2";
const TC: &str = "tessera_qsa_batch_tc";

fn sz(s: u64, c: u64, r: u64) -> [Dn; 3] {
    [(Seqs, s), (Context, c), (Rows, r)]
}
fn cfg(compress: u32, budget: u32, rotary: u32) -> Qsa {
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
fn bf16(kv: &'static dyn Load) -> Pins {
    Pins::all(BF16_FORM).activations(BF16_FORM).kept(kv)
}
fn info(p: &Plan) -> (String, usize) {
    let f = |s: &&Step| s.kernel.name() == "fast_qsa_batch";
    let s = p.steps.iter().find(f).unwrap();
    (entry(&s.kernel.source()).into(), s.kernel.launches(s).len())
}
fn tc_runs() -> Vec<Settings> {
    let ok = |s: &Settings| {
        s.gpu() == Some(Backend::Cuda) && Device::guess(s).platform.bf16_tile().is_some()
    };
    runs().into_iter().filter(ok).collect()
}

fn build([s, c, r, h, d]: [u64; 5], q: Qsa, cached: Option<bool>, sq: bool) -> Graph {
    let mut dims = vec![Dim::fixed(H, h), Dim::fixed(D, d)];
    dims.extend([Dim::bounded(Seqs, s), Dim::bounded(Context, c)]);
    dims.extend((r > 0).then_some(Dim::bounded(Rows, r)));
    dims.extend((cached == Some(true)).then_some(Dim::fixed(BD, d / u64::from(q.compress))));
    let (m, pt) = (Model::new(dims), |role, ty| Port { role, ty });
    let kn = m.weight(&[PathSeg::Field("k_norm".into())], Ty::new([D], F32));
    let Some(cf) = cached else {
        let fq = pt(Role::Tokens, Ty::new([Seqs, Context, H, D], F32));
        let fk = pt(Role::Tokens, Ty::new([Seqs, Context, D], F32));
        let [qi, kr] = m.entry(EntryKind::Forward, [fq, fk]);
        return m.finish([(Role::Keys, &m.qsa(q, [&qi, &kr, &kn]))]);
    };
    let (u, tk) = (Ty::new([Rows], U32), Role::Tokens);
    let q_p = pt(tk, Ty::new([Rows, H, D], F32));
    let k_p = pt(tk, Ty::new([Rows, D], F32));
    let [qi, kr, sl, po] = m.entry(
        EntryKind::Step,
        [q_p, k_p, pt(Role::Slots, u.clone()), pt(Role::Positions, u)],
    );
    let (qi, by) = (if sq { qi.scale(1.0) } else { qi }, [&sl, &po]);
    let ka = kr.append(&m.kept(Ty::new([Seqs, Context, D], F32)), by);
    let bk = Ty::new([Seqs, Context, BD], F32);
    let out = if cf {
        m.qsa_rows_cached(q, [&qi, &ka, &kn], by, &m.kept(bk))
    } else {
        m.qsa_rows(q, [&qi, &ka, &kn], by)
    };
    m.finish([(Role::Keys, &out)])
}

fn chunk(g: &Graph, ps: &[(usize, usize)], n: &mut Noise) -> Vec<Tensor> {
    let (len, r) = (ps.len(), [(Rows, ps.len() as u64)]);
    let col = |f: fn(&(usize, usize)) -> u32| Tensor::u32(vec![len], ps.iter().map(f).collect());
    let q = fill(g, &Ty::new([Rows, H, D], F32), &r, n).unwrap();
    let k = fill(g, &Ty::new([Rows, D], F32), &r, n).unwrap();
    vec![q, k, col(|p| p.0 as u32), col(|p| p.1 as u32)]
}

struct Pair(Box<dyn Run>, Box<dyn Run>);
impl Pair {
    fn open(g: &Graph, d: &[Dn], w: &Tensor, de: &Device, s: &Settings, rev: bool) -> Self {
        let ld = |dev: &Device, want: &str| {
            let p = lower(g, 0, d, dev).unwrap();
            assert_eq!(info(&p).0, want);
            let mut r = open(p.clone(), s).unwrap();
            if rev {
                upload_reversed_tables(r.as_mut(), &p);
            }
            r.load(0, w.view()).unwrap();
            r
        };
        Self(ld(de, V2), ld(&de.clone().with_compute(Compute::Bf16), TC))
    }
    fn chk(&mut self, f: &[Tensor], picks: usize, max_d: usize) -> (Vec<usize>, Vec<usize>) {
        let vs: Vec<_> = f.iter().map(Tensor::view).collect();
        let e = self.0.run(&vs).unwrap()[0].indices().unwrap();
        let t = self.1.run(&vs).unwrap()[0].indices().unwrap();
        let it = t.chunks_exact(picks).zip(e.chunks_exact(picks));
        let bad = it.filter(|(a, b)| a != b).count();
        assert!(bad <= max_d, "{bad} rows differed (max {max_d})");
        (e, t)
    }
}

fn check_layouts(arch: &str) {
    let (dev, dims) = (cuda_dev(arch, Compute::Exact), sz(2, 64, 16));
    let lays: [&'static dyn kept::Layout; 3] = [kept::DENSE, &kept::PAGED16, kept::RING];
    for c in [false, true] {
        let g = build([2, 64, 16, 4, 128], cfg(4, 16, 64), Some(c), false);
        for kv in [F32_FORM, BF16_FORM, FP8_FORM] {
            for lay in lays {
                let mut de = dev.clone().pinned(Pins::default().kept(kv));
                de.kept = lay;
                assert_eq!(info(&lower(&g, 0, &dims, &de).unwrap()).0, V2);
                let tc = de.with_compute(Compute::Bf16);
                assert_eq!(info(&lower(&g, 0, &dims, &tc).unwrap()).0, TC);
            }
        }
    }
    let ga = build([2, 64, 16, 4, 128], cfg(4, 64, 64), Some(true), false);
    let d_all = dev.pinned(bf16(FP8_FORM)).with_compute(Compute::Bf16);
    assert_eq!(info(&lower(&ga, 0, &dims, &d_all).unwrap()), (V2.into(), 1));
}

fn check_bf16(s: &Settings, [sq, c, r, h, d, cp, b, ro]: [u64; 8], seed: u64) {
    let q = cfg(cp as u32, b as u32, ro as u32);
    let (dims, mut n) = (sz(sq, c, r), Noise(seed));
    let g = build([sq, c, r, h, d], q, Some(true), true);
    let w = fill(&g, &Ty::new([D], F32), &dims, &mut n).unwrap();
    let cu = c as usize;
    let ps: Vec<_> = (0..r as usize).map(|i| (i / cu, i % cu)).collect();
    let f = chunk(&g, &ps, &mut n);
    let de = Device::guess(s).pinned(bf16(BF16_FORM));
    Pair::open(&g, &dims, &w, &de, s, false).chk(&f, q.picks() as usize, 0);
}

fn check_whole(s: &Settings, [sq, c, h, d, cp, b, ro]: [u64; 7], seed: u64) {
    let (q, dims, mut n) = (
        cfg(cp as u32, b as u32, ro as u32),
        [(Seqs, sq), (Context, c)],
        Noise(seed),
    );
    let g = build([sq, c, 0, h, d], q, None, false);
    let w = fill(&g, &Ty::new([D], F32), &dims, &mut n).unwrap();
    let mk = |p: &Port| fill(&g, &p.ty, &dims, &mut n).unwrap();
    let ins: Vec<_> = g.entries[0].inputs.iter().map(mk).collect();
    let de = Device::guess(s).pinned(Pins::all(F32_FORM));
    let (e, _) = Pair::open(&g, &dims, &w, &de, s, false).chk(&ins, q.picks() as usize, 2);
    assert_eq!(e, run(&g, &[w], 0, &ins).unwrap()[0].indices().unwrap());
}

fn check_ragged(s: &Settings) {
    let (q, dims, mut n) = (cfg(4, 12, 64), sz(2, 128, 36), Noise(709));
    let gc = build([2, 128, 36, 4, 128], q, Some(true), true);
    let gu = build([2, 128, 36, 4, 128], q, Some(false), true);
    let w = fill(&gc, &Ty::new([D], F32), &dims, &mut n).unwrap();
    let p3: Vec<_> = (0..18)
        .flat_map(|i| [(0, if i < 10 { 54 + i } else { i - 10 }), (1, i % 8)])
        .collect();
    let ps = [
        (0..18).flat_map(|p| [(0, p), (1, p)]).collect::<Vec<_>>(),
        (18..36).flat_map(|p| [(1, p), (0, p)]).collect(),
        (36..54).flat_map(|p| [(0, p), (1, p)]).collect(),
        p3,
    ];
    let chunks: Vec<_> = ps.iter().map(|p| chunk(&gc, p, &mut n)).collect();
    let psets = [bf16(FP8_FORM), bf16(BF16_FORM), Pins::all(F32_FORM)];
    let lays: [&'static dyn kept::Layout; 3] = [kept::DENSE, &kept::PAGED16, kept::RING];
    for (c, g) in [(true, &gc), (false, &gu)] {
        for lay in lays {
            for pins in &psets {
                let mut de = Device::guess(s).pinned(pins.clone());
                de.kept = lay;
                let mut p = Pair::open(g, &dims, &w, &de, s, lay.page().is_some());
                let md = if c && pins.kept.name() != "f32" { 0 } else { 2 };
                for f in &chunks {
                    p.chk(f, 15, md);
                }
            }
        }
    }
    for dr in [1usize, 8] {
        let gd = build([1, 128, dr as u64, 4, 128], q, Some(true), true);
        let dsz = sz(1, 128, dr as u64);
        let mut de = Device::guess(s).pinned(psets[0].clone());
        de.kept = &kept::PAGED16;
        let mut p = Pair::open(&gd, &dsz, &w, &de, s, true);
        for st in 0..(32 / dr).min(24) {
            let ps: Vec<_> = (0..dr).map(|i| (0, st * dr + i)).collect();
            p.chk(&chunk(&gd, &ps, &mut n), 15, 0);
        }
    }
}

fn edge_case() -> (Graph, [Tensor; 1], [Tensor; 4], Vec<usize>) {
    let g = build([1, 32, 32, 5, 32], cfg(4, 8, 0), Some(false), false);
    let wt = [Tensor::f32(vec![32], vec![0.0; 32])];
    let (mut kr, mut qi) = (vec![0.0f32; 1024], vec![0.0f32; 5120]);
    for i in 0..32 {
        kr[i * 32 + i / 4] = 1.0;
        for (o, v) in [(3, 4.0), (1, 2.0), (130, 1.0)] {
            qi[i * 160 + o] = v;
        }
    }
    qi[3360..3520].fill(-1.0);
    for (i, v) in [
        (3232, f32::NAN),
        (3264, f32::NEG_INFINITY),
        (3525, f32::INFINITY),
    ] {
        qi[i] = v;
    }
    let u = |v| Tensor::u32(vec![32], v);
    let f = [
        Tensor::f32(vec![32, 5, 32], qi),
        Tensor::f32(vec![32, 32], kr),
        u(vec![0; 32]),
        u((0..32).collect()),
    ];
    let want = run_kept(&g, &wt, &mut Store::default(), 0, &f).unwrap()[0]
        .indices()
        .unwrap();
    (g, wt, f, want)
}

#[test]
fn fast_qsa_tc_selection() {
    check_layouts("sm_80");
    let gq = build([2, 2048, 2048, 4, 128], cfg(4, 64, 64), Some(true), false);
    for rows in [1u64, 64, 2048] {
        for arch in ["sm_75", "sm_80", "sm_90", "sm_120", "sm_121"] {
            let d = sz(2, 2048, rows);
            let base = cuda_dev(arch, Compute::Exact).pinned(bf16(FP8_FORM));
            assert_eq!(info(&lower(&gq, 0, &d, &base).unwrap()).0, V2);
            let tc = base.with_compute(Compute::Bf16);
            assert_eq!(
                info(&lower(&gq, 0, &d, &tc).unwrap()).0,
                if arch == "sm_75" { V2 } else { TC }
            );
        }
    }
}

#[test]
fn qsa_tc_bf16_parity() {
    let cases = [
        [2, 48, 96, 4, 128, 4, 16, 64],
        [1, 64, 64, 16, 256, 4, 16, 64],
        [1, 64, 64, 24, 256, 4, 12, 64],
        [2, 32, 64, 1, 12, 2, 4, 8],
        [2, 40, 80, 3, 20, 4, 12, 16],
        [1, 48, 48, 5, 36, 4, 12, 16],
        [1, 48, 48, 7, 136, 4, 12, 64],
    ];
    for s in tc_runs() {
        for (i, &sh) in cases.iter().enumerate() {
            check_bf16(&s, sh, 301 + i as u64 * 17);
        }
    }
}

#[test]
fn qsa_tc_whole_parity() {
    let cases = [
        [2, 48, 4, 128, 4, 16, 64],
        [1, 64, 16, 256, 4, 16, 64],
        [2, 32, 3, 20, 4, 8, 8],
    ];
    for s in tc_runs() {
        for (i, &sh) in cases.iter().enumerate() {
            check_whole(&s, sh, 401 + i as u64 * 19);
        }
    }
}

#[test]
fn qsa_tc_ragged_parity() {
    for s in tc_runs() {
        check_ragged(&s);
    }
}

#[test]
fn qsa_tc_batch_parity() {
    for s in tc_runs() {
        check_bf16(&s, [1, 320, 300, 16, 256, 4, 16, 64], 911);
    }
}

#[test]
fn qsa_tc_edge_parity() {
    let (g, wt, f, want) = edge_case();
    let dims = sz(1, 32, 32);
    for s in tc_runs() {
        let de = Device::guess(&s).pinned(Pins::all(F32_FORM));
        let (e, t) = Pair::open(&g, &dims, &wt[0], &de, &s, false).chk(&f, 11, 0);
        assert_eq!((&t, &t), (&e, &want));
    }
}
