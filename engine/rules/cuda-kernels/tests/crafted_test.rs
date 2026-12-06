//! Checks on crafted inputs, outside the JSON case format.

mod common;

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rocm_kernels as _;

use common::{exec, live_runs, to_f32, typed};
use tessera_gpukit::backend::Backend;
use tessera_graph::DType;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Plan, Settings, lower};
use tessera_testkit::graphs::{Bias, Gates, Route, route};

fn spec(width: u64, top_k: u64, bf16: bool, bias: Bias, gates: Gates) -> Route {
    let max_rows = if gates == Gates::None { 64 } else { 2048 };
    Route {
        width,
        top_k,
        max_rows,
        bf16,
        bias,
        gates,
        scale: 1.0,
    }
}

fn device(settings: &Settings, bf16: bool, compute: Compute) -> Device {
    let pins = match bf16 {
        true => Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
        false => Pins::default(),
    };
    Device::guess(settings).pinned(pins).with_compute(compute)
}

fn tensor(bf16: bool, shape: Vec<usize>, vals: &[f32]) -> Tensor {
    typed(
        shape,
        if bf16 { DType::Bf16 } else { DType::F32 },
        vals.to_vec(),
    )
}

/// Moves input 0 to `shift` bytes into a new buffer.
fn shift_input(plan: &mut Plan, shift: usize) {
    let buf = plan.buffers.len() as u32;
    plan.buffers.push(plan.inputs[0].bytes() + shift);
    if !plan.zones.is_empty() {
        plan.zones.push(0);
    }
    for loc in [&mut plan.inputs[0], &mut plan.steps[0].reads[0]] {
        (loc.buffer, loc.offset) = (buf, shift);
    }
}

/// Runs `spec` on `scores` and the interpreter. NaN matches NaN.
fn check(settings: &Settings, spec: &Route, dev: &Device, scores: &[f32], shift: usize) {
    let g = route(spec);
    let rows = scores.len() / spec.width as usize;
    let input = tensor(spec.bf16, vec![rows, spec.width as usize], scores);
    let wide = Tensor::f32(input.shape.to_vec(), to_f32(&input));
    let f32_spec = Route {
        bf16: false,
        ..spec.clone()
    };
    let want = run(&route(&f32_spec), &[], 0, &[wide]).unwrap();
    let mut plan = lower(&g, 0, &[(Rows, rows as u64)], dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "{spec:?}");
    if shift > 0 {
        shift_input(&mut plan, shift);
    }
    let got = exec(plan, &[], &[input], settings);
    let ids = got.len() - 1;
    let (gi, wi) = (got[ids].indices().unwrap(), want[ids].indices().unwrap());
    if ids == 0 {
        assert_eq!(gi, wi, "{spec:?}");
        return;
    }
    let tol = if spec.bf16 { 1e-2 } else { 1e-5 };
    let (gg, wg) = (to_f32(&got[0]), want[0].floats().unwrap());
    for i in 0..wg.len() {
        let (g, w) = (gg[i], wg[i]);
        assert!(g.is_nan() == w.is_nan(), "{spec:?} slot {i}: {g} vs {w}");
        assert!(
            w.is_nan() || (g - w).abs() < tol,
            "{spec:?} slot {i}: {g} vs {w}"
        );
        // A slot of zero weight may name any id.
        assert!(w == 0.0 || gi[i] == wi[i], "{spec:?} slot {i}");
    }
}

fn live() -> Vec<Settings> {
    [Backend::Cuda, Backend::Rocm]
        .into_iter()
        .filter_map(live_runs)
        .collect()
}

/// A -0.0 winner keeps its sign bit.
#[test]
fn negative_zero_gate() {
    for settings in live() {
        for bf16 in [false, true] {
            let s = spec(256, 2, bf16, Bias::None, Gates::Sum);
            let mut sc = vec![-1.0f32; 256];
            (sc[0], sc[1]) = (1.0, -0.0);
            let dev = device(&settings, bf16, Compute::Exact);
            let plan = lower(&route(&s), 0, &[(Rows, 1)], &dev).unwrap();
            let got = to_f32(&exec(plan, &[], &[tensor(bf16, vec![1, 256], &sc)], &settings)[0]);
            assert_eq!(
                [got[0].to_bits(), got[1].to_bits()],
                [0x3f80_0000, 0x8000_0000]
            );
        }
    }
}

/// A bf16 bias add rounds a near tie down.
#[test]
fn bf16_bias_tie() {
    for settings in live() {
        for w in [128usize, 512, 576] {
            let mut sc = vec![0.25f32; w];
            (sc[0], sc[1]) = (1.0, 1.0);
            let mut bv = vec![0.0f32; w];
            bv[1] = 1.0 / 512.0;
            let s = spec(w as u64, 1, true, Bias::Input, Gates::Sum);
            let dev = device(&settings, true, Compute::Exact);
            let plan = lower(&route(&s), 0, &[(Rows, 1)], &dev).unwrap();
            let ins = [tensor(true, vec![1, w], &sc), tensor(true, vec![w], &bv)];
            assert_eq!(exec(plan, &[], &ins, &settings)[1].indices().unwrap(), &[0]);
        }
    }
}

/// Rows with -inf, NaN, inf and signed zeros.
#[test]
fn special_rows() {
    for settings in live() {
        for (w, bf16) in [(128usize, false), (512, false), (576, false), (512, true)] {
            let mut sc = vec![-8.0f32; 6 * w];
            (sc[3], sc[5]) = (0.0, 1.0);
            sc[w..2 * w].fill(f32::NEG_INFINITY);
            sc[w + 3] = 0.0;
            sc[2 * w..3 * w].fill(f32::NEG_INFINITY);
            sc[2 * w + 3] = -5.0;
            (sc[3 * w], sc[3 * w + 1], sc[3 * w + 7]) = (0.0, 0.0, f32::NAN);
            (sc[4 * w], sc[4 * w + 6]) = (0.0, f32::INFINITY);
            sc[5 * w..6 * w].fill(f32::NEG_INFINITY);
            let picked = spec(w as u64, 2, bf16, Bias::None, Gates::Picked);
            check(
                &settings,
                &picked,
                &device(&settings, bf16, Compute::Exact),
                &sc,
                0,
            );
            let mut sc: Vec<f32> = (0..4 * w)
                .map(|i| ((i * 37 % 101) as f32) / 25.0 - 2.0)
                .collect();
            (sc[0], sc[3], sc[2 * w + 7]) = (1.5, 1.5, f32::NAN);
            sc[w..2 * w].fill(f32::NEG_INFINITY);
            (sc[w + 2], sc[w + 9], sc[w + 17]) = (-0.0, 0.0, -2.0);
            sc[3 * w..4 * w].fill(f32::NEG_INFINITY);
            let soft = spec(w as u64, 8, bf16, Bias::None, Gates::Softmax);
            check(
                &settings,
                &soft,
                &device(&settings, bf16, Compute::Bf16),
                &sc,
                0,
            );
        }
    }
}

/// A bf16 view two bytes past its buffer start.
#[test]
fn misaligned_bf16() {
    for settings in live() {
        let sc: Vec<f32> = (0..4 * 512)
            .map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0)
            .collect();
        let dev = device(&settings, true, Compute::Exact);
        for gates in [Gates::None, Gates::Sum] {
            check(
                &settings,
                &spec(512, 10, true, Bias::None, gates),
                &dev,
                &sc,
                2,
            );
        }
    }
}

/// Gate-down checks on overflow, cancellation and leakage.
mod gate_down {
    use super::common::{exec, live_platform};
    use tessera_gpukit::backend::Backend;
    use tessera_graph::DimName::Rows;
    use tessera_graph::Graph;
    use tessera_interp::{Tensor, run};
    use tessera_lower::form::{BF16_FORM, named};
    use tessera_lower::{Compute, Device, Pins, Plan, Settings, Site, lower};
    use tessera_testkit::graphs::{GateDown, gate_down};

    const RULE: &str = "cuda_gate_down_mxfp8";

    fn graph(widths: [u64; 2], rank: u64) -> Graph {
        gate_down(&GateDown {
            widths,
            rank,
            slots: 0,
            slot: 0,
            max_rows: 4096,
        })
    }

    fn pins() -> Pins {
        Pins::all(named("mxfp8").expect("mxfp8 form"))
    }

    fn live() -> Option<(Settings, Device)> {
        let mx = |d: Device| d.pinned(pins()).with_compute(Compute::Bf16);
        let (settings, platform) = live_platform(Backend::Cuda, |s| {
            lower(
                &graph([256, 256], 64),
                0,
                &[(Rows, 8)],
                &mx(Device::guess(s)),
            )
            .unwrap()
        })?;
        platform.mxfp8_tile()?;
        let dev = mx(Device::guess(&settings).on(platform));
        Some((settings, dev))
    }

    /// An mxfp8 weight of `shape`, zero outside `set`.
    fn sparse(shape: [usize; 2], set: &[(usize, f32)]) -> Tensor {
        let mut raw = vec![0.0f32; shape[0] * shape[1]];
        for &(at, val) in set {
            raw[at] = val;
        }
        let mx = named("mxfp8").expect("mxfp8 form");
        Tensor::f32(shape.to_vec(), mx.roundtrip(&raw))
    }

    fn fused(plan: &Plan) -> bool {
        plan.steps.iter().any(|s| s.kernel.name() == RULE)
    }

    fn out(plan: Plan, w: &Tensor, ins: &[Tensor], settings: &Settings) -> Vec<f32> {
        let got = exec(plan, std::slice::from_ref(w), ins, settings);
        got[0].floats().unwrap().to_vec()
    }

    fn row(rows: usize, width: usize, val: f32) -> Tensor {
        Tensor::f32(vec![rows, width], vec![val; rows * width])
    }

    fn rel(g: f32, w: f32) -> f32 {
        (g - w).abs() / w.abs().max(1.0)
    }

    /// Huge weights and inputs stay finite. Overflowing squares give zero.
    #[test]
    fn extreme_values() {
        let Some((settings, dev)) = live() else {
            return;
        };
        let g = graph([128, 128], 16);
        let half = |val: f32| {
            let set: Vec<_> = (0..16 * 256)
                .filter(|i| i % 256 < 128)
                .map(|i| (i, val))
                .collect();
            sparse([16, 256], &set)
        };
        let (a, b) = (row(1, 128, 4096.0), row(1, 128, 0.0));
        let w = half(2.0f32.powi(110));
        let want = run(&g, std::slice::from_ref(&w), 0, &[a.clone(), b.clone()]).unwrap();
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(fused(&plan));
        let got = out(plan.clone(), &w, &[a, b.clone()], &settings);
        for (&g, &w) in got.iter().zip(want[0].floats().unwrap()) {
            assert!(g.is_finite() && rel(g, w) < 1e-4, "{g:e} vs {w:e}");
        }
        let a = row(1, 128, 2.0f32.powi(70));
        let got = out(plan, &half(1.0), &[a, b], &settings);
        assert!(got.iter().all(|&g| g == 0.0));
    }

    /// An extreme row or column leaves others bit-exact.
    #[test]
    fn no_leakage() {
        let Some((settings, dev)) = live() else {
            return;
        };
        let g = graph([256, 256], 64);
        let big = 2.0f32.powi(20);
        let w_row = sparse([64, 512], &[(0, big), (1, -big)]);
        let mut cols = Vec::new();
        for col in 1..64 {
            cols.extend([(col * 512, big), (col * 512 + 1, -big)]);
        }
        let w_ord = sparse([64, 512], &cols);
        cols.push((0, 2.0f32.powi(110)));
        let w_mix = sparse([64, 512], &cols);
        for rows in [2usize, 16, 128] {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert!(fused(&plan));
            let mut a = vec![1.0f32; rows * 256];
            a[1] = 1.0 + 1.0 / 32.0;
            let ord = Tensor::f32(vec![rows, 256], a.clone());
            let zero = row(rows, 256, 0.0);
            a[256..512].fill(2.0f32.powi(44));
            let mixed = Tensor::f32(vec![rows, 256], a);
            let base = out(
                plan.clone(),
                &w_row,
                &[ord.clone(), zero.clone()],
                &settings,
            );
            let got = out(plan.clone(), &w_row, &[mixed, zero.clone()], &settings);
            for c in 0..64 {
                assert_eq!(base[c].to_bits(), got[c].to_bits(), "rows={rows} col={c}");
                assert_eq!(got[64 + c], 0.0, "rows={rows} col={c}");
            }
            if rows <= 8 {
                let want = run(
                    &g,
                    std::slice::from_ref(&w_row),
                    0,
                    &[ord.clone(), zero.clone()],
                );
                assert!(rel(base[0], want.unwrap()[0].floats().unwrap()[0]) < 1e-4);
            }
            let mut tree = vec![2.0f32.powi(50); rows * 256];
            for r in 0..rows {
                tree[r * 256] = 2.0f32.powi(64).next_down();
            }
            let tree = Tensor::f32(vec![rows, 256], tree);
            let w_one = sparse([64, 512], &[(0, 1.0)]);
            let got = out(plan.clone(), &w_one, &[tree, zero.clone()], &settings);
            assert!((0..rows).all(|r| got[r * 64] == 0.0), "rows={rows}");
            let base = out(
                plan.clone(),
                &w_ord,
                &[ord.clone(), zero.clone()],
                &settings,
            );
            let got = out(plan, &w_mix, &[ord.clone(), zero.clone()], &settings);
            let want = run(&g, std::slice::from_ref(&w_mix), 0, &[ord, zero]).unwrap();
            let want = want[0].floats().unwrap();
            for r in 0..rows {
                let at = r * 64;
                assert!(got[at].is_finite() && rel(got[at], want[at]) < 1e-4);
                for c in at + 1..at + 64 {
                    assert_eq!(base[c].to_bits(), got[c].to_bits(), "rows={rows} at={c}");
                }
            }
        }
    }

    /// Outputs of `dev`'s plan and of the unfused plan.
    fn with_parent(g: &Graph, dev: &Device, w: &Tensor, ins: &[Tensor; 2]) -> [Vec<f32>; 2] {
        let (settings, _) = live().expect("a live device");
        let rows = [(Rows, ins[0].shape[0] as u64)];
        let plan = lower(g, 0, &rows, dev).unwrap();
        let parent = lower(g, 0, &rows, &dev.clone().without(RULE)).unwrap();
        assert!(!fused(&parent));
        [out(plan, w, ins, &settings), out(parent, w, ins, &settings)]
    }

    /// A declined plan matches its parent and `first` exactly.
    fn declines(g: &Graph, dev: &Device, w: &Tensor, ins: &[Tensor; 2], first: f32) {
        let rows = [(Rows, ins[0].shape[0] as u64)];
        assert!(!fused(&lower(g, 0, &rows, dev).unwrap()));
        let [got, want] = with_parent(g, dev, w, ins);
        assert_eq!(got[0].to_bits(), want[0].to_bits());
        assert!((got[0] - first).abs() < 1e-4, "{} vs {first}", got[0]);
    }

    /// Rows of one huge lane and many large lanes.
    fn overflow_rows(rows: usize, width: usize, lanes: &[usize]) -> Tensor {
        let mut a = vec![0.0f32; rows * width];
        a[0] = 2.0f32.powi(64).next_down();
        for &l in lanes {
            a[l] = 1.25 * 2.0f32.powi(51);
        }
        Tensor::f32(vec![rows, width], a)
    }

    /// Fused and declined plans match the unfused plan.
    #[test]
    fn parent_parity() {
        let Some((_, dev)) = live() else {
            return;
        };
        let mut a = vec![0.0f32; 16 * 256];
        for r in 0..16 {
            (a[r * 256], a[r * 256 + 1]) = (1.0, 1.0 + 1.0 / 32.0);
        }
        let ins = [Tensor::f32(vec![16, 256], a), row(16, 384, 0.0)];
        let w = sparse([64, 640], &[(0, 1.0), (1, -1.0)]);
        let unequal = graph([256, 384], 64);
        assert!(fused(&lower(&unequal, 0, &[(Rows, 16)], &dev).unwrap()));
        let [got, want] = with_parent(&unequal, &dev, &w, &ins);
        for r in 0..16 {
            let (g, w) = (got[r * 64], want[r * 64]);
            assert!(
                (g - w).abs() < 1e-4 && g.abs() > 0.1,
                "r={r}: {g:e} vs {w:e}"
            );
        }
        let wide = graph([2304, 2304], 64);
        let lanes: Vec<usize> = (1..18).map(|j| 128 * j).collect();
        let ins = [overflow_rows(1, 2304, &lanes), row(1, 2304, 0.0)];
        let w = sparse([64, 4608], &[(0, 1.0)]);
        let warps1 = {
            let mut d = dev.clone();
            d.knobs.parse("pair_rms_concat:warps=1").unwrap();
            d
        };
        let barred = dev
            .clone()
            .without("pair_lane_rms")
            .without("pair_block_rms");
        let site = barred.clone().pinned(pins().site(Site::Norm, BF16_FORM));
        let narrow = graph([512, 512], 64);
        let lanes: Vec<usize> = [1usize, 2, 4, 8, 16].iter().map(|l| 128 + 4 * l).collect();
        let ins9 = [overflow_rows(9, 512, &lanes), row(9, 512, 0.0)];
        let w9 = sparse([64, 1024], &[(0, 1.0)]);
        let mut a = vec![1.0f32; 512];
        a[1] = 1.0 + 2.0f32.powi(-10);
        let ins1 = [Tensor::f32(vec![1, 512], a), row(1, 512, 0.0)];
        let w1 = sparse([64, 1024], &[(0, 1024.0), (1, -1024.0)]);
        assert!(fused(&lower(&wide, 0, &[(Rows, 1)], &dev).unwrap()));
        let [got, want] = with_parent(&wide, &dev, &w, &ins);
        assert_eq!((got[0].to_bits(), got[0]), (want[0].to_bits(), 0.0));
        declines(&wide, &warps1, &w, &ins, 48.0);
        declines(&narrow, &barred, &w9, &ins9, 0.0);
        declines(&narrow, &site, &w1, &ins1, 0.0);
    }
}

/// Hyper-connection mix under a per-node compute scope.
mod hc_mix {
    use super::common::gb10_host;
    use tessera_graph::DimName::Rows;
    use tessera_graph::{Composite, Graph, NodeId, Op, Region};
    use tessera_lower::form::BF16_FORM;
    use tessera_lower::{Compute, Device, Pins, Recipe, Scoped, Settings, lower};
    use tessera_testkit::graphs::{HcMix, HcPart, hc_mix};

    /// `g` with its matmul `which` in a layer region.
    fn scoped(mut g: Graph, which: usize) -> Graph {
        let mut mats = Vec::new();
        for (i, n) in g.nodes.iter().enumerate() {
            if n.op == Op::Matmul {
                mats.push(i);
            }
        }
        let at = mats[which];
        let id = NodeId(at as u32);
        g.regions.push(Region {
            kind: Composite::Layer,
            start: id,
            end: NodeId(id.0 + 1),
            inputs: g.nodes[at].args.clone(),
            outputs: vec![id],
        });
        g
    }

    /// Exact compute on one matmul rejects its rule.
    #[test]
    fn exact_matmul_rejects() {
        let recipe = Recipe {
            pins: Pins::all(BF16_FORM),
            compute: Compute::Bf16,
            scoped: vec![Scoped {
                at: "layer.0".into(),
                compute: Some(Compute::Exact),
                ..Scoped::default()
            }],
            ..Recipe::default()
        };
        let dev = Device::guess(&Settings::default())
            .on(gb10_host())
            .with(&recipe);
        let pre = hc_mix(&HcMix {
            part: HcPart::Pre,
            hidden: 2560,
            rank: 320,
            inject: 4,
            batch: 0,
            bf16_down: false,
            bf16_hn: false,
            bf16_weights: true,
            max_rows: 2048,
        });
        let banned = [
            "cuda_hc_down_inject",
            "cuda_hc_down_inject",
            "cuda_hc_up_mix",
        ];
        for (which, rule) in banned.into_iter().enumerate() {
            let plan = lower(&scoped(pre.clone(), which), 0, &[(Rows, 2048)], &dev).unwrap();
            assert!(plan.steps.iter().all(|s| s.rule != rule), "matmul {which}");
        }
    }
}

/// Wide top-k on rows with many equal values.
mod wide_top_k {
    use super::common::{exec, live_runs};
    use tessera_gpukit::backend::Backend;
    use tessera_graph::DimName::{Context, Rows};
    use tessera_interp::{Tensor, run};
    use tessera_lower::{Device, lower};
    use tessera_testkit::Noise;
    use tessera_testkit::graphs::{WideTopK, wide_top_k};

    /// Values on a 1/8 grid tie at the threshold.
    #[test]
    fn ties_match() {
        let Some(settings) = live_runs(Backend::Cuda) else {
            return;
        };
        let mut rng = Noise(4099);
        for (rows, width, k, knob) in [
            (1usize, 65_536usize, 2048u64, ""),
            (256, 16_384, 256, ""),
            (256, 16_384, 256, "fast_top_k:splits=4"),
        ] {
            let spec = WideTopK {
                max_rows: rows as u64,
                max_width: width as u64,
                top_k: k,
            };
            let g = wide_top_k(&spec);
            let mut x: Vec<f32> = (0..rows * width)
                .map(|_| (rng.draw() * 8.0).round() / 8.0)
                .collect();
            (x[0], x[2], x[width - 1]) = (4.0, 4.0, f32::NEG_INFINITY);
            let inputs = [Tensor::f32(vec![rows, width], x)];
            let want = run(&g, &[], 0, &inputs).unwrap();
            let mut dev = Device::guess(&settings);
            if !knob.is_empty() {
                dev.knobs.parse(knob).unwrap();
            }
            let sizes = [(Rows, rows as u64), (Context, width as u64)];
            let plan = lower(&g, 0, &sizes, &dev).unwrap();
            let got = exec(plan, &[], &inputs, &settings);
            assert_eq!(
                got[0].indices().unwrap(),
                want[0].indices().unwrap(),
                "rows={rows} {knob}"
            );
        }
    }
}

/// Narrow matmul on exact, extreme and rounding inputs.
mod narrow {
    use super::common::{exec, live_runs};
    use tessera_gpukit::backend::Backend;
    use tessera_graph::DimName::Rows;
    use tessera_interp::{Tensor, run};
    use tessera_lower::form::BF16_FORM;
    use tessera_lower::{Device, Pins, Plan, Settings, lower};
    use tessera_testkit::graphs::{Narrow, NarrowEpi, narrow};

    fn spec(epi: NarrowEpi) -> Narrow {
        Narrow {
            k: 64,
            n: 4,
            epi,
            prep: false,
            batch: 0,
            keep_product: false,
            max_rows: 4096,
        }
    }

    fn plan(g: &tessera_graph::Graph, rows: usize, pins: Pins, s: &Settings) -> Plan {
        let plan = lower(g, 0, &[(Rows, rows as u64)], &Device::guess(s).pinned(pins)).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|st| st.kernel.name() == "cuda_mm_bf16_narrow")
        );
        plan
    }

    fn bf16(v: f32) -> f32 {
        let bits = v.to_bits();
        f32::from_bits(bits.wrapping_add(((bits >> 16) & 1) + 0x7fff) & 0xffff_0000)
    }

    /// Fp32 range stays bit-exact. Huge inputs avoid NaN.
    #[test]
    fn exact_range() {
        let Some(s) = live_runs(Backend::Cuda) else {
            return;
        };
        let g = narrow(&spec(NarrowEpi::Plain));
        for rows in [4usize, 64] {
            let mut x = vec![0.0f32; rows * 64];
            for r in 0..rows {
                x[r * 64..r * 64 + 4].copy_from_slice(&[131072.0, 2.0f32.powi(-25), 1.0e38, -1.0]);
            }
            let mut w = vec![0.0f32; 4 * 64];
            for i in [0, 1, 65, 128, 131, 194] {
                w[i] = 1.0;
            }
            let (x, w) = (Tensor::f32(vec![rows, 64], x), Tensor::f32(vec![4, 64], w));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let got = exec(plan(&g, rows, Pins::all(BF16_FORM), &s), &[w], &[x], &s);
            let bits = |t: &Tensor| {
                t.floats()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&got[0]), bits(&want[0]), "rows={rows}");
        }
        for epi in [
            NarrowEpi::HcInject,
            NarrowEpi::Sigmoid,
            NarrowEpi::Silu,
            NarrowEpi::Tanh,
            NarrowEpi::Relu,
        ] {
            let g = narrow(&spec(epi));
            let (mut x, mut w) = (vec![0.0f32; 4 * 64], vec![0.0f32; 4 * 64]);
            for i in 0..4 {
                x[i * 64] = if i % 2 == 0 { 1.0e38 } else { -1.0e38 };
                w[i * 64] = 1.0;
            }
            let ins = [Tensor::f32(vec![4, 64], x)];
            let got = exec(
                plan(&g, 4, Pins::all(BF16_FORM), &s),
                &[Tensor::f32(vec![4, 64], w)],
                &ins,
                &s,
            );
            assert!(
                got[0].floats().unwrap().iter().all(|v| !v.is_nan()),
                "{epi:?}"
            );
        }
    }

    /// Bf16 activations round at each stage boundary.
    #[test]
    fn bf16_rounding() {
        let Some(s) = live_runs(Backend::Cuda) else {
            return;
        };
        let g = narrow(&spec(NarrowEpi::HcInject));
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
        for rows in [4usize, 40] {
            let x: Vec<f32> = (0..rows * 64)
                .map(|i| (((i / 64) * 7 + (i % 64) * 3) as f32 * 0.017).sin())
                .collect();
            let w: Vec<f32> = (0..4 * 64)
                .map(|i| bf16((((i / 64) * 13 + (i % 64) * 5) as f32 * 0.031).cos() * 0.25))
                .collect();
            let mut want = vec![0.0f32; rows * 4];
            for r in 0..rows {
                for c in 0..4 {
                    let mut acc = 0.0f32;
                    for k in 0..64 {
                        acc = w[c * 64 + k].mul_add(x[r * 64 + k], acc);
                    }
                    let t = bf16(0.25 * bf16(acc));
                    want[r * 4 + c] = 2.0 * bf16(1.0 / (1.0 + (-t).exp()));
                }
            }
            let ins = [Tensor::f32(vec![rows, 64], x)];
            let got = exec(
                plan(&g, rows, pins.clone(), &s),
                &[Tensor::f32(vec![4, 64], w)],
                &ins,
                &s,
            );
            let got = got[0].floats().unwrap();
            let off = tessera_testkit::max_abs_diff(got, &want);
            assert!(off <= 1e-6, "rows={rows} off={off:e}");
        }
    }
}

/// Shared MLP pieces on inputs near the f32 limit.
mod shared_mlp {
    use super::common::{exec, live_runs};
    use tessera_gpukit::backend::Backend;
    use tessera_graph::DimName::Rows;
    use tessera_interp::{Tensor, run};
    use tessera_lower::form::named;
    use tessera_lower::{Device, Pins, lower};
    use tessera_testkit::graphs::{MlpPart, SharedMlp, shared_mlp};

    /// A huge input times a block scale stays finite.
    #[test]
    fn finite_range() {
        let Some(s) = live_runs(Backend::Cuda) else {
            return;
        };
        for (form, x_bits, w) in [
            ("mxfp8", 0x7c00_0000u32, 1.0f32),
            ("int4_g32", 0x7e80_0000, 0.5),
        ] {
            let form = named(form).expect("a weight form");
            let dev = Device::guess(&s).pinned(Pins::all(form));
            for (part, residual) in [
                (MlpPart::Swiglu, false),
                (MlpPart::Down, false),
                (MlpPart::Down, true),
            ] {
                let g = shared_mlp(&SharedMlp {
                    part,
                    k: 32,
                    n: 2,
                    swap_mul: false,
                    residual,
                    swap_add: false,
                    expose: false,
                    max_rows: 64,
                });
                let mut x = vec![0.0f32; 32];
                (x[0], x[1]) = (f32::from_bits(x_bits), 1.0);
                let mut ins = vec![Tensor::f32(vec![1, 32], x)];
                let mut ws = Vec::new();
                if part == MlpPart::Swiglu {
                    let (mut wg, mut wu) = (vec![0.0f32; 64], vec![0.0f32; 64]);
                    (wg[0], wg[33], wu[1], wu[32]) = (w, 1.0, 1.0, w);
                    ws.extend([wg, wu]);
                } else {
                    ins[0] = Tensor::f32(
                        vec![1, 32],
                        [&[f32::from_bits(x_bits)], &[0.0f32; 31][..]].concat(),
                    );
                    let mut wd = vec![0.0f32; 64];
                    (wd[0], wd[32]) = (w, -w);
                    ws.push(wd);
                    ins.push(Tensor::f32(vec![1, 1], vec![1.0]));
                    if residual {
                        ins.push(Tensor::f32(vec![1, 2], vec![0.0, 0.0]));
                    }
                }
                let ws: Vec<Tensor> = ws
                    .iter()
                    .map(|v| Tensor::f32(vec![2, 32], form.roundtrip(v)))
                    .collect();
                let want = run(&g, &ws, 0, &ins).unwrap();
                let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
                assert_eq!(plan.steps.len(), 1, "{part:?}");
                let got = exec(plan, &ws, &ins, &s);
                for (a, b) in got[0]
                    .floats()
                    .unwrap()
                    .iter()
                    .zip(want[0].floats().unwrap())
                {
                    assert!(
                        a.is_finite() && (a - b).abs() / b.abs().max(1.0) <= 1e-5,
                        "{part:?} {a} vs {b}"
                    );
                }
            }
        }
    }
}

/// Norm gate rounding and range on crafted values.
mod norm_gate {
    use super::common::{exec, live_runs};
    use tessera_gpukit::backend::Backend;
    use tessera_graph::DimName::Rows;
    use tessera_graph::{Act, Bf16};
    use tessera_interp::Tensor;
    use tessera_lower::form::{BF16_FORM, F32_FORM};
    use tessera_lower::{Device, Pins, Settings, lower};
    use tessera_testkit::graphs::{NormGate, norm_gate};

    const PROBES: [u32; 8] = [
        0x3f80_8000,
        0x3f81_8000,
        0xbf80_8000,
        0xbf81_8000,
        0x7f7f_0000,
        0x7f7f_c000,
        0xff7f_c000,
        0,
    ];

    /// One row through a norm gate of weight `w`.
    fn go(s: &Settings, pins: Pins, eps: f32, ins: [Vec<f32>; 3]) -> Vec<f32> {
        let [w, x, z] = ins;
        let width = w.len();
        let g = norm_gate(&NormGate {
            heads: 1,
            width: width as u64,
            act: Act::Sigmoid,
            eps,
            bf16: false,
            swap_mul: false,
            flat_gate: false,
            expose_norm: false,
            max_rows: 2048,
        });
        let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(s).pinned(pins)).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let row = |v| Tensor::f32(vec![1, 1, width], v);
        let got = exec(plan, &[Tensor::f32(vec![width], w)], &[row(x), row(z)], s);
        got[0].view().to_f32().unwrap()
    }

    /// Bf16 outputs round half to even and saturate.
    #[test]
    fn bf16_rounding() {
        let Some(s) = live_runs(Backend::Cuda) else {
            return;
        };
        let pins = Pins::default()
            .activations(BF16_FORM)
            .outputs(BF16_FORM)
            .pin("norm", F32_FORM);
        let w: Vec<f32> = (0..128).map(|i| f32::from_bits(PROBES[i % 8])).collect();
        let got = go(&s, pins, 0.0, [w.clone(), vec![1.0; 128], vec![100.0; 128]]);
        for (g, w) in got.iter().zip(&w) {
            assert_eq!(g.to_bits(), u32::from(Bf16::from(*w).0) << 16);
        }
    }

    /// Huge, tiny, NaN and inf rows follow the norm.
    #[test]
    fn extreme_rows() {
        let Some(s) = live_runs(Backend::Cuda) else {
            return;
        };
        let pins = Pins::default().pin("norm", F32_FORM);
        for wl in [128usize, 256] {
            let z = vec![0.0; wl];
            for (scale, eps) in [(1e20, 1e-6), (3e38, 1e-6), (1e-22, 0.0), (1e-20, 0.0)] {
                let got = go(
                    &s,
                    pins.clone(),
                    eps,
                    [vec![1.0; wl], vec![scale; wl], z.clone()],
                );
                assert!(got.iter().all(|v| v.is_finite() && (v - 0.5).abs() < 1e-5));
            }
            let got = go(
                &s,
                pins.clone(),
                1e-6,
                [vec![3e38; wl], vec![0.5; wl], z.clone()],
            );
            assert!(
                got.iter()
                    .all(|v| v.is_finite() && (v - 1.5e38).abs() < 1.5e33)
            );
            let (mut nan, mut inf) = (vec![1.0; wl], vec![1.0; wl]);
            (nan[wl - 7], inf[17]) = (f32::NAN, f32::INFINITY);
            let got = go(&s, pins.clone(), 1e-6, [vec![1.0; wl], nan, z.clone()]);
            assert!(got.iter().all(|v| v.is_nan()));
            let got = go(&s, pins.clone(), 1e-6, [vec![1.0; wl], inf, z.clone()]);
            assert!(got[17].is_nan() && got.iter().enumerate().all(|(i, &v)| i == 17 || v == 0.0));
        }
    }
}
