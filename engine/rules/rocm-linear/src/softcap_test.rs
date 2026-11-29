//! Selection and parity tests for ROCm softcapped SwiGLU MoE fusion.

use crate::rocm_test::{add_weight, rdna3_platform, rocm_gpu_setup, rotated_matmul, row_stage};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, NodeId, Op, Output, PathSeg, Port, Role,
    Shape, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, Settings, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32};

fn softcap_node(g: &mut Graph, x: NodeId, cap: f32, ty: &TensorType) -> NodeId {
    let s1 = row_stage(g, Stage::Scale(cap.recip()), vec![x], ty.clone());
    let th = row_stage(g, Stage::Act(Act::Tanh), vec![s1], ty.clone());
    row_stage(g, Stage::Scale(cap), vec![th], ty.clone())
}

fn inkling_moe_graph(dims: [u64; 4], gcap: f32, ucap: f32) -> Graph {
    let [_, top_k, hidden, ffn] = dims;
    let mut g = Graph::new(vec![Dim::bounded(Rows, 2048)]);
    let [row, tk, h_d, f_d] = [
        DimExpr::from(Rows),
        DimExpr::Const(top_k),
        DimExpr::Const(hidden),
        DimExpr::Const(ffn),
    ];
    let f32_ty = |sh| TensorType::new(sh, DType::F32);
    let x_ty = f32_ty(vec![row.clone(), h_d.clone()]);
    let ids_ty = TensorType::new(vec![row.clone(), tk.clone()], DType::U32);
    let x_in = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        Vec::new(),
        x_ty.clone(),
    );
    let ids_in = push_node(
        &mut g,
        Op::Input { entry: 0, port: 1 },
        Vec::new(),
        ids_ty.clone(),
    );
    let one = vec![row.clone(), DimExpr::Const(1), h_d.clone()];
    let rsh = push_node(
        &mut g,
        Op::View(View::Reshape(Shape(one.clone()))),
        vec![x_in],
        f32_ty(one),
    );
    let slots = push_node(
        &mut g,
        Op::View(View::Expand {
            axis: 1,
            to: tk.clone(),
        }),
        vec![rsh],
        f32_ty(vec![row.clone(), tk.clone(), h_d.clone()]),
    );
    let gate = rotated_matmul(&mut g, slots, ids_in, "gate_", dims);
    let up = rotated_matmul(&mut g, slots, ids_in, "up_", dims);
    let f_ty = f32_ty(vec![row.clone(), tk.clone(), f_d]);
    let up_cap = softcap_node(&mut g, up, ucap, &f_ty);
    let gate_cap = softcap_node(&mut g, gate, gcap, &f_ty);
    let half = row_stage(&mut g, Stage::Scale(0.5), vec![gate_cap], f_ty.clone());
    let g_half = row_stage(&mut g, Stage::Scale(0.5), vec![gate], f_ty.clone());
    let g_th = row_stage(&mut g, Stage::Act(Act::Tanh), vec![g_half], f_ty.clone());
    let swung = row_stage(&mut g, Stage::Mul, vec![half, g_th], f_ty.clone());
    let lhs = row_stage(&mut g, Stage::Add, vec![half, swung], f_ty.clone());
    let inner = row_stage(&mut g, Stage::Mul, vec![lhs, up_cap], f_ty);
    let down_dims = [dims[0], dims[1], ffn, hidden];
    let down = rotated_matmul(&mut g, inner, ids_in, "down_", down_dims);
    let s_out = add_weight(&mut g, "signs_out", vec![h_d.clone()]);
    let out_ty = f32_ty(vec![row, tk, h_d]);
    let out = row_stage(&mut g, Stage::Mul, vec![down, s_out], out_ty);
    let port = |role, ty| Port { role, ty };
    let inputs = vec![port(Role::Logits, x_ty), port(Role::Tokens, ids_ty)];
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

fn mix_pins() -> Pins {
    let f = named("trellis_mix_pmcgx").unwrap();
    Pins::default()
        .pin("gate_w", f)
        .pin("up_w", f)
        .pin("down_w", f)
}

#[test]
fn rocm_softcap_selection() {
    let dev = Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(mix_pins());
    let g = inkling_moe_graph([128, 8, 2304, 1152], 4.0, 25.0);
    for (m, want_n, want_prep, want_red, want_prefix) in [
        (1u64, 7usize, 0usize, 3usize, "rocm_picked_trellis_sk_t"),
        (2, 7, 0, 2, "rocm_picked_trellis_grp"),
        (4, 5, 0, 0, "rocm_picked_trellis_grp_t"),
        (32, 8, 3, 0, "rocm_picked_pf_t"),
        (256, 8, 3, 0, "rocm_picked_pf_t"),
        (600, 8, 3, 0, "rocm_picked_pf_t"),
        (900, 8, 3, 0, "rocm_picked_pf_t"),
    ] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            names.len(),
            want_n,
            "m={m}: expected {want_n} steps, got {names:?}"
        );
        assert!(
            !names.iter().any(|nm| nm.starts_with("map")),
            "m={m}: unfused map launch in {names:?}"
        );
        let count = |want: &str| names.iter().filter(|&&nm| nm == want).count();
        let found = (count("rocm_picked_prep"), count("rocm_picked_reduce"));
        assert_eq!(
            found,
            (want_prep, want_red),
            "m={m}: expected (prep, reduce) counts, got {names:?}"
        );
        let pick_count = names
            .iter()
            .filter(|nm| nm.starts_with(want_prefix))
            .count();
        assert_eq!(
            pick_count, 3,
            "m={m}: expected 3 {want_prefix}, got {names:?}"
        );
    }
}

fn pack_mix(
    experts: usize,
    k: usize,
    n: usize,
    widths: &[u32],
    rng: &mut Noise,
) -> (Vec<u8>, Tensor) {
    let form = named("trellis_mix_pmcgx").unwrap();
    let (mut bytes, offsets) = trellis::alloc_mixed(k, n, 2, widths);
    for (&off, &bits) in offsets.iter().zip(widths) {
        for b in &mut bytes[off..off + k * n * bits as usize / 8] {
            *b = (rng.word() & 0xFF) as u8;
        }
    }
    let w = Tensor::f32(vec![experts, n, k], form.unpack_all(&bytes));
    (bytes, w)
}

fn check_softcap_parity(cases: &[(u64, f32, f32)]) {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::default().on(platform).pinned(mix_pins());
    let mix_form = named("trellis_mix_pmcgx").unwrap();
    let widths = [2u32, 3, 4, 3, 2, 4, 3, 4];
    let mut rng = Noise(0x50F7_CA99);

    for &(m, gcap, ucap) in cases {
        let [ex, tk, h, f] = [8usize, 4, 256, 256];
        let g = inkling_moe_graph([ex as u64, tk as u64, h as u64, f as u64], gcap, ucap);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            !names.iter().any(|nm| nm.starts_with("map")),
            "m={m} got {names:?}"
        );

        let mut ws = Vec::new();
        let mut packed: Vec<(u32, Option<Weight>)> = Vec::new();
        for (i, w) in g.weights.iter().enumerate() {
            let name = match &w.path[0] {
                PathSeg::Field(s) => s.as_str(),
                _ => "",
            };
            if name.ends_with("_w") {
                let (k_d, n_d) = if name.starts_with("down") {
                    (f, h)
                } else {
                    (h, f)
                };
                let (bytes, wt) = pack_mix(ex, k_d, n_d, &widths, &mut rng);
                ws.push(wt);
                packed.push((i as u32, Some(Weight::Packed(mix_form, bytes))));
            } else {
                let is_sign = name == "signs_out";
                let len = if is_sign { h } else { ex * h };
                let vals: Vec<f32> = (0..len)
                    .map(|_| if rng.word() & 1 == 0 { 1.0 } else { -1.0 })
                    .collect();
                let sh = if is_sign { vec![h] } else { vec![ex, h] };
                ws.push(Tensor::f32(sh, vals));
                packed.push((i as u32, None));
            }
        }
        let ms = m as usize;
        let xv: Vec<f32> = (0..ms * h).map(|_| rng.draw() * 0.5).collect();
        let ids: Vec<u32> = (0..ms * tk)
            .map(|i| ((rng.word() as usize + i) % ex) as u32)
            .collect();
        let inputs = vec![Tensor::f32(vec![ms, h], xv), Tensor::u32(vec![ms, tk], ids)];
        let want = run(&g, &ws, 0, &inputs).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, pw) in &packed {
            if let Some(p) = pw {
                runner.load_weight(*i, p).unwrap();
            } else {
                runner.load(*i, ws[*i as usize].view()).unwrap();
            }
        }
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(cos >= 0.9999, "m={m} gcap={gcap} ucap={ucap}: cos={cos}");
    }
}

#[test]
fn rocm_softcap_decode_parity() {
    check_softcap_parity(&[(1, 4.0, 25.0), (4, 6.5, 15.0), (9, 3.5, 18.0)]);
}

#[test]
fn rocm_softcap_prefill_parity() {
    check_softcap_parity(&[
        (16, 4.0, 25.0),
        (32, 4.0, 25.0),
        (65, 5.0, 20.0),
        (100, 4.5, 22.0),
    ]);
}
