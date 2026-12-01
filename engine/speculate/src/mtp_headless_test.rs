use crate::mtp_draft::{MtpDrafter, MtpJob, draft_mtp, draft_mtp_batch};
use crate::mtp_headless::{
    batch_should_chain, prune_batch_drafts, read_last_ext, verify_tile_rows,
};
use crate::spec_len::{Calibration, CostModel, SpecLen};
use crate::speculate::Drafter;
use tessera_engine::testing::{
    host_settings, loopback_links, open_ranked_target, open_target, two_place,
};
use tessera_engine::{PleConfig, PleRowFormat, PleStore, Recipe, Weight};
use tessera_engine_hooks::{TapsBuf, TapsIn};
use tessera_interp::Tensor;
use tessera_models::{mla, mtp};
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn prune_favors_confident() {
    let spec = SpecLen::adaptive(4, CostModel::mtp_metal())
        .with_levels(&[1, 2, 3, 4])
        .with_conf_prior()
        .with_allow_zero();
    let specs = [spec.clone(), spec];
    let mut out = vec![vec![10, 11, 12, 13], vec![20, 21, 22, 23]];
    let mut lps = vec![
        vec![-0.01, -0.01, -0.01, -0.01],
        vec![-3.0, -3.0, -3.0, -3.0],
    ];
    prune_batch_drafts(&mut out, &mut lps, &specs, true);
    assert!(out[0].len() > out[1].len());
    assert_eq!(out[0].len(), lps[0].len());
    assert_eq!(out[1].len(), lps[1].len());
}

/// Measured costs unlike the static seed: dear chain steps.
const MEASURED: CostModel = CostModel {
    base_ms: 28.0,
    per_row_ms: 4.6,
    draft_round_ms: 4.0,
    draft_each_ms: 12.0,
    commit_ms: 0.5,
};

/// `n` adaptive MTP policies with zero drafts allowed.
fn policies(cost: CostModel, n: usize) -> Vec<SpecLen> {
    let spec = SpecLen::adaptive(7, cost)
        .with_mtp_seeds()
        .with_levels(&[1, 2, 3, 4, 5, 6, 7])
        .with_conf_prior()
        .with_allow_zero();
    vec![spec; n]
}

/// Kept drafts per stream and chained steps the drafter picks.
fn plan(specs: &[SpecLen], lps: &[Vec<f32>]) -> (Vec<usize>, usize) {
    let mut steps = 1;
    while steps < 7 {
        let seen: Vec<Vec<f32>> = lps.iter().map(|l| l[..steps].to_vec()).collect();
        if !batch_should_chain(specs, &seen, steps, true) {
            break;
        }
        steps += 1;
    }
    let mut out: Vec<Vec<u32>> = vec![vec![0; steps]; specs.len()];
    let mut kept: Vec<Vec<f32>> = lps.iter().map(|l| l[..steps].to_vec()).collect();
    prune_batch_drafts(&mut out, &mut kept, specs, true);
    (out.iter().map(Vec::len).collect(), steps)
}

/// Expected tokens per ms of `keep` and `steps` at `cost`.
fn rate(
    spec: &SpecLen,
    lps: &[Vec<f32>],
    (keep, steps): (Vec<usize>, usize),
    cost: CostModel,
) -> f64 {
    let n = keep.len();
    let mut tokens = n as f64;
    for (i, &k) in keep.iter().enumerate() {
        let mut s = 1.0;
        for j in 1..=k {
            s *= spec.cond(j, Some(lps[i][j - 1]));
            tokens += s;
        }
    }
    let drafted: usize = keep.iter().sum();
    let commit = if drafted > 0 {
        cost.commit_ms * n as f64
    } else {
        0.0
    };
    tokens / (cost.verify_ms(verify_tile_rows(n + drafted)) + commit + cost.draft_ms(steps))
}

/// Feeds `fit` rounds of 4 streams timed at `MEASURED`.
fn measure(fit: &mut Calibration, rounds: usize) {
    for round in 0..rounds {
        let rows = [4, 5, 8, 16, 32][round % 5];
        let peeked = if rows > 4 { 4 } else { 0 };
        let ms = MEASURED.verify_ms(rows) + MEASURED.commit_ms * peeked as f64;
        fit.verify(rows, peeked, ms);
        let steps = 1 + round % 7;
        fit.draft(steps, MEASURED.draft_ms(steps));
    }
}

#[test]
fn calibration_fits_measured_costs() {
    let mut fit = Calibration::new(CostModel::mtp());
    measure(&mut fit, 200);
    let got = fit.model();
    for (got, want) in [
        (got.base_ms, MEASURED.base_ms),
        (got.per_row_ms, MEASURED.per_row_ms),
        (got.draft_round_ms, MEASURED.draft_round_ms),
        (got.draft_each_ms, MEASURED.draft_each_ms),
        (got.commit_ms, MEASURED.commit_ms),
    ] {
        assert!(
            (got - want).abs() < 0.15 * want.max(1.0),
            "{got} vs {want}: {:?}",
            fit.model()
        );
    }
}

#[test]
fn drafts_follow_measured_costs() {
    // Two streams the drafter predicts well, two it does not.
    let lps = vec![vec![-0.02; 7], vec![-0.02; 7], vec![-2.5; 7], vec![-2.5; 7]];
    let seeded = plan(&policies(CostModel::mtp(), 4), &lps);
    let mut fit = Calibration::new(CostModel::mtp());
    measure(&mut fit, 100);
    let measured = plan(&policies(fit.model(), 4), &lps);
    let spec = &policies(MEASURED, 1)[0];
    let bare = 4.0 / (MEASURED.verify_ms(4) + MEASURED.draft_ms(1));
    let (seeded_rate, measured_rate) = (
        rate(spec, &lps, seeded.clone(), MEASURED),
        rate(spec, &lps, measured.clone(), MEASURED),
    );
    assert_eq!(measured.0[2..], [0, 0], "{measured:?}");
    assert!(
        measured_rate >= bare,
        "{measured:?}: {measured_rate} < {bare}"
    );
    assert!(
        measured_rate > seeded_rate,
        "{measured:?} at {measured_rate} vs {seeded:?} at {seeded_rate}"
    );
}

/// Verify ms on a device that tiles past 8 rows.
fn tiled_verify(rows: usize) -> f64 {
    let r = verify_tile_rows(rows);
    match r <= 8 {
        true => 28.2 + 2.6 * (r - 1) as f64,
        false => 50.0 + 25.0 * (r / 8).ilog2() as f64,
    }
}

/// Verify and draft ms for rows, peeked streams and steps.
type Device = fn(usize, usize, usize) -> (f64, f64);

/// The static model's shape on a faster device.
fn faster(rows: usize, peeked: usize, steps: usize) -> (f64, f64) {
    let seed = CostModel::mtp();
    let verify = seed.verify_ms(rows) + seed.commit_ms * peeked as f64;
    (0.4 * verify, 0.4 * seed.draft_ms(steps))
}

fn tiled(rows: usize, peeked: usize, steps: usize) -> (f64, f64) {
    let verify = tiled_verify(rows) + 0.3 * peeked as f64;
    (verify, 3.0 + 2.5 * (steps - 1) as f64)
}

/// Tokens per ms of four closed-loop streams on `device`.
fn serve(device: Device, fit: bool) -> f64 {
    let probs = [0.9f64, 0.9, 0.35, 0.35];
    let lps: Vec<Vec<f32>> = probs.iter().map(|p| vec![p.ln() as f32; 7]).collect();
    let mut specs = policies(CostModel::mtp(), 4);
    let mut calibration = Calibration::new(CostModel::mtp());
    let mut noise = Noise(7);
    let mut built = Vec::new();
    let (mut tokens, mut ms) = (0usize, 0.0);
    for _ in 0..600 {
        if fit {
            let cost = calibration.model();
            for s in &mut specs {
                s.cost = cost;
            }
        }
        let (keep, steps) = plan(&specs, &lps);
        let mut drafted = 0;
        for (i, &k) in keep.iter().enumerate() {
            let mut acc = 0;
            while acc < k && f64::from(noise.draw()) * 0.5 + 0.5 < probs[i] {
                acc += 1;
            }
            specs[i].observe(k, acc, Some(&lps[i][..k]));
            tokens += 1 + acc;
            drafted += k;
        }
        let rows = verify_tile_rows(4 + drafted);
        let peeked = if drafted > 0 { 4 } else { 0 };
        // A new row size first builds its plan.
        let bucket = tessera_engine_hooks::row_bucket(4 + drafted);
        let build = if built.contains(&bucket) {
            0.0
        } else {
            built.push(bucket);
            1500.0
        };
        let jitter = 1.0 + 0.08 * f64::from(noise.draw());
        let (verify, draft) = device(rows, peeked, steps);
        let (verify, draft) = (verify * jitter + build, draft * jitter);
        calibration.verify(4 + drafted, peeked, verify);
        calibration.draft(steps, draft);
        ms += verify + draft;
    }
    tokens as f64 / ms
}

#[test]
fn fit_keeps_static_shape() {
    for device in [faster as Device, tiled] {
        let (fixed, fitted) = (serve(device, false), serve(device, true));
        assert!(fitted >= 0.999 * fixed, "{fitted} vs static {fixed}");
    }
}

fn cfg_mla() -> mla::Config {
    let mut c = mla::Config::deepseek_small();
    (
        c.stack.vocab,
        c.stack.max_seqs,
        c.stack.max_context,
        c.stack.ffn,
    ) = (128, 2, 24, 64);
    c.index = Some(mla::Index {
        heads: 2,
        dim: 16,
        keep: 8,
        every: 1,
        rope_interleave: true,
    });
    c.stack.taps = vec![mtp::tap_layer(&c)];
    c
}

fn ws(ts: &[Tensor]) -> Vec<Weight> {
    ts.iter().cloned().map(Weight::Floats).collect()
}

fn setup(
    cfg: &mla::Config,
    seed: u64,
    tag: &str,
) -> (
    Vec<Tensor>,
    Vec<Tensor>,
    Vec<Tensor>,
    Vec<Tensor>,
    PleConfig,
) {
    let (bg, hg) = (
        mla::stepper::<mla::Moe>(cfg),
        mtp::headless_host_embed::<mla::Moe>(&mtp::config(cfg, true)),
    );
    let (bt, ht) = (
        weights(&bg, &mut Noise(seed)),
        weights(&hg, &mut Noise(seed + 1)),
    );
    let mut ft = vec![bt[0].clone()];
    ft.extend(ht.iter().cloned());
    ft.push(bt.last().unwrap().clone());
    let dir = tessera_testkit::scratch(&format!("{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("embed.f32");
    let bytes: Vec<u8> = bt[0]
        .floats()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).unwrap();
    let ple = PleConfig::direct(
        path,
        0,
        PleRowFormat::F32,
        cfg.stack.vocab as usize,
        cfg.stack.hidden as usize,
        64,
    );
    let body = bt[1..].to_vec();
    (bt, body, ft, ht, ple)
}

#[test]
fn mla_draft_parity_tp1() {
    let cfg = cfg_mla();
    let (bg, hg, fg, mg) = (
        mla::stepper::<mla::Moe>(&cfg),
        mla::stepper_host_embed::<mla::Moe>(&cfg),
        mtp::stepper::<mla::Moe>(&mtp::config(&cfg, true)),
        mtp::headless_host_embed::<mla::Moe>(&mtp::config(&cfg, true)),
    );
    let (bt, body, ft, ht, ple) = setup(&cfg, 41, "mtp-tp1");
    let s = host_settings();
    let (mut t_full, mut t_host) = (
        open_target(&bg, &bt, 24, &s),
        open_target(&hg, &body, 24, &s),
    );
    t_host.set_ple(PleStore::open(ple).unwrap());
    let mut dr_full = MtpDrafter::open(fg, 24, &Recipe::default(), &s).unwrap();
    let mut dr_head = MtpDrafter::open(mg, 24, &Recipe::default(), &s).unwrap();
    dr_full.load(&ws(&ft)).unwrap();
    dr_head.load(&ws(&ht)).unwrap();
    let toks = [3u32, 9, 4, 11];
    let mut rng = Noise(55);
    let taps: Vec<f32> = (0..toks.len() * cfg.stack.hidden as usize)
        .map(|_| rng.draw() * 0.2)
        .collect();
    let (wf, wh) = (dr_full.wants(), dr_head.wants());
    let fo = dr_full
        .run_taps(&mut t_full, 0, 0, &toks, TapsIn::Host(&taps), wf, true)
        .unwrap();
    let ho = dr_head
        .run_taps(&mut t_host, 0, 0, &toks, TapsIn::Host(&taps), wh, true)
        .unwrap();
    assert!(
        max_abs_diff(
            &dr_head.read_floats(ho[0]).unwrap(),
            &dr_full.read_floats(fo[1]).unwrap()
        ) < 1e-4
    );
    let ft0 = dr_full.ids(fo[0]).unwrap()[0];
    let (ht0, _, _) =
        read_last_ext(&mut t_host, &dr_head, &ho, toks.len(), false, None, false).unwrap();
    assert_eq!(ht0, ft0);
    let (spec, tb) = (SpecLen::fixed(2), TapsBuf::Host(taps));
    let (fd, _) = draft_mtp(
        &mut t_full,
        &mut dr_full,
        &spec,
        1,
        0,
        &toks,
        &tb,
        None,
        4,
        2,
        None,
    )
    .unwrap();
    let (hd, _) = draft_mtp(
        &mut t_host,
        &mut dr_head,
        &spec,
        1,
        0,
        &toks,
        &tb,
        None,
        4,
        2,
        None,
    )
    .unwrap();
    assert_eq!(hd.len(), 2);
    assert_eq!(hd, fd);
}

fn run_tp2_rank(
    cfg: &mla::Config,
    headless: bool,
    taps: Vec<f32>,
    tag: &str,
    links: (
        Box<dyn tessera_engine::comm::Transport>,
        Box<dyn tessera_engine::comm::Transport>,
    ),
) -> (Vec<f32>, Vec<Vec<u32>>) {
    let s = host_settings();
    let (tg, dg) = if headless {
        (
            mla::stepper_host_embed::<mla::Moe>(cfg),
            mtp::headless_host_embed::<mla::Moe>(&mtp::config(cfg, true)),
        )
    } else {
        (
            mla::stepper::<mla::Moe>(cfg),
            mtp::stepper::<mla::Moe>(&mtp::config(cfg, true)),
        )
    };
    let (bt, body, ft, ht, ple) = setup(cfg, 67, tag);
    let (tw, dw) = if headless { (body, ht) } else { (bt, ft) };
    let [ts, ms] = Drafter::share_transport(links.0);
    let mut t = open_ranked_target(tg, 24, &s, two_place(true), (ts, links.1), &ws(&tw));
    if headless {
        t.set_ple(PleStore::open(ple).unwrap());
    }
    let mut d =
        MtpDrafter::open_ranked(dg, 24, (&Recipe::default(), &s), two_place(true), ms).unwrap();
    d.load(&ws(&dw)).unwrap();
    let w = d.wants();
    let o = d
        .run_taps(
            &mut t,
            0,
            0,
            &[2, 6, 1],
            TapsIn::Host(&taps[..3 * d.hidden()]),
            w,
            true,
        )
        .unwrap();
    let hid = d.read_floats(o[usize::from(!headless)]).unwrap();
    let jobs = [
        MtpJob {
            slot: 0,
            old_start: 3,
            new_start: 6,
            tokens: &[1, 7, 2],
            tap_row_off: 0,
        },
        MtpJob {
            slot: 1,
            old_start: 0,
            new_start: 3,
            tokens: &[4, 5, 3],
            tap_row_off: 3,
        },
    ];
    let res = draft_mtp_batch(&mut t, &mut d, &jobs, &TapsBuf::Host(taps), None, 2).unwrap();
    (hid, res)
}

#[test]
fn mla_draft_parity_tp2() {
    let cfg = cfg_mla();
    let mut rng = Noise(83);
    let taps: Vec<f32> = (0..6 * cfg.stack.hidden as usize)
        .map(|_| rng.draw() * 0.2)
        .collect();
    let run_pair = |headless: bool| {
        let [[s0, s1], [c0, c1]] = loopback_links();
        let (cf, tf) = (cfg.clone(), taps.clone());
        let f = std::thread::spawn(move || {
            run_tp2_rank(&cf, headless, tf, "tp2-f", (Box::new(s1), Box::new(c1)))
        });
        let out = run_tp2_rank(
            &cfg,
            headless,
            taps.clone(),
            "tp2-l",
            (Box::new(s0), Box::new(c0)),
        );
        f.join().unwrap();
        out
    };
    let ((fh, fd), (hh, hd)) = (run_pair(false), run_pair(true));
    assert!(max_abs_diff(&hh, &fh) < 1e-4);
    assert_eq!(hd.len(), 2);
    assert_eq!(hd[0].len(), 2);
    assert_eq!(hd, fd);
}
