use crate::speculate::SharedSum;
use std::cell::RefCell;
use std::rc::Rc;
use tessera_graph::DType;
use tessera_run::{AddNorm, Error as RunError, Sum};

struct StubSum;

impl Sum for StubSum {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }

    fn sum_add_norm(&mut self, _: AddNorm) -> Result<bool, RunError> {
        Ok(true)
    }
}

#[test]
fn sum_add_norm() {
    let inner: Rc<RefCell<Box<dyn Sum>>> = Rc::new(RefCell::new(Box::new(StubSum)));
    let mut shared = SharedSum(inner);
    let args = AddNorm {
        from: 0,
        resid: 0,
        weight: 0,
        out: 0,
        save: None,
        rows: 1,
        width: 16,
        eps: 1e-5,
        wire: DType::Fp8,
        w_bf16: true,
        io_bf16: false,
    };
    assert!(shared.sum_add_norm(args).unwrap());
}

#[test]
fn warm_drafter_plans() {
    use crate::speculate::{Drafter, TapJob};
    use tessera_engine::{Recipe, Settings};
    use tessera_engine_hooks::TapsIn;
    use tessera_lower::Weight;
    use tessera_models::dflash::{self, TargetSpec};
    use tessera_testkit::{Noise, weights};

    let spec = TargetSpec {
        vocab: 16,
        hidden: 16,
        layers: 2,
        tied: true,
    };
    let cfg = dflash::Config::toy(&spec, 4, 0, 4, 32);
    let g = dflash::stepper::<()>(&cfg);
    let w: Vec<_> = weights(&g, &mut Noise(31))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut dr = Drafter::open(g, 32, 4, 0, &Recipe::default(), &Settings::default()).unwrap();
    dr.load(&w).unwrap();
    dr.warm(16).unwrap();
    let warmed = dr.cached_plans();
    let width = dr.tap_width();
    let wants = dr.draft_wants();
    let taps4 = vec![0.1f32; 4 * width];
    let taps12 = vec![0.1f32; 12 * width];
    // Rejected tap launches must not mutate tap_stats.
    assert!(matches!(
        dr.run_taps(0, 1, 2, 0, TapsIn::Host(&[]), wants),
        Err(tessera_engine_hooks::Error::Rows)
    ));
    assert_eq!(dr.tap_stats(), (0, 0));
    dr.run_taps(0, 1, 4, 0, TapsIn::Host(&taps4), wants)
        .unwrap();
    dr.run_taps(0, 1, 12, 0, TapsIn::Host(&taps12), wants)
        .unwrap();
    let jobs: Vec<_> = (0..4u32)
        .map(|slot| TapJob {
            slot,
            anchor: 1,
            start: 4,
            ctx_pos: 0,
            taps: TapsIn::Host(&taps4),
        })
        .collect();
    dr.run_taps_batch(&jobs, wants).unwrap();
    assert_eq!(dr.tap_stats(), (32, 12));
    assert_eq!(dr.cached_plans(), warmed);

    // Non-power-of-two block size warms runtime next-power-of-two buckets.
    let cfg6 = dflash::Config::toy(&spec, 6, 0, 4, 32);
    let g6 = dflash::stepper::<()>(&cfg6);
    let w6: Vec<_> = weights(&g6, &mut Noise(37))
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let mut dr6 = Drafter::open(g6, 32, 6, 0, &Recipe::default(), &Settings::default()).unwrap();
    dr6.load(&w6).unwrap();
    dr6.warm(16).unwrap();
    let warmed6 = dr6.cached_plans();
    let taps8 = vec![0.1f32; 8 * dr6.tap_width()];
    dr6.run_taps(0, 1, 8, 0, TapsIn::Host(&taps8), dr6.draft_wants())
        .unwrap();
    assert_eq!(dr6.cached_plans(), warmed6);
}
