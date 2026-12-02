use crate::kernels::{Kernels, Pending};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_gpukit::backend::Backend;
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::{Kernel, KernelRef, Launch, Shape, Slot, Source, Step};

#[derive(Debug)]
struct RowKeyedMade {
    rows: usize,
    sources: Arc<AtomicUsize>,
    launches: Arc<AtomicUsize>,
}

impl Kernel for RowKeyedMade {
    fn name(&self) -> &'static str {
        "row_keyed_made_test"
    }
    fn source_key(&self) -> Option<u64> {
        Some(42)
    }
    fn shape(&self) -> Option<Shape> {
        Some(Shape::Grid {
            across: self.rows,
            down: 1,
            threads: 128,
        })
    }
    fn source(&self) -> Source {
        self.sources.fetch_add(1, Ordering::Relaxed);
        Map::plain(vec![MapStage::Add]).source()
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        self.launches.fetch_add(1, Ordering::Relaxed);
        Vec::new()
    }
}

#[test]
fn warm_kernels_skip_source() {
    let (sources, launches) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let slot = Slot::floats(0, 16);
    let mk_step = |rows| Step {
        zone: 0,
        reads: vec![slot],
        write: slot,
        also: Vec::new(),
        covers: Vec::new(),
        kernel: KernelRef::new(RowKeyedMade {
            rows,
            sources: Arc::clone(&sources),
            launches: Arc::clone(&launches),
        }),
        rule: "test",
        site: None,
        lane: 0,
        table: None,
        index_table: None,
    };

    let mut cache = Kernels::<usize>::default();
    let s1 = mk_step(2);
    for job in cache.pending(std::slice::from_ref(&s1), Backend::Cuda, |_| false) {
        if let Pending::Made { at, .. } = job {
            for key in at {
                cache.adopt(key, 7);
            }
        }
    }
    let g1 = cache
        .get(
            &s1,
            Backend::Cuda,
            |_, _, _| unreachable!(),
            |_, _| unreachable!(),
        )
        .unwrap();
    assert_eq!(g1.kernel, 7);

    // Different rows and new KernelRef skip source() and launches().
    let before_src = sources.load(Ordering::Relaxed);
    let s2 = mk_step(8);
    assert!(
        cache
            .pending(std::slice::from_ref(&s2), Backend::Cuda, |_| false)
            .is_empty()
    );
    let g2 = cache
        .get(
            &s2,
            Backend::Cuda,
            |_, _, _| unreachable!(),
            |_, _| unreachable!(),
        )
        .unwrap();
    assert_eq!((g2.kernel, g2.id), (g1.kernel, g1.id));
    assert_eq!(sources.load(Ordering::Relaxed), before_src);
    assert_eq!(launches.load(Ordering::Relaxed), 0);
}
