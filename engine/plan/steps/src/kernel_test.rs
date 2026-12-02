use crate::{Kernel, KernelRef, Launch, Source, Step, load_key};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_codegen::ir::Body;

#[derive(Debug)]
struct KeyedMade(Arc<AtomicUsize>, bool);

impl Kernel for KeyedMade {
    fn name(&self) -> &'static str {
        "keyed_made_test"
    }
    fn source_key(&self) -> Option<u64> {
        Some(load_key(self.1))
    }
    fn source(&self) -> Source {
        self.0.fetch_add(1, Ordering::Relaxed);
        let body = Body {
            entry: if self.1 { "k_b" } else { "k_a" }.into(),
            params: Vec::new(),
            stmts: Vec::new(),
            ret: None,
            helpers: Vec::new(),
            lanes: if self.1 { 64 } else { 32 },
        };
        Source::Made(body)
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

#[test]
fn keyed_made_shares_identity() {
    let calls = Arc::new(AtomicUsize::new(0));
    let k1 = KernelRef::new(KeyedMade(Arc::clone(&calls), false));
    let k2 = KernelRef::new(KeyedMade(Arc::clone(&calls), false));
    let k3 = KernelRef::new(KeyedMade(Arc::clone(&calls), true));
    assert_eq!(k1.identity(), k2.identity());
    assert_eq!(k2.entry(), k1.identity().0);
    assert_ne!(k1.identity(), k3.identity());
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}
