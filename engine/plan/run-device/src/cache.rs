//! Bounded least-recently-used map for cached plans and graphs.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::OnceLock;
use tessera_gpukit::device::KernelAttrs;
use tessera_graph::DimName;
use tessera_lower::{Launch as Call, Plan};

/// Most inactive plans kept ready for instant switching.
pub(crate) const MAX_PLANS: usize = 128;

/// Most `(plan, bound)` graph sets kept alive at once.
pub(crate) const MAX_GRAPHS: usize = 256;

/// Plan id and bound dims sharing one graph set.
pub(crate) type GraphKey = (u64, Vec<(DimName, u32)>);

/// Recorded step ranges for one binding and its addresses.
pub(crate) struct GraphSet<G> {
    pub(crate) ptrs: Vec<u64>,
    pub(crate) ranges: HashMap<(usize, usize, bool), G>,
}

/// Inserts `graph` into `graphs`, returning any evicted graph map.
pub(crate) fn store_graph<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    key: GraphKey,
    range: (usize, usize, bool),
    ptrs: &[u64],
    graph: G,
) -> Option<HashMap<(usize, usize, bool), G>> {
    match graphs.get_mut(&key) {
        Some(set) => {
            let stale = (set.ptrs != ptrs).then(|| {
                set.ptrs = ptrs.to_vec();
                std::mem::take(&mut set.ranges)
            });
            set.ranges.insert(range, graph);
            stale
        }
        None => {
            let set = GraphSet {
                ptrs: ptrs.to_vec(),
                ranges: HashMap::from([(range, graph)]),
            };
            graphs.insert(key, set).map(|old| old.ranges)
        }
    }
}

/// Compiled kernel and dispatch tables for one inactive plan.
pub(crate) struct Prepared<K> {
    pub(crate) plan: Plan,
    pub(crate) launches: Vec<OnceLock<Vec<Call>>>,
    pub(crate) kernels: Vec<K>,
    pub(crate) planned: Vec<K>,
    pub(crate) entries: Vec<(String, usize)>,
    pub(crate) uses: Vec<usize>,
    pub(crate) waits: Vec<bool>,
    pub(crate) resident: Vec<bool>,
    pub(crate) planned_marked: Vec<bool>,
    pub(crate) step_marked: Vec<bool>,
    /// The runner's `swaps` when `kernels` and `attrs` were current.
    pub(crate) swaps: u64,
    pub(crate) attrs: Vec<Option<KernelAttrs>>,
    pub(crate) range_dims: HashMap<(usize, usize), Vec<DimName>>,
    pub(crate) bound: Vec<usize>,
    pub(crate) ptrs: Vec<u64>,
    pub(crate) bound_gen: Option<u64>,
    pub(crate) beside: u64,
}

/// Bounded map evicting the least recently used entry.
pub(crate) struct Lru<K, V> {
    cap: usize,
    entries: HashMap<K, V>,
    order: VecDeque<K>,
}

impl<K: Eq + Hash + Clone, V> Lru<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key)
    }

    pub(crate) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.entries.contains_key(key) {
            self.touch(key);
        }
        self.entries.get_mut(key)
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let value = self.entries.remove(key)?;
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        Some(value)
    }

    /// Inserts `value`, returning any evicted entry.
    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<V> {
        let evicted = if !self.entries.contains_key(&key) && self.entries.len() >= self.cap {
            self.order
                .pop_front()
                .and_then(|old| self.entries.remove(&old))
        } else {
            None
        };
        self.touch(&key);
        self.entries.insert(key, value);
        evicted
    }

    /// Removes entries matching `drop_when` and returns them.
    pub(crate) fn drain_if(&mut self, mut drop_when: impl FnMut(&V) -> bool) -> Vec<V> {
        let mut dropped = Vec::new();
        let mut kept = VecDeque::with_capacity(self.order.len());
        for key in std::mem::take(&mut self.order) {
            if self.entries.get(&key).is_some_and(&mut drop_when) {
                if let Some(value) = self.entries.remove(&key) {
                    dropped.push(value);
                }
            } else {
                kept.push_back(key);
            }
        }
        self.order = kept;
        dropped
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn touch(&mut self, key: &K) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
    }
}
