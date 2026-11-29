//! Native ROCm wave32 Gated DeltaNet ragged recurrence rule.

use std::sync::OnceLock;
use tessera_device::{Backend, ROCM_LACKS, f32_only, flatten_for, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Tree, sites,
};

const KERNEL: &str = include_str!("rocm_delta.cu");
const THREADS: usize = 128;

pub fn rocm_delta_source() -> &'static str {
    static ROCM: OnceLock<&'static str> = OnceLock::new();
    ROCM.get_or_init(|| flatten_for(Backend::Rocm, "rocm_delta.kernel", KERNEL))
}

fn delta_accepts(_: &RocmDeltaRows, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn rdl_smem(k: &RocmDeltaRows) -> usize {
    let rows = if k.dec_f4 { 16 } else { 8 };
    4 * (2 * rows * k.site.key_width + 64)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.25,
    accepts = delta_accepts,
    emits = f32_only,
    needs = delta_needs(self),
    order = Order::PerConfig,
    source = Source::rocm(rocm_delta_source(), self.entry),
    launches = delta_launches,
    commit = delta_commit,
)]
struct RocmDeltaRows {
    site: sites::Delta,
    keeping: Keeping,
    entry: &'static str,
    dec_f4: bool,
}

fn delta_needs(k: &RocmDeltaRows) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: rdl_smem(k),
        group_threads: THREADS,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn delta_launches(k: &RocmDeltaRows, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let cols = if k.dec_f4 { 64 } else { 32 };
    let across = d.seqs * d.heads * d.width.div_ceil(cols);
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
        k.keeping.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(k.keeping.rows(d.rows)),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads: THREADS,
        },
    }]
}

fn delta_commit(k: &RocmDeltaRows) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaRows { keeping, ..*k })
}

fn propose_rocm_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    let (idx, [slots, positions]) = site.state?;
    let all_f32 = tree.node(at).form.name() == "f32"
        && site
            .reads
            .iter()
            .all(|&r| tree.node(r).form.name() == "f32");
    if !all_f32 || site.width == 0 || !site.width.is_multiple_of(8) || site.kv_heads == 0 {
        return None;
    }
    let (entry, dec_f4) = match site.key_width {
        128 if site.rows.most() <= 16 && site.width.is_multiple_of(16) => {
            ("rocm_delta_dec_128", true)
        }
        128 => ("rocm_delta_128", false),
        64 => ("rocm_delta_64", false),
        _ => return None,
    };
    let reads = [
        Read::Node(site.reads[0]),
        Read::Node(site.reads[1]),
        Read::Node(site.reads[2]),
        Read::Node(site.reads[3]),
        Read::Node(site.reads[4]),
        Read::Node(slots),
        Read::Node(positions),
        Read::Kept(idx),
    ];
    let kernel = RocmDeltaRows {
        site,
        keeping: Keeping::of(tree),
        entry,
        dec_f4,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

rocm_rule!("rocm_delta", propose_rocm_delta);
