//! Rows of a table at given indices.

use crate::io_name;
use tessera_codegen::kept::{self, Layout};
use tessera_codegen::prelude::*;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::sites;
use tessera_lower::{Arg, Draft, Kernel, Launch, Shape, Source, Step, T, Tree};

tessera_lower::knob_table! {
    kernel "gather";
    vector = 4, knob 1..=4;
}

fn vector_width(tree: &Tree, rows: usize, width: usize) -> u32 {
    let target = tessera_lower::module::Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    match Tune::at(&tree.knobs, target).vector() {
        n @ (2 | 4) if width.is_multiple_of(n) => n as u32,
        _ => 1,
    }
}

/// Gather elements, pairs or quads from a table.
#[kernel]
fn gather(
    #[form(form)] table: Buf<Dyn>,
    ids: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    width: u32,
    table_rows: u32,
    first: u32,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] vector: u32,
) {
    if vector == 4 {
        let width4 = width / 4;
        if gid() >= rows * width4 {
            return;
        }
        let row = ids[(gid() / width4) as u64];
        let mut o = F32x4::zero();
        if row >= first && row - first < table_rows {
            let local = row - first;
            let col = (gid() % width4) * 4;
            let v = table.load4(local as u64 * width as u64 + col as u64);
            o.x = v.x;
            o.y = v.y;
            o.z = v.z;
            o.w = v.w;
        }
        out.store4((gid() * 4) as u64, o);
    } else {
        if gid() >= rows * (width / vector) {
            return;
        }
        let groups = width / vector;
        let col = (gid() % groups) * vector;
        let row = ids[(gid() / groups) as u64];
        for i in (0..vector).unroll(vector) {
            let mut v = 0.0f32;
            if row >= first && row - first < table_rows {
                let local = row - first;
                v = table[local as u64 * width as u64 + (col + i) as u64];
            }
            out[gid() as u64 * vector as u64 + i as u64] = v;
        }
    }
}

/// Gather elements, pairs or quads from a kept table.
#[kernel]
fn kept_gather(
    #[form(form)] table: Buf<Dyn>,
    ids: Buf<U32>,
    #[form(out_form)] mut out: BufMut<Dyn>,
    rows: u32,
    keys: u32,
    feat: u32,
    slots: u32,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
    #[build] vector: u32,
) {
    if vector == 4 {
        let feat4 = feat / 4;
        let per_row = keys * feat4;
        if gid() >= rows * per_row {
            return;
        }
        let r = gid() / per_row;
        let rem = gid() % per_row;
        let pos = rem / feat4;
        let j = (rem % feat4) * 4;
        let slot = ids[r as u64];
        let mut o = F32x4::zero();
        if slot < slots {
            let v = table.load4((kept_row(slot, pos) * feat + j) as u64);
            o.x = v.x;
            o.y = v.y;
            o.z = v.z;
            o.w = v.w;
        }
        out.store4((gid() * 4) as u64, o);
    } else {
        let per_row = keys * (feat / vector);
        if gid() >= rows * per_row {
            return;
        }
        let r = gid() / per_row;
        let rem = gid() % per_row;
        let pos = rem / (feat / vector);
        let j = (rem % (feat / vector)) * vector;
        let slot = ids[r as u64];
        for i in (0..vector).unroll(vector) {
            let mut v = 0.0f32;
            if slot < slots {
                v = table[(kept_row(slot, pos) * feat + j + i) as u64];
            }
            out[gid() as u64 * vector as u64 + i as u64] = v;
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    gather(self.form, self.out_form, self.vector),
    name = self.form.suffixed("gather"),
    threads = self.rows * (self.width / self.vector as usize),
    accepts = gather_accepts,
    emits = gather_emits,
    source = gather_source,
)]
pub struct Gather {
    pub rows: usize,
    pub vector: u32,
    pub width: usize,
    /// Ids outside `[first, first + table_rows)` read zeros.
    pub table_rows: usize,
    pub first: usize,
    /// How the table is stored.
    pub form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn gather_accepts(k: &Gather, input: usize, form: &dyn Stored) -> bool {
    k.form.taken(input, 0, form)
}

fn gather_emits(k: &Gather, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn gather_source(k: &Gather) -> Source {
    let base = match k.vector {
        4 => "gather_x4",
        2 => "gather_x2",
        _ => "gather",
    };
    Source::named(
        gather_ir(k.form, k.out_form, k.vector),
        io_name(base, k.form, k.out_form),
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "kept_gather",
    sizes = [],
    work = self.rows * self.keys * self.feat,
    accepts = kept_accepts,
    emits = kept_emits,
    source = kept_source,
    launches = kept_launches,
    shape = Shape::Line(self.rows * self.keys * (self.feat / self.vector as usize)),
)]
pub struct KeptGather {
    pub rows: usize,
    pub vector: u32,
    pub keys: usize,
    pub feat: usize,
    pub slots: usize,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
}

fn kept_accepts(k: &KeptGather, input: usize, form: &dyn Stored) -> bool {
    k.form.taken(input, 0, form)
}

fn kept_emits(k: &KeptGather, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn kept_source(k: &KeptGather) -> Source {
    let body = kept::attach(kept_gather_ir(k.form, k.out_form, k.vector), k.kept);
    let suffix = match k.vector {
        4 => "_x4",
        2 => "_x2",
        _ => "",
    };
    let kept = k.kept.name();
    let entry = match (k.form.name(), k.out_form.name()) {
        ("f32", "f32") => format!("plan_kept_gather{suffix}_{kept}"),
        (f, "f32") => format!("plan_kept_gather{suffix}_{kept}_{f}"),
        (f, o) => format!("plan_kept_gather{suffix}_{kept}_{f}_{o}"),
    };
    Source::named(body, entry)
}

fn kept_launches(k: &KeptGather, step: &Step) -> Vec<Launch> {
    let sizes = [k.rows, k.keys, k.feat, k.slots].map(Arg::count);
    let kept = k
        .kept
        .values(k.slots, k.context)
        .into_iter()
        .map(|v| Arg::count(v as usize));
    let args = [step.read(0), step.read(1), step.out()]
        .into_iter()
        .chain(step.kept_for(k.kept, true))
        .chain(sizes)
        .chain(kept)
        .collect();
    let shape = k.shape().expect("a line");
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let sites::Gather {
        table,
        ids,
        rows,
        width,
        table_rows,
        form,
        kept,
    } = tree.site(at)?;
    if let Some(kg) = kept {
        let feat = width / kg.keys.max(1);
        let kernel = KeptGather {
            vector: vector_width(tree, rows, feat),
            rows,
            keys: kg.keys,
            feat,
            slots: table_rows,
            context: kg.context,
            kept: kg.layout,
            form,
            out_form: writable(tree.node(at).form),
        };
        return Some(vec![Draft::new(kernel, [table, ids], rows * width)]);
    }
    let first = tree.share(table).and_then(|s| s.first_axis0()).unwrap_or(0);
    let gather = Gather {
        vector: vector_width(tree, rows, width),
        rows,
        width,
        table_rows,
        first,
        form,
        out_form: writable(tree.node(at).form),
    };
    Some(vec![Draft::new(gather, [table, ids], rows * width)])
}

tessera_lower::rule!("gather", propose);
