//! A 3x3 convolution: gathered neighbours and a matmul, fused.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::sites::Near;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Shape, Step, T, Term, Tree};

/// Pixels a 3x3 kernel reads.
const TAPS: u32 = 9;

/// One thread per output channel. Missing pixels read zero.
#[kernel]
fn neighbours(
    x: Buf<F32>,
    ids: Buf<U32>,
    w: Buf<F32>,
    mut out: BufMut<F32>,
    len: u32,
    pixels: u32,
    cin: u32,
    cout: u32,
) {
    if gid() >= len {
        return;
    }
    let co = gid() % cout;
    let row = gid() / cout;
    let p = row % pixels;
    let first = (row - p) * cin;
    let mut sum = 0.0f32;
    for t in 0..TAPS {
        let id = ids[(p * TAPS + t) as u64];
        if id < pixels {
            let at = first + id * cin;
            let wat = (co * TAPS + t) * cin;
            for c in 0..cin {
                sum += x[(at + c) as u64] * w[(wat + c) as u64];
            }
        }
    }
    out[gid() as u64] = sum;
}

/// `[Seqs, pixels, cin]` through `TAPS` neighbours to `cout` channels.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    neighbours,
    threads = self.len,
    work = self.len * TAPS as usize * self.cin,
    // Each output reads its neighbours and its weights afresh.
    load = Some(Load {
        threads: self.len,
        group: 256,
        trips: (TAPS as usize * self.cin) as f64,
        trip: body.trip(),
        reads: vec![4.0 * (self.len * TAPS as usize * self.cin) as f64; 2],
        written: 4.0 * len as f64,
        flight: 4.0,
        ..Load::default()
    }),
    load_key = tessera_lower::load_key((self.len, self.pixels, self.cin, self.cout)),
)]
pub(crate) struct Neighbours {
    pub len: usize,
    pub pixels: usize,
    pub cin: usize,
    pub cout: usize,
}

/// Matmuls of each pixel's 3x3 neighbours, gathered by id.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (flat, w) = (node.args[0], node.args[1]);
    let near: Near = tree.site(flat)?;
    let plain = tree.node(w).form.dtype().is_float();
    if !(near.taps == TAPS as usize && plain) {
        return None;
    }
    let len = tree.elements(at);
    let cout = len * near.cin / tree.elements(near.src);
    let k = Neighbours {
        len,
        pixels: near.pixels,
        cin: near.cin,
        cout,
    };
    Some(vec![Draft::new(k, [near.src, near.ids, w], len)])
}

tessera_lower::rule!("neighbours", propose);

tessera_lower::kernel_base! {
    abstract {
        name: &'static str,
        // The text's code for a form, with fp8 or without.
        code: fn(&dyn Stored, bool) -> Option<usize>,
        // Entries: channels in whole tiles, then any count.
        entries: [&'static str; 2],
    }
    concrete {
        taps: NB_TAPS = TAPS as usize;
        // Rows, columns and depth of one tile step.
        tile: NB_TILE = 32;
        // The row pitch of both operand tiles.
        pitch: NB_PITCH = 36;
    }
}

/// Launch shapes and loads read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["taps", "tile", "pitch"]
}

/// Four lane groups load and multiply one tile.
const THREADS: usize = 128;

/// Tiled 3x3 convolution in one backend's file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.name,
    order = Order::PerConfig,
    sizes = [self.rows, self.pixels, self.cin, self.cout],
    work = self.rows * self.cout * TAPS as usize * self.cin,
    needs = self.port.module.needs(self.group_bytes(), THREADS),
    accepts = ported_accepts,
    emits = ported_emits,
    source = self.port.source(self.tune, self.entry()),
    launches = ported_launches,
    load = ported_load,
    unproven,
)]
struct Ported {
    port: &'static Port,
    tune: Tune,
    rows: usize,
    pixels: usize,
    cin: usize,
    cout: usize,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl Ported {
    fn tile(&self) -> usize {
        self.tune.tile()
    }

    /// Two operand tiles of floats.
    fn group_bytes(&self) -> usize {
        2 * self.tile() * self.tune.pitch() * 4
    }

    fn entry(&self) -> &'static str {
        let whole = self.cin.is_multiple_of(self.tile());
        self.port.entries[usize::from(!whole)]
    }

    /// Groups across the channels and down the rows.
    fn grid(&self) -> (usize, usize) {
        let tile = self.tile();
        (self.cout.div_ceil(tile), self.rows.div_ceil(tile))
    }
}

fn ported_accepts(k: &Ported, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == k.x_form.name()
    } else if input == 2 {
        form.name() == k.w_form.name()
    } else {
        !form.narrow()
    }
}

fn ported_emits(k: &Ported, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn ported_load(k: &Ported, _: usize) -> Option<Load> {
    let (across, down) = k.grid();
    let k_total = TAPS as usize * k.cin;
    let x_bytes = k.x_form.bytes(k.rows * k.cin) as f64;
    let w_bytes = k.w_form.bytes(k.cout * k_total) as f64;
    let out_bytes = k.out_form.bytes(k.rows * k.cout) as f64;
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: k_total.div_ceil(k.tile()) as f64,
        reads: vec![x_bytes, w_bytes],
        written: out_bytes,
        flight: 512.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

fn ported_launches(k: &Ported, step: &Step) -> Vec<Launch> {
    let code = k.port.code;
    let x_fmt = code(k.x_form, false).expect("verified x_form");
    let w_fmt = code(k.w_form, true).expect("verified w_form");
    let o_fmt = code(k.out_form, false).expect("verified out_form");
    let flags = x_fmt | (w_fmt << 2) | (o_fmt << 4);
    let (across, down) = k.grid();
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.pixels),
        Arg::count(k.cin),
        Arg::count(k.cout),
        Arg::count(flags),
    ];
    vec![Launch { args, shape }]
}

/// Drafts `port`'s tiled convolution at `at`.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (flat, w) = (node.args[0], node.args[1]);
    let near: Near = tree.site(flat)?;
    if near.taps != TAPS as usize || near.cin == 0 || near.pixels == 0 {
        return None;
    }
    let x_form = plain(tree.node(near.src).form);
    let w_form = plain(tree.node(w).form);
    let out_form = writable(node.form);
    (port.code)(x_form, false)?;
    (port.code)(w_form, true)?;
    (port.code)(out_form, false)?;
    let len = tree.elements(at);
    let rows = tree.elements(near.src) / near.cin;
    let cout = len / rows.max(1);
    if rows == 0 || cout == 0 {
        return None;
    }
    let target = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    let k = Ported {
        port,
        tune: port.tune(&tree.knobs, &target),
        rows,
        pixels: near.pixels,
        cin: near.cin,
        cout,
        x_form,
        w_form,
        out_form,
    };
    Some(Ok(vec![Draft::new(k, [near.src, near.ids, w], len)]))
}
