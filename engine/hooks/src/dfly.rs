//! Hy4-flash DFly2 graph preparation and step tensor packing.

use crate::{Error, Place, TapsIn, context_bucket, row_bucket};
use tessera_graph::DimName::{Context, Hidden, Rows, Seqs};
use tessera_graph::{DimName, Graph};
use tessera_interp::Tensor;
use tessera_lower::Recipe;
use tessera_models::hy4::dfly;

const BLOCK_DIM: DimName = DimName::named("Block");
const CTX_KV_DIM: DimName = DimName::named("CtxKv");

/// Validated DFly2 graph dimensions extracted at open time.
pub struct DflyDims {
    pub draft_k: usize,
    pub kv_width: usize,
    pub hidden: usize,
}

/// One device-to-device slice copy for a DFly2 tap input.
#[derive(Clone, Copy)]
pub struct DflyCopy {
    pub input: usize,
    pub src: u64,
    pub dst_row: usize,
    pub rows: usize,
    pub pad_to: usize,
    pub width: usize,
}

/// Prepared DFly2 step feeds, copies, and dim sizes.
pub struct DflyStep {
    pub feeds: [Option<Tensor>; 9],
    pub copies: Vec<DflyCopy>,
    pub sizes: [(DimName, u64); 3],
}

/// Step arguments for packing one DFly2 launch.
pub struct DflyArgs<'a> {
    pub slot: u32,
    pub slots: usize,
    pub context: usize,
    pub draft_k: usize,
    pub mask_token: u32,
    pub kv_width: usize,
    pub hidden: usize,
    pub ctx_start: u32,
    pub ctx_len: usize,
    pub taps: TapsIn<'a>,
    pub anchor_row: usize,
    pub anchor_pos: u32,
    pub mrope_delta: i32,
    pub bonus_tok: u32,
}

/// Shards (when placed) and validates DFly2 stepper dimensions.
pub fn prepare_graph(
    graph: Graph,
    context: usize,
    recipe: &Recipe,
    place: Option<&Place>,
) -> Result<(Graph, DflyDims), Error> {
    if context < 2 {
        return Err(Error::Rows);
    }
    let graph = match place {
        Some(place) => {
            let shares = recipe.pins.shares(&graph);
            let sharded = dfly::shard(&graph, &place.parts, &shares, place.moe)?;
            place.log_whole(&graph, "dfly ", &sharded.whole);
            place.resolve(sharded.graph, &recipe.sums)
        }
        None => graph,
    };
    let dim = |name| {
        graph
            .dims
            .iter()
            .find(|d| d.name == name)
            .map_or(0, |d| d.size.max() as usize)
    };
    let block = dim(BLOCK_DIM);
    let kv_width = dim(CTX_KV_DIM);
    let hidden = dim(Hidden);
    if block < 2 || kv_width == 0 || hidden == 0 {
        return Err(Error::Rows);
    }
    let dims = DflyDims {
        draft_k: block - 1,
        kv_width,
        hidden,
    };
    Ok((graph, dims))
}

/// Packs feeds, copies, and sizes for one DFly2 step.
pub fn pack_step(a: DflyArgs<'_>) -> Result<DflyStep, Error> {
    if a.ctx_len == 0 || a.anchor_row >= a.ctx_len {
        return Err(Error::Rows);
    }
    let block = a.draft_k + 1;
    let filled = row_bucket(a.ctx_len).min(a.context);
    let max_pos = (a.ctx_start as usize + a.ctx_len)
        .max(a.anchor_pos as usize + block)
        .min(a.context);

    let mut block_tokens = Vec::with_capacity(block);
    let mut block_pos = Vec::with_capacity(block);
    let mut rope_pos = Vec::with_capacity(block);
    let mut slot0_mask = vec![0.0f32; block];
    slot0_mask[0] = 1.0;
    for i in 0..block {
        block_tokens.push(if i == 0 { a.bonus_tok } else { a.mask_token });
        let p = ((a.anchor_pos as usize + i).min(a.context - 1)) as u32;
        block_pos.push(p);
        rope_pos.push((p as i32 + a.mrope_delta).max(0) as u32);
    }
    let block_slots = vec![a.slot; block];

    let mut kv_pos = Vec::with_capacity(filled + block);
    for i in 0..a.ctx_len {
        kv_pos.push(a.ctx_start + i as u32);
    }
    kv_pos.resize(filled, a.ctx_start + a.ctx_len as u32 - 1);
    kv_pos.extend_from_slice(&block_pos);
    let kv_slots = vec![a.slot; filled + block];

    let mut copies = Vec::new();
    let (ctx_kv_t, target_hid_t) = match a.taps {
        TapsIn::Device { addr, rows, stride } => {
            let packed = a.kv_width + a.hidden;
            let stride = if stride == 0 { packed } else { stride };
            if rows < a.ctx_len || stride < packed {
                return Err(Error::Rows);
            }
            for r in 0..a.ctx_len {
                copies.push(DflyCopy {
                    input: 4,
                    src: addr + (r * stride * 4) as u64,
                    dst_row: r,
                    rows: 1,
                    pad_to: if r + 1 == a.ctx_len { filled } else { 0 },
                    width: a.kv_width,
                });
            }
            copies.push(DflyCopy {
                input: 5,
                src: addr + ((a.anchor_row * stride + a.kv_width) * 4) as u64,
                dst_row: 0,
                rows: 1,
                pad_to: 1,
                width: a.hidden,
            });
            (None, None)
        }
        TapsIn::Host(buf) => {
            let stride = a.kv_width + a.hidden;
            if buf.len() < a.ctx_len * stride {
                return Err(Error::Rows);
            }
            let mut kv_buf = Vec::with_capacity(filled * a.kv_width);
            for r in 0..a.ctx_len {
                let lo = r * stride;
                kv_buf.extend_from_slice(&buf[lo..lo + a.kv_width]);
            }
            let last_lo = (a.ctx_len - 1) * stride;
            for _ in a.ctx_len..filled {
                kv_buf.extend_from_slice(&buf[last_lo..last_lo + a.kv_width]);
            }
            let h_lo = a.anchor_row * stride + a.kv_width;
            let h_buf = buf[h_lo..h_lo + a.hidden].to_vec();
            (
                Some(Tensor::f32(vec![filled, a.kv_width], kv_buf)),
                Some(Tensor::f32(vec![1, a.hidden], h_buf)),
            )
        }
    };

    let feeds = [
        Some(Tensor::u32(vec![block], block_tokens)),
        Some(Tensor::u32(vec![block], block_pos)),
        Some(Tensor::u32(vec![block], rope_pos)),
        Some(Tensor::u32(vec![block], block_slots)),
        ctx_kv_t,
        target_hid_t,
        Some(Tensor::u32(vec![filled + block], kv_pos)),
        Some(Tensor::u32(vec![filled + block], kv_slots)),
        Some(Tensor::f32(vec![block, 1], slot0_mask)),
    ];
    let sizes = [
        (Seqs, a.slots as u64),
        (Rows, filled as u64),
        (Context, context_bucket(max_pos, a.context)),
    ];
    Ok(DflyStep {
        feeds,
        copies,
        sizes,
    })
}
