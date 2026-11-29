//! Host-side n-gram embedding tables for layer PLE / Engram inputs.

use crate::Row;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use tessera_graph::{Bf16, E4M3};
use tessera_mem::Tensor;

/// On-disk row encoding for a PLE table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleRowFormat {
    /// Unscaled little-endian BF16 values (`row_dim * 2` bytes/row).
    Bf16,
    /// FP8 E4M3 values (`row_dim` bytes/row) with one global scale.
    Fp8(f32),
    /// Per-row BF16-scaled FP8 E4M3 padded to `stride` bytes.
    Fp8RowScale { stride: usize },
}

impl PleRowFormat {
    fn disk_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { stride } => stride,
        }
    }

    fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { .. } => row_dim + 2,
        }
    }
}

/// Configuration for one on-disk n-gram embedding table.
#[derive(Clone, Debug)]
pub struct PleTable {
    pub path: PathBuf,
    /// Byte offset where table rows begin in `path`.
    pub data_offset: u64,
    pub format: PleRowFormat,
    /// One per n-gram place, the current token first.
    pub multipliers: Vec<i64>,
    /// Per head, its first row. Bigram heads come first.
    pub offsets: Vec<i64>,
    /// Per head, its row count.
    pub vocab_sizes: Vec<i64>,
    /// Optional token-id compression table with `pad_token` fallback.
    pub token_map: Option<Vec<i32>>,
}

impl PleTable {
    pub fn heads(&self) -> usize {
        self.offsets.len()
    }

    fn misfit(&self, row_dim: usize) -> Option<String> {
        let (heads, orders) = (self.heads(), self.multipliers.len().saturating_sub(1));
        if orders == 0 {
            Some(format!("{} multipliers, want 2+", self.multipliers.len()))
        } else if self.vocab_sizes.len() != heads {
            Some(format!(
                "{heads} offsets != {} vocabs",
                self.vocab_sizes.len()
            ))
        } else if heads == 0 || !heads.is_multiple_of(orders) {
            Some(format!("{heads} heads not divisible by {orders}"))
        } else if self.vocab_sizes.iter().any(|v| *v <= 0) {
            Some("a head has no rows".into())
        } else if let PleRowFormat::Fp8RowScale { stride } = self.format
            && stride < row_dim + 2
        {
            Some(format!("stride {stride} < {}", row_dim + 2))
        } else {
            None
        }
    }
}

/// Configuration for on-disk PLE tables concatenated per row.
#[derive(Clone, Debug)]
pub struct PleConfig {
    pub tables: Vec<PleTable>,
    pub pad_token: i32,
    /// When true, tokens at or before `pad_token` read as `pad_token`.
    pub stop_at_eos: bool,
    pub row_dim: usize,
    pub cache_rows: usize,
}

impl PleConfig {
    /// Default cache size per table: 524,288 rows.
    pub const DEFAULT_CACHE_ROWS: usize = 1 << 19;

    /// Single-table config with EOS boundary stopping.
    pub fn single(table: PleTable, pad_token: i32, row_dim: usize, cache_rows: usize) -> Self {
        Self {
            tables: vec![table],
            pad_token,
            stop_at_eos: true,
            row_dim,
            cache_rows,
        }
    }

    pub fn heads(&self) -> usize {
        self.tables.iter().map(PleTable::heads).sum()
    }

    pub fn embed_dim(&self) -> usize {
        self.row_dim * self.heads()
    }

    fn misfit(&self) -> Option<String> {
        if self.tables.is_empty() {
            return Some("PLE requires at least one table".into());
        }
        if self.row_dim == 0 {
            return Some("PLE row_dim must be positive".into());
        }
        self.tables.iter().find_map(|t| t.misfit(self.row_dim))
    }
}

/// Maximum byte span for coalesced disk reads.
const COALESCE_BYTES: u64 = 4096;

struct TableReader {
    file: File,
    cfg: PleTable,
    row_dim: usize,
    disk_bytes: usize,
    cache_bytes: usize,
    tags: Vec<u64>,
    data: Vec<u8>,
    mask: usize,
    read_buf: Vec<u8>,
    misses: Vec<(u64, usize)>,
}

impl TableReader {
    fn open(cfg: PleTable, row_dim: usize, cache_rows: usize) -> io::Result<Self> {
        let file = File::open(&cfg.path)?;
        let cap = cache_rows.max(1).next_power_of_two();
        let disk_bytes = cfg.format.disk_bytes(row_dim);
        let cache_bytes = cfg.format.cache_bytes(row_dim);
        Ok(Self {
            file,
            row_dim,
            disk_bytes,
            cache_bytes,
            tags: vec![u64::MAX; cap],
            data: vec![0u8; cap * cache_bytes],
            mask: cap - 1,
            read_buf: vec![0u8; COALESCE_BYTES.max(disk_bytes as u64) as usize],
            misses: Vec::new(),
            cfg,
        })
    }

    fn compress(&self, raw: i32, pad_token: i32) -> i64 {
        let Some(lut) = &self.cfg.token_map else {
            return i64::from(raw);
        };
        let fallback = usize::try_from(pad_token)
            .ok()
            .and_then(|i| lut.get(i).copied())
            .unwrap_or(0);
        let mapped = usize::try_from(raw)
            .ok()
            .and_then(|i| lut.get(i).copied())
            .unwrap_or(fallback);
        i64::from(mapped)
    }

    fn hash_token(&self, history: &[i32], pad_token: i32, stop_at_eos: bool, ids: &mut [u64]) {
        let m = &self.cfg.multipliers;
        let per = self.cfg.heads() / (m.len() - 1);
        let (mut mix, mut ended) = (0i64, false);
        for (j, &mj) in m.iter().enumerate() {
            let raw = match history.len().checked_sub(j + 1) {
                Some(at) if !ended => history[at],
                _ => pad_token,
            };
            if stop_at_eos {
                ended |= j > 0 && raw == pad_token;
            }
            mix ^= self.compress(raw, pad_token).wrapping_mul(mj);
            let heads = j.saturating_sub(1) * per..j * per;
            let sizes = self.cfg.vocab_sizes[heads.clone()].iter();
            let rows = sizes.zip(&self.cfg.offsets[heads.clone()]);
            for (id, (size, offset)) in ids[heads].iter_mut().zip(rows) {
                *id = (mix.rem_euclid(*size) + offset) as u64;
            }
        }
    }

    fn decode(&self, raw: &[u8], dst: &mut [f32]) {
        let scale = match self.cfg.format {
            PleRowFormat::Bf16 => {
                let (pairs, _) = raw[..self.row_dim * 2].as_chunks::<2>();
                for (o, b) in dst.iter_mut().zip(pairs) {
                    *o = f32::from(Bf16(u16::from_le_bytes(*b)));
                }
                return;
            }
            PleRowFormat::Fp8(s) => s,
            PleRowFormat::Fp8RowScale { .. } => f32::from(Bf16(u16::from_le_bytes([
                raw[self.row_dim],
                raw[self.row_dim + 1],
            ]))),
        };
        for (o, &b) in dst.iter_mut().zip(&raw[..self.row_dim]) {
            *o = f32::from(E4M3(b)) * scale;
        }
    }

    fn slot_index(&self, row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) & self.mask
    }

    fn fetch_batch(&mut self, jobs: &[(u64, usize)], out: &mut [f32]) -> io::Result<()> {
        let dim = self.row_dim;
        self.misses.clear();
        for &(row_id, dst_off) in jobs {
            let idx = self.slot_index(row_id);
            if self.tags[idx] == row_id {
                let off = idx * self.cache_bytes;
                self.decode(
                    &self.data[off..off + self.cache_bytes],
                    &mut out[dst_off..dst_off + dim],
                );
            } else {
                self.misses.push((row_id, dst_off));
            }
        }
        if self.misses.is_empty() {
            return Ok(());
        }
        self.misses.sort_unstable_by_key(|&(row_id, _)| row_id);
        let rb = self.disk_bytes as u64;
        let max_span_rows = (COALESCE_BYTES / rb).max(1);
        let mut i = 0;
        while i < self.misses.len() {
            let r0 = self.misses[i].0;
            let mut j = i + 1;
            while j < self.misses.len() && self.misses[j].0 - r0 < max_span_rows {
                j += 1;
            }
            let r_last = self.misses[j - 1].0;
            let span_bytes = ((r_last - r0 + 1) * rb) as usize;
            let at = self.cfg.data_offset + r0 * rb;
            self.file
                .read_exact_at(&mut self.read_buf[..span_bytes], at)?;
            let mut prev_cached = u64::MAX;
            for k in i..j {
                let (row_id, dst_off) = self.misses[k];
                let rel = ((row_id - r0) * rb) as usize;
                let src = &self.read_buf[rel..rel + self.cache_bytes];
                self.decode(src, &mut out[dst_off..dst_off + dim]);
                if row_id != prev_cached {
                    let idx = self.slot_index(row_id);
                    let off = idx * self.cache_bytes;
                    self.data[off..off + self.cache_bytes].copy_from_slice(src);
                    self.tags[idx] = row_id;
                    prev_cached = row_id;
                }
            }
            i = j;
        }
        Ok(())
    }
}

/// Direct-mapped host cache and reader for PLE tables.
pub struct PleStore {
    tables: Vec<TableReader>,
    pad_token: i32,
    stop_at_eos: bool,
    row_dim: usize,
    embed_dim: usize,
    tokens: Vec<Vec<i32>>,
    prev_pos: Vec<u32>,
    last_row: Vec<Vec<f32>>,
    jobs: Vec<Vec<(u64, usize)>>,
}

impl PleStore {
    pub fn open(cfg: PleConfig) -> io::Result<Self> {
        if let Some(why) = cfg.misfit() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        }
        let embed_dim = cfg.embed_dim();
        let n_tables = cfg.tables.len();
        let mut tables = Vec::with_capacity(n_tables);
        for table in cfg.tables {
            tables.push(TableReader::open(table, cfg.row_dim, cfg.cache_rows)?);
        }
        Ok(Self {
            tables,
            pad_token: cfg.pad_token,
            stop_at_eos: cfg.stop_at_eos,
            row_dim: cfg.row_dim,
            embed_dim,
            tokens: Vec::new(),
            prev_pos: Vec::new(),
            last_row: Vec::new(),
            jobs: vec![Vec::new(); n_tables],
        })
    }

    /// Each head's row id for the last token of `history`.
    pub fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        let mut off = 0;
        for table in &self.tables {
            let h = table.cfg.heads();
            table.hash_token(
                history,
                self.pad_token,
                self.stop_at_eos,
                &mut ids[off..off + h],
            );
            off += h;
        }
    }

    fn ensure_slot(&mut self, slot: usize) {
        if slot < self.tokens.len() {
            return;
        }
        let n = slot + 1;
        let width = self.embed_dim;
        self.tokens.resize_with(n, Vec::new);
        self.prev_pos.resize(n, u32::MAX);
        self.last_row.resize_with(n, || vec![0.0; width]);
    }

    /// Seeds `slot`'s token history with an adopted cached `prefix`.
    pub fn seed(&mut self, slot: u32, prefix: &[u32]) {
        let s = slot as usize;
        self.ensure_slot(s);
        self.tokens[s].clear();
        self.tokens[s].extend(prefix.iter().map(|&t| t as i32));
        self.prev_pos[s] = u32::MAX;
    }

    /// Fills `[filled, embed_dim]` embeddings for `rows`, padding tail.
    pub fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        let dim = self.row_dim;
        let mut out = vec![0.0f32; filled * width];
        let mut ids = vec![0u64; self.tables.iter().map(|t| t.cfg.heads()).sum()];
        for q in &mut self.jobs {
            q.clear();
        }
        // Repeats count only within one launch.
        self.prev_pos.fill(u32::MAX);
        let mut repeat_of: Vec<Option<usize>> = vec![None; rows.len()];
        let mut last_idx_for_slot: Vec<Option<usize>> = vec![None; self.tokens.len()];

        for (r, row) in rows.iter().enumerate() {
            let s = row.slot as usize;
            self.ensure_slot(s);
            if last_idx_for_slot.len() <= s {
                last_idx_for_slot.resize(s + 1, None);
            }
            let pos = row.position as usize;
            let tok = row.token as i32;
            if row.position == self.prev_pos[s] && self.tokens[s].get(pos).copied() == Some(tok) {
                repeat_of[r] = last_idx_for_slot[s];
                continue;
            }
            if pos == 0 {
                self.tokens[s].clear();
            }
            if self.tokens[s].len() <= pos {
                self.tokens[s].resize(pos + 1, self.pad_token);
            }
            self.tokens[s][pos] = tok;
            let mut h_off = 0;
            for (ti, table) in self.tables.iter().enumerate() {
                let heads = table.cfg.heads();
                table.hash_token(
                    &self.tokens[s][..=pos],
                    self.pad_token,
                    self.stop_at_eos,
                    &mut ids[h_off..h_off + heads],
                );
                let base = r * width + h_off * dim;
                for (h, &id) in ids[h_off..h_off + heads].iter().enumerate() {
                    self.jobs[ti].push((id, base + h * dim));
                }
                h_off += heads;
            }
            self.prev_pos[s] = row.position;
            last_idx_for_slot[s] = Some(r);
        }

        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.fetch_batch(jobs, &mut out)?;
        }

        for (r, row) in rows.iter().enumerate() {
            let s = row.slot as usize;
            let dst_off = r * width;
            if let Some(src_r) = repeat_of[r] {
                let src_off = src_r * width;
                out.copy_within(src_off..src_off + width, dst_off);
            } else {
                self.last_row[s].copy_from_slice(&out[dst_off..dst_off + width]);
            }
        }

        if let Some(last) = rows.len().checked_sub(1) {
            let last_off = last * width;
            for r in rows.len()..filled {
                out.copy_within(last_off..last_off + width, r * width);
            }
        }
        Ok(Tensor::f32(vec![filled, width], out))
    }
}
