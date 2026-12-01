//! Host-side n-gram embedding tables for layer PLE / Engram inputs.

use crate::Row;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_graph::{Bf16, E4M3};
use tessera_mem::Tensor;

/// On-disk row encoding for a PLE table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PleRowFormat {
    /// Unscaled little-endian F32 values (`row_dim * 4` bytes/row).
    F32,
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
            Self::F32 => row_dim * 4,
            Self::Bf16 => row_dim * 2,
            Self::Fp8(_) => row_dim,
            Self::Fp8RowScale { stride } => stride,
        }
    }

    fn cache_bytes(self, row_dim: usize) -> usize {
        match self {
            Self::F32 => row_dim * 4,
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
        let heads = self.heads();
        if self.vocab_sizes.len() != heads {
            return Some(format!(
                "{heads} offsets but {} vocab sizes",
                self.vocab_sizes.len()
            ));
        }
        if self.multipliers.is_empty() {
            if heads != 1 {
                return Some(format!("direct table requires 1 head, got {heads}"));
            }
        } else {
            let orders = self.multipliers.len().saturating_sub(1);
            if orders == 0 {
                return Some(format!(
                    "{} multipliers, want 2 or more",
                    self.multipliers.len()
                ));
            }
            if heads == 0 || !heads.is_multiple_of(orders) {
                return Some(format!(
                    "{heads} heads do not split over {orders} n-gram orders"
                ));
            }
        }
        if self.vocab_sizes.iter().any(|v| *v <= 0) {
            return Some("a head has no rows".into());
        }
        if let PleRowFormat::Fp8RowScale { stride } = self.format
            && stride < row_dim + 2
        {
            return Some(format!(
                "row stride {stride} smaller than row_dim + 2 ({})",
                row_dim + 2
            ));
        }
        None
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

    /// Direct token embedding table indexed by token id.
    pub fn direct(
        path: PathBuf,
        data_offset: u64,
        format: PleRowFormat,
        vocab: usize,
        row_dim: usize,
        cache_rows: usize,
    ) -> Self {
        Self {
            tables: vec![PleTable {
                path,
                data_offset,
                format,
                multipliers: Vec::new(),
                offsets: vec![0],
                vocab_sizes: vec![vocab as i64],
                token_map: None,
            }],
            pad_token: 0,
            stop_at_eos: false,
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
        for t in &self.tables {
            if let Some(why) = t.misfit(self.row_dim) {
                return Some(why);
            }
        }
        None
    }
}

/// Maximum byte span for coalesced disk reads.
const COALESCE_BYTES: u64 = 4096;

struct Span {
    at: u64,
    bytes: usize,
    start: usize,
    end: usize,
}

fn read_spans(file: &File, spans: &[Span], buf: &mut [u8]) -> io::Result<()> {
    // 64 preads saturate NVMe queue depth on random reads.
    let threads = 64usize.min(spans.len());
    if threads <= 1 {
        let mut off = 0;
        for s in spans {
            file.read_exact_at(&mut buf[off..off + s.bytes], s.at)?;
            off += s.bytes;
        }
        return Ok(());
    }
    let per = spans.len().div_ceil(threads);
    let mut slices: Vec<(&[Span], &mut [u8])> = Vec::with_capacity(threads);
    let mut rest = buf;
    for chunk in spans.chunks(per) {
        let len: usize = chunk.iter().map(|s| s.bytes).sum();
        let (head, tail) = rest.split_at_mut(len);
        slices.push((chunk, head));
        rest = tail;
    }
    let mut err: Option<io::Error> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(slices.len());
        for (chunk, dst) in slices {
            handles.push(scope.spawn(move || -> io::Result<()> {
                let mut off = 0;
                for s in chunk {
                    file.read_exact_at(&mut dst[off..off + s.bytes], s.at)?;
                    off += s.bytes;
                }
                Ok(())
            }));
        }
        for h in handles {
            if let Err(e) = h.join().expect("ple reader")
                && err.is_none()
            {
                err = Some(e);
            }
        }
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

struct TableReader {
    file: File,
    cfg: Arc<PleTable>,
    row_dim: usize,
    disk_bytes: usize,
    cache_bytes: usize,
    tags: Vec<u64>,
    data: Vec<u8>,
    mask: usize,
    read_buf: Vec<u8>,
    misses: Vec<(u64, usize)>,
}

fn hash_table_token(
    cfg: &PleTable,
    history: &[i32],
    pad_token: i32,
    stop_at_eos: bool,
    ids: &mut [u64],
) {
    let compress = |raw: i32| -> i64 {
        let Some(lut) = &cfg.token_map else {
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
    };
    let m = &cfg.multipliers;
    if m.is_empty() {
        let raw = history.last().copied().unwrap_or(pad_token);
        let tok = compress(raw);
        ids[0] = (tok.rem_euclid(cfg.vocab_sizes[0]) + cfg.offsets[0]) as u64;
        return;
    }
    let per = cfg.heads() / (m.len() - 1);
    let (mut mix, mut ended) = (0i64, false);
    for (j, &mj) in m.iter().enumerate() {
        let raw = match history.len().checked_sub(j + 1) {
            Some(at) if !ended => history[at],
            _ => pad_token,
        };
        if stop_at_eos {
            ended |= j > 0 && raw == pad_token;
        }
        mix ^= compress(raw).wrapping_mul(mj);
        let heads = j.saturating_sub(1) * per..j * per;
        let sizes = cfg.vocab_sizes[heads.clone()].iter();
        let rows = sizes.zip(&cfg.offsets[heads.clone()]);
        for (id, (size, offset)) in ids[heads].iter_mut().zip(rows) {
            *id = (mix.rem_euclid(*size) + offset) as u64;
        }
    }
}

impl TableReader {
    fn open(cfg: Arc<PleTable>, row_dim: usize, cache_rows: usize) -> io::Result<Self> {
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

    fn hash_token(&self, history: &[i32], pad_token: i32, stop_at_eos: bool, ids: &mut [u64]) {
        hash_table_token(&self.cfg, history, pad_token, stop_at_eos, ids);
    }

    fn decode(&self, raw: &[u8], dst: &mut [f32]) {
        match self.cfg.format {
            PleRowFormat::F32 => {
                let (quads, _) = raw[..self.row_dim * 4].as_chunks::<4>();
                for (o, b) in dst.iter_mut().zip(quads) {
                    *o = f32::from_le_bytes(*b);
                }
            }
            PleRowFormat::Bf16 => {
                let (pairs, _) = raw[..self.row_dim * 2].as_chunks::<2>();
                for (o, b) in dst.iter_mut().zip(pairs) {
                    *o = f32::from(Bf16(u16::from_le_bytes(*b)));
                }
            }
            PleRowFormat::Fp8(scale) => {
                for (o, &b) in dst.iter_mut().zip(&raw[..self.row_dim]) {
                    *o = f32::from(E4M3(b)) * scale;
                }
            }
            PleRowFormat::Fp8RowScale { .. } => {
                let sb = [raw[self.row_dim], raw[self.row_dim + 1]];
                let scale = f32::from(Bf16(u16::from_le_bytes(sb)));
                for (o, &b) in dst.iter_mut().zip(&raw[..self.row_dim]) {
                    *o = f32::from(E4M3(b)) * scale;
                }
            }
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
        let mut spans = Vec::new();
        let mut total_bytes = 0usize;
        let mut i = 0;
        while i < self.misses.len() {
            let r0 = self.misses[i].0;
            let mut j = i + 1;
            while j < self.misses.len() && self.misses[j].0 - r0 < max_span_rows {
                j += 1;
            }
            let r_last = self.misses[j - 1].0;
            let bytes = ((r_last - r0 + 1) * rb) as usize;
            spans.push(Span {
                at: self.cfg.data_offset + r0 * rb,
                bytes,
                start: i,
                end: j,
            });
            total_bytes += bytes;
            i = j;
        }
        if self.read_buf.len() < total_bytes {
            self.read_buf.resize(total_bytes, 0);
        }
        read_spans(&self.file, &spans, &mut self.read_buf[..total_bytes])?;
        let mut off = 0usize;
        for s in &spans {
            let r0 = self.misses[s.start].0;
            let mut prev_cached = u64::MAX;
            for k in s.start..s.end {
                let (row_id, dst_off) = self.misses[k];
                let rel = off + ((row_id - r0) * rb) as usize;
                let src = &self.read_buf[rel..rel + self.cache_bytes];
                self.decode(src, &mut out[dst_off..dst_off + dim]);
                if row_id != prev_cached {
                    let idx = self.slot_index(row_id);
                    let at = idx * self.cache_bytes;
                    self.data[at..at + self.cache_bytes].copy_from_slice(src);
                    self.tags[idx] = row_id;
                    prev_cached = row_id;
                }
            }
            off += s.bytes;
        }
        Ok(())
    }

    fn prewarm_direct(&mut self) -> io::Result<()> {
        if !self.cfg.multipliers.is_empty() || self.cfg.heads() != 1 {
            return Ok(());
        }
        let rows = (self.cfg.vocab_sizes[0] as usize).min(self.mask + 1);
        if rows == 0 {
            return Ok(());
        }
        let rb = self.disk_bytes;
        let chunk = (4 * 1024 * 1024 / rb).max(1).min(rows);
        let mut buf = vec![0u8; chunk * rb];
        let mut done = 0usize;
        while done < rows {
            let take = (rows - done).min(chunk);
            let bytes = take * rb;
            let at = self.cfg.data_offset + (done * rb) as u64;
            self.file.read_exact_at(&mut buf[..bytes], at)?;
            for i in 0..take {
                let row_id = (done + i) as u64;
                let idx = self.slot_index(row_id);
                let dst = idx * self.cache_bytes;
                let src = i * rb;
                self.data[dst..dst + self.cache_bytes]
                    .copy_from_slice(&buf[src..src + self.cache_bytes]);
                self.tags[idx] = row_id;
            }
            done += take;
        }
        Ok(())
    }
}

struct PleInner {
    tables: Vec<TableReader>,
    pad_token: i32,
    stop_at_eos: bool,
    row_dim: usize,
    embed_dim: usize,
    tokens: Vec<Vec<i32>>,
    prev_pos: Vec<u32>,
    jobs: Vec<Vec<(u64, usize)>>,
}

struct PrefetchDone {
    inner: PleInner,
    rows: Vec<Row>,
    filled: usize,
    saved_lens: Vec<usize>,
    result: io::Result<Vec<f32>>,
}

struct PleHasher {
    tables: Vec<Arc<PleTable>>,
    pad_token: i32,
    stop_at_eos: bool,
}

impl PleHasher {
    fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        let mut off = 0;
        for table in &self.tables {
            let h = table.heads();
            hash_table_token(
                table,
                history,
                self.pad_token,
                self.stop_at_eos,
                &mut ids[off..off + h],
            );
            off += h;
        }
    }
}

/// Direct-mapped host cache and reader for PLE tables.
pub struct PleStore {
    hasher: PleHasher,
    inner: Option<PleInner>,
    prefetch: Option<std::thread::JoinHandle<PrefetchDone>>,
    hint: Option<Vec<Row>>,
}

impl Drop for PleStore {
    fn drop(&mut self) {
        if let Some(h) = self.prefetch.take() {
            let _ = h.join();
        }
    }
}

fn rows_match(a: &[Row], b: &[Row]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.slot == y.slot && x.position == y.position && x.token == y.token)
}

impl PleInner {
    fn prewarm_direct(&mut self) -> io::Result<()> {
        for table in &mut self.tables {
            table.prewarm_direct()?;
        }
        Ok(())
    }

    fn ensure_slot(&mut self, slot: usize) {
        if slot < self.tokens.len() {
            return;
        }
        let n = slot + 1;
        self.tokens.resize_with(n, Vec::new);
        self.prev_pos.resize(n, u32::MAX);
    }

    fn seed(&mut self, slot: u32, prefix: &[u32]) {
        let s = slot as usize;
        self.ensure_slot(s);
        self.tokens[s].clear();
        self.tokens[s].extend(prefix.iter().map(|&t| t as i32));
        self.prev_pos[s] = u32::MAX;
    }

    fn fill_vec(&mut self, rows: &[Row], filled: usize) -> io::Result<Vec<f32>> {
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

        for (r, src_r) in repeat_of.iter().enumerate() {
            if let Some(src_r) = *src_r {
                let src_off = src_r * width;
                out.copy_within(src_off..src_off + width, r * width);
            }
        }

        if let Some(last) = rows.len().checked_sub(1) {
            let last_off = last * width;
            for r in rows.len()..filled {
                out.copy_within(last_off..last_off + width, r * width);
            }
        }
        Ok(out)
    }

    fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        self.fill_vec(rows, filled)
            .map(|out| Tensor::f32(vec![filled, width], out))
    }

    fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        let dim = self.row_dim;
        let mut out = vec![0.0f32; filled * width];
        for q in &mut self.jobs {
            q.clear();
        }
        for (r, &tok) in tokens.iter().enumerate() {
            let mut h_off = 0;
            for (ti, table) in self.tables.iter().enumerate() {
                let heads = table.cfg.heads();
                let mut ids = vec![0u64; heads];
                table.hash_token(&[tok as i32], self.pad_token, self.stop_at_eos, &mut ids);
                let base = r * width + h_off * dim;
                for (h, &id) in ids.iter().enumerate() {
                    self.jobs[ti].push((id, base + h * dim));
                }
                h_off += heads;
            }
        }
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.fetch_batch(jobs, &mut out)?;
        }
        if let Some(last) = tokens.len().checked_sub(1) {
            let last_off = last * width;
            for r in tokens.len()..filled {
                out.copy_within(last_off..last_off + width, r * width);
            }
        }
        Ok(Tensor::f32(vec![filled, width], out))
    }
}

impl PleStore {
    pub fn open(cfg: PleConfig) -> io::Result<Self> {
        if let Some(why) = cfg.misfit() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        }
        let embed_dim = cfg.embed_dim();
        let n_tables = cfg.tables.len();
        let mut tables = Vec::with_capacity(n_tables);
        let mut hash_tables = Vec::with_capacity(n_tables);
        for table in cfg.tables {
            let shared = Arc::new(table);
            hash_tables.push(Arc::clone(&shared));
            tables.push(TableReader::open(shared, cfg.row_dim, cfg.cache_rows)?);
        }
        Ok(Self {
            hasher: PleHasher {
                tables: hash_tables,
                pad_token: cfg.pad_token,
                stop_at_eos: cfg.stop_at_eos,
            },
            inner: Some(PleInner {
                tables,
                pad_token: cfg.pad_token,
                stop_at_eos: cfg.stop_at_eos,
                row_dim: cfg.row_dim,
                embed_dim,
                tokens: Vec::new(),
                prev_pos: Vec::new(),
                jobs: vec![Vec::new(); n_tables],
            }),
            prefetch: None,
            hint: None,
        })
    }

    fn reclaim(&mut self) -> &mut PleInner {
        if let Some(h) = self.prefetch.take() {
            let mut done = h.join().expect("ple prefetch");
            done.inner.tokens.truncate(done.saved_lens.len());
            for (toks, len) in done.inner.tokens.iter_mut().zip(done.saved_lens) {
                toks.truncate(len);
            }
            done.inner.prev_pos.fill(u32::MAX);
            self.inner = Some(done.inner);
        }
        self.inner.as_mut().expect("ple inner present")
    }

    /// Queues the next prefill chunk for background prefetch.
    pub fn set_hint(&mut self, rows: Vec<Row>) {
        self.hint = Some(rows);
    }

    /// Launches background prefetch for any queued prefill chunk.
    pub fn start_hint(&mut self, bucket: impl FnOnce(usize) -> usize) {
        if let Some(rows) = self.hint.take() {
            let filled = bucket(rows.len());
            self.prefetch_next(rows, filled);
        }
    }

    /// Prefetches the next prefill chunk on a background thread.
    pub fn prefetch_next(&mut self, rows: Vec<Row>, filled: usize) {
        if rows.is_empty() {
            return;
        }
        let inner_ref = self.reclaim();
        // Only prefetch append-only continuations so rollback via truncate is lossless.
        if rows.iter().any(|r| {
            r.position == 0
                || (r.position as usize) < inner_ref.tokens.get(r.slot as usize).map_or(0, Vec::len)
        }) {
            return;
        }
        let mut inner = self.inner.take().expect("ple inner present");
        let saved_lens: Vec<usize> = inner.tokens.iter().map(Vec::len).collect();
        self.prefetch = Some(std::thread::spawn(move || {
            let result = inner.fill_vec(&rows, filled);
            PrefetchDone {
                inner,
                rows,
                filled,
                saved_lens,
                result,
            }
        }));
    }

    /// Whether any table depends on prior token history (n-gram multipliers).
    pub fn is_stateful(&self) -> bool {
        self.hasher.tables.iter().any(|t| !t.multipliers.is_empty())
    }

    /// Sequentially fills the direct cache prefix from disk.
    pub fn prewarm_direct(&mut self) -> io::Result<()> {
        self.reclaim().prewarm_direct()
    }

    /// Each head's row id for the last token of `history`.
    pub fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        self.hasher.hash_token(history, ids);
    }

    /// Seeds `slot`'s token history with an adopted cached `prefix`.
    pub fn seed(&mut self, slot: u32, prefix: &[u32]) {
        self.reclaim().seed(slot, prefix);
    }

    /// Fills `[filled, embed_dim]` embeddings for `rows`, padding tail.
    pub fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        if let Some(h) = self.prefetch.take() {
            let mut done = h.join().expect("ple prefetch");
            if done.filled == filled && rows_match(&done.rows, rows) {
                let width = done.inner.embed_dim;
                self.inner = Some(done.inner);
                return done.result.map(|out| Tensor::f32(vec![filled, width], out));
            }
            done.inner.tokens.truncate(done.saved_lens.len());
            for (toks, len) in done.inner.tokens.iter_mut().zip(done.saved_lens) {
                toks.truncate(len);
            }
            done.inner.prev_pos.fill(u32::MAX);
            self.inner = Some(done.inner);
        }
        self.inner
            .as_mut()
            .expect("ple inner present")
            .fill(rows, filled)
    }

    /// Fills `[filled, embed_dim]` direct embeddings for `tokens`.
    pub fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        self.reclaim().fill_tokens(tokens, filled)
    }
}

impl crate::Engine {
    /// Attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, store: PleStore) {
        self.stateful |= store.is_stateful();
        self.ple = Some(store);
    }

    /// Whether a host PLE store is attached.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// Hints the next prefill chunk for background PLE prefetch.
    pub fn hint_next_ple(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint(rows);
        }
    }
}
