//! On-GPU ROCm top-k/top-p/min-p/temperature sampler for F32 logits.

use crate::Error;
use crate::device::{Device, DeviceBuffer, cached_source};
use crate::launch::{KernelArgs, Launch, launch_grid};
use tessera_mem::Backing;

const SOURCE: &str = include_str!("rocm_sample.cu");
const ENTRY: &str = "rocm_sample_f32";
const THREADS: u32 = 256;

/// Per-row sampling parameters passed directly to the device kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleRow {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub unit: f32,
    pub top_k: u32,
}

impl SampleRow {
    pub const fn new(temp: f32, top_p: f32, min_p: f32, unit: f32, top_k: u32) -> Self {
        Self {
            temp,
            top_p,
            min_p,
            unit,
            top_k,
        }
    }
}

/// Cached ROCm sampling kernel and reusable parameter/output buffers.
pub struct RocmSampler<D: Device> {
    kernel: D::Kernel,
    params: Option<DeviceBuffer<D>>,
    out: Option<DeviceBuffer<D>>,
}

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> RocmSampler<D> {
    pub fn open() -> Result<Self, Error> {
        Ok(Self {
            kernel: cached_source::<D>(SOURCE, ENTRY)?,
            params: None,
            out: None,
        })
    }

    fn alloc_io(ctx: &D, bytes: usize) -> Result<DeviceBuffer<D>, Error> {
        let size = bytes.max(4);
        match ctx.unified() {
            true => DeviceBuffer::pinned(ctx, size),
            false => DeviceBuffer::alloc(ctx, size),
        }
    }

    /// Draws one token per row from device F32 `logits_ptr`.
    pub fn draw(
        &mut self,
        ctx: &D,
        logits_ptr: u64,
        vocab: usize,
        rows: &[SampleRow],
    ) -> Result<Vec<u32>, Error> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let pbytes = std::mem::size_of_val(rows);
        let obytes = rows.len() * std::mem::size_of::<u32>();
        if self.params.as_ref().is_none_or(|b| b.size() < pbytes) {
            self.params = Some(Self::alloc_io(ctx, pbytes.next_power_of_two())?);
        }
        if self.out.as_ref().is_none_or(|b| b.size() < obytes) {
            self.out = Some(Self::alloc_io(ctx, obytes.next_power_of_two())?);
        }
        let pbuf = self.params.as_mut().expect("allocated above");
        let obuf = self.out.as_ref().expect("allocated above");
        // SAFETY: `SampleRow` is `#[repr(C)]` plain data without padding.
        let pslice = unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), pbytes) };
        if let Some(mapped) = pbuf.mapped_mut() {
            mapped[..pbytes].copy_from_slice(pslice);
        } else {
            pbuf.write_bytes(pslice)?;
        }
        let vocab_u32 = u32::try_from(vocab).expect("vocab fits in u32");
        let mut args = KernelArgs::new();
        args.device_ptr(logits_ptr)
            .device_ptr(pbuf.device_ptr())
            .device_ptr(obuf.device_ptr())
            .bytes(&vocab_u32.to_ne_bytes());
        launch_grid(ctx, &self.kernel, rows.len(), 1, THREADS, 0, &mut args)?;
        ctx.finish()?;
        let mut raw = vec![0u8; obytes];
        if let Some(mapped) = obuf.mapped() {
            raw.copy_from_slice(&mapped[..obytes]);
        } else {
            obuf.read_bytes(&mut raw)?;
        }
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }
}
