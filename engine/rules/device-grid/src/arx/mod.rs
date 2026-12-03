//! Dual-root RoCE all-reduce over pinned memory and a host proxy.

use std::time::Duration;
use tessera_device::resident::{Error, backend, persistent};
use tessera_device::{Options, flatten};
use tessera_engine_comm::{ArxLink, ArxMem};
use tessera_gpukit::backend::{Backend as Gpu, OnGpu};
use tessera_gpukit::device::{Device, DeviceBuffer, cached_context};
use tessera_gpukit::launch::{KernelArgs, Launch};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::{AddNorm, SliceOp, Sum};

const KERNEL: &str = include_str!("arx.cu");
const SELF_COPY: &str = include_str!("self_copy.cuh");
const WIRE: &str = include_str!("arx_wire.cuh");
const THREADS: u32 = 256;
/// Byte threshold switching from one-shot to two-shot RS/AG.
const TWO_SHOT_BYTES: usize = 512 << 10;
/// Single-lane inline-tail threshold for small one-shot mesh sums.
const SINGLE_LANE_BYTES: usize = 128 << 10;
/// Single-CTA threshold for tiny one-shot sums.
const SINGLE_CTA_BYTES: usize = 16 << 10;
/// Flag bit in `lanes` arg selecting single-lane small-message send.
const LANES_SINGLE_BIT: u32 = 1 << 16;
/// Wire-byte threshold switching gather_rows to 8-piece pipelining.
const PIPE_GATHER_BYTES: usize = 1 << 20;
/// Ranks may still load when the first sum starts.
const TIMEOUT: Duration = Duration::from_secs(300);

tessera_lower::knob_table! {
    kernel "arx_sum";
    max_grid, knob 1..=256, dynamic;
    gather_max_grid, knob 1..=256, dynamic;
    two_shot_bytes = TWO_SHOT_BYTES, knob 0..=128 << 20;
    min_blocks, knob 1..=16, unset;
}

/// Index of `wire` in a bf16, f32, fp8 kernel array.
fn slot(wire: DType) -> usize {
    match wire {
        DType::Bf16 => 0,
        DType::Fp8 => 2,
        _ => 1,
    }
}

/// Elements one pipelined block moves on `wire`.
fn pipe_step(wire: DType) -> u32 {
    if wire == DType::Fp8 {
        THREADS * 16
    } else {
        THREADS * 8
    }
}

/// Element alignment a pipelined part needs on `wire`.
fn pipe_align(wire: DType) -> usize {
    if wire == DType::Fp8 { 1024 } else { 8 }
}

/// Bytes `elems` floats take on `wire`.
fn wire_bytes(wire: DType, elems: usize) -> usize {
    match wire {
        DType::Fp8 => (elems / 1024) * 1152 + (elems % 1024) * 4,
        DType::Bf16 => elems * 2,
        _ => elems * 4,
    }
}

/// Whole floats that `bytes` hold on `wire`.
fn wire_elems(wire: DType, bytes: usize) -> usize {
    match wire {
        DType::Fp8 => (bytes / 1152) * 1024,
        DType::Bf16 => bytes / 2,
        _ => bytes / 4,
    }
}

/// Floats that fit one send buffer and `ranks` slots.
fn send_fit(wire: DType, ranks: usize) -> usize {
    wire_elems(wire, ArxLink::SEND_BYTES).min(wire_elems(wire, ArxLink::SLOT_BYTES) * ranks)
}

/// GPU-side arx kernels paired with a host RDMA proxy link.
pub struct Arx<D: Device> {
    ctx: D,
    link: ArxLink,
    mem: ArxMem,
    one: [D::Kernel; 3],
    one_bf16: [D::Kernel; 3],
    one_norm: [D::Kernel; 3],
    one_norm_bf16: [D::Kernel; 3],
    two: [D::Kernel; 3],
    two_bf16: [D::Kernel; 3],
    rs: [D::Kernel; 3],
    rs_bf16: [D::Kernel; 3],
    gr: [D::Kernel; 3],
    gr_bf16: [D::Kernel; 3],
    gr1: [D::Kernel; 3],
    gr1_bf16: [D::Kernel; 3],
    allgather: D::Kernel,
    allgather_bf16: D::Kernel,
    state: DeviceBuffer<D>,
    blocks: DeviceBuffer<D>,
    max_grid_cap: u32,
    gather_max_grid: u32,
    two_shot_bytes: usize,
    timeout_ticks: u64,
    timed: bool,
    last: [u64; 2],
    broken: bool,
}

impl<D: Device> Drop for Arx<D> {
    fn drop(&mut self) {
        let _ = self.ctx.finish();
    }
}

impl<D> Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    /// Compiles arx kernels on `ctx` over `link`.
    pub fn on(ctx: &D, link: ArxLink, knobs: &Knobs) -> Result<Self, Error> {
        let options = Options {
            backend: backend::<D>()?,
            remote_kv: false,
            marks: false,
        };
        let mut text = flatten(
            "arx.cu",
            KERNEL,
            &|name| match name {
                "self_copy.cuh" => Some(SELF_COPY.to_string()),
                "arx_wire.cuh" => Some(WIRE.to_string()),
                _ => None,
            },
            &options,
        )?
        .text;
        let tune = Tune::of(knobs);
        if let Some(mb) = tune.min_blocks() {
            let v = mb.to_string();
            let prefix = tessera_lower::define_prefix([("ARX_MIN_BLOCKS", v.as_str())])
                .expect("valid cuda define");
            text = format!("{prefix}{text}");
        }
        let default_grid = (ctx.platform().units as u32).clamp(16, 48);
        let max_grid_cap = tune.max_grid(|| default_grid as usize) as u32;
        let gather_max_grid = tune.gather_max_grid(|| default_grid as usize) as u32;
        let two_shot_bytes = tune.two_shot_bytes();
        let wired = |base: &str| -> Result<[<D as Device>::Kernel; 3], Error> {
            let k = |w: &str| ctx.compile(&text, &format!("tessera_arx_{base}_{w}"));
            Ok([k("bf16")?, k("f32")?, k("fp8")?])
        };
        let one = wired("one")?;
        let one_bf16 = wired("one_bf16io")?;
        let one_norm = wired("one_norm")?;
        let one_norm_bf16 = wired("one_norm_bf16io")?;
        let two = wired("two")?;
        let two_bf16 = wired("two_bf16io")?;
        let rs = wired("rs")?;
        let rs_bf16 = wired("rs_bf16io")?;
        let gr = wired("gr")?;
        let gr_bf16 = wired("gr_bf16io")?;
        let gr1 = wired("gr1")?;
        let gr1_bf16 = wired("gr1_bf16io")?;
        let allgather = ctx.compile(&text, "tessera_arx_allgather")?;
        let allgather_bf16 = ctx.compile(&text, "tessera_arx_allgather_bf16io")?;
        let state = DeviceBuffer::alloc(ctx, 32 + crate::TIMING_BYTES)?;
        let blocks = DeviceBuffer::alloc(ctx, 160)?;
        state.zero()?;
        blocks.zero()?;
        ctx.finish()?;
        let mem = link.mem();
        let timeout_ticks = (TIMEOUT.as_secs_f64() * ctx.ticks()) as u64;
        Ok(Self {
            ctx: ctx.clone(),
            link,
            mem,
            one,
            one_bf16,
            one_norm,
            one_norm_bf16,
            two,
            two_bf16,
            rs,
            rs_bf16,
            gr,
            gr_bf16,
            gr1,
            gr1_bf16,
            allgather,
            allgather_bf16,
            state,
            blocks,
            max_grid_cap,
            gather_max_grid,
            two_shot_bytes,
            timeout_ticks,
            timed: false,
            last: [0; 2],
            broken: false,
        })
    }

    fn base_args(&self) -> KernelArgs {
        let mut args = KernelArgs::new();
        args.u64(self.mem.send)
            .u64(self.mem.recv)
            .u64(self.mem.flag)
            .u64(self.mem.ctl)
            .device_ptr(self.state.device_ptr())
            .device_ptr(self.blocks.device_ptr());
        args
    }

    fn finish_args_with(&self, args: &mut KernelArgs, lanes: u32) {
        args.u32(self.mem.rank)
            .u32(self.mem.ranks)
            .u32(lanes)
            .u64(self.timeout_ticks);
    }

    fn finish_args(&self, args: &mut KernelArgs) {
        self.finish_args_with(args, self.mem.lanes);
    }

    fn grid(&self, blocks: u32, full: u32) -> u32 {
        let cap = if self.ctx.active_lane() != 0 {
            (self.ctx.platform().units as u32 / 6).clamp(4, 8)
        } else {
            full
        };
        blocks.clamp(1, cap)
    }

    fn launch_sum_kernel(
        &mut self,
        from: u64,
        to: u64,
        n: u32,
        wire: DType,
        two: bool,
        bf16: bool,
    ) -> Result<(), Error> {
        let mut args = self.base_args();
        args.u64(from).u64(to).u32(n);
        let wbytes = wire_bytes(wire, n as usize);
        let single = !two && self.mem.mesh && wbytes <= SINGLE_LANE_BYTES;
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        self.finish_args_with(&mut args, lanes);
        let grid = if !two && wbytes <= SINGLE_CTA_BYTES {
            1
        } else {
            self.grid(n.div_ceil(pipe_step(wire)), self.max_grid_cap)
        };
        let kernel = match (two, bf16) {
            (true, true) => &self.two_bf16[slot(wire)],
            (true, false) => &self.two[slot(wire)],
            (false, true) => &self.one_bf16[slot(wire)],
            (false, false) => &self.one[slot(wire)],
        };
        self.ctx.programmatic(false);
        Ok(self
            .ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?)
    }

    fn launch_sum_add_norm(&mut self, a: AddNorm) -> Result<bool, Error> {
        let Some(len) = a.rows.checked_mul(a.width) else {
            return Ok(false);
        };
        let wbytes = wire_bytes(a.wire, len);
        let max_elems = match a.wire {
            DType::Fp8 => wire_elems(a.wire, ArxLink::SLOT_BYTES - 4096),
            _ => wire_elems(a.wire, ArxLink::SLOT_BYTES),
        };
        let fits = !self.broken
            && a.rows > 0
            && a.width > 0
            && a.width.is_multiple_of(16)
            && u32::try_from(len).is_ok()
            && wbytes <= self.two_shot_bytes
            && len <= max_elems;
        if !fits {
            return Ok(false);
        }
        let single = self.mem.mesh && wbytes <= SINGLE_LANE_BYTES;
        let lanes = if single {
            self.mem.lanes | LANES_SINGLE_BIT
        } else {
            self.mem.lanes
        };
        let mut args = self.base_args();
        args.u64(a.from)
            .u64(a.resid)
            .u64(a.weight)
            .u64(a.out)
            .u64(a.save.unwrap_or(0))
            .u32(a.rows as u32)
            .u32(a.width as u32)
            .u32(a.eps.to_bits())
            .u32(u32::from(a.w_bf16));
        self.finish_args_with(&mut args, lanes);
        let grid = self.grid(a.rows as u32, self.ctx.platform().units as u32);
        let kernel = if a.io_bf16 {
            &self.one_norm_bf16[slot(a.wire)]
        } else {
            &self.one_norm[slot(a.wire)]
        };
        self.ctx.programmatic(false);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    fn launch_sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
        bf16: bool,
    ) -> Result<(), Error> {
        let ranks = self.mem.ranks as usize;
        let align = match wire {
            DType::Fp8 => ranks * 1024,
            _ => ranks * 8,
        };
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let two_shot = self.mem.mesh
            && aligned
            && wire_bytes(wire, len) > self.two_shot_bytes
            && len.is_multiple_of(align);
        let max_elems = match (two_shot, wire) {
            (true, _) => (send_fit(wire, ranks) / align) * align,
            (false, DType::Fp8) => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
            (false, _) => wire_elems(wire, ArxLink::SLOT_BYTES),
        };
        let elem_bytes = if bf16 { 2 } else { 4 };
        let mut off = 0usize;
        while off < len {
            let step = (len - off).min(max_elems);
            let off_b = (off * elem_bytes) as u64;
            let n = u32::try_from(step).map_err(|_| Error::Plan("arx sum too long".into()))?;
            let use_two = two_shot
                && wire_bytes(wire, step) > self.two_shot_bytes
                && step.is_multiple_of(align);
            self.launch_sum_kernel(from + off_b, to + off_b, n, wire, use_two, bf16)?;
            off += step;
        }
        Ok(())
    }

    fn launch_gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
        bf16: bool,
    ) -> Result<bool, Error> {
        let ranks = self.mem.ranks as usize;
        if self.broken || rows == 0 || part == 0 || !part.is_multiple_of(rows) {
            return Ok(false);
        }
        if part * ranks != total {
            return Ok(false);
        }
        let width = part / rows;
        let cols = total / rows;
        let elem_bytes = if bf16 { 2 } else { 4 };
        if width * elem_bytes > ArxLink::SLOT_BYTES {
            return Ok(false);
        }
        let step_rows = (ArxLink::SLOT_BYTES / elem_bytes / width).max(1);
        let mut r0 = 0usize;
        while r0 < rows {
            let r_cnt = (rows - r0).min(step_rows);
            let f = from + (r0 * width * elem_bytes) as u64;
            let t = to + (r0 * cols * elem_bytes) as u64;
            let bytes = r_cnt * width * elem_bytes;
            let single = self.mem.mesh && bytes <= SINGLE_LANE_BYTES;
            let lanes = if single {
                self.mem.lanes | LANES_SINGLE_BIT
            } else {
                self.mem.lanes
            };
            let mut args = self.base_args();
            args.u64(f).u64(t).u32(r_cnt as u32).u32(width as u32);
            self.finish_args_with(&mut args, lanes);
            let vec_w = if bf16 { 8 } else { 4 };
            let grid = if bytes <= SINGLE_CTA_BYTES {
                1
            } else {
                self.grid(
                    (r_cnt * cols).div_ceil((THREADS * vec_w) as usize) as u32,
                    self.gather_max_grid,
                )
            };
            let kernel = if bf16 {
                &self.allgather_bf16
            } else {
                &self.allgather
            };
            self.ctx.programmatic(false);
            self.ctx
                .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
            r0 += r_cnt;
        }
        Ok(true)
    }

    fn launch_rs(&mut self, op: SliceOp) -> Result<bool, Error> {
        let (from, to, start, len, total, wire, local_bf16) =
            (op.from, op.to, op.start, op.len, op.total, op.wire, op.bf16);
        let ranks = self.mem.ranks as usize;
        let part_align = pipe_align(wire);
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let fits = !self.broken
            && self.mem.mesh
            && aligned
            && len > 0
            && start == self.mem.rank as usize * len
            && len * ranks == total
            && len.is_multiple_of(part_align);
        if !fits {
            return Ok(false);
        }
        let Ok(len_u32) = u32::try_from(len) else {
            return Ok(false);
        };
        let max_part = ((send_fit(wire, ranks) / ranks) / part_align) * part_align;
        let Ok(max_part_u32) = u32::try_from(max_part) else {
            return Ok(false);
        };
        if max_part == 0 {
            return Ok(false);
        }
        let mut args = self.base_args();
        args.u64(from).u64(to).u32(len_u32).u32(max_part_u32);
        self.finish_args(&mut args);
        let elems = (len.min(max_part) * ranks) as u32;
        let grid = self.grid(elems.div_ceil(pipe_step(wire)), self.max_grid_cap);
        let kernel = if local_bf16 {
            &self.rs_bf16[slot(wire)]
        } else {
            &self.rs[slot(wire)]
        };
        self.ctx.programmatic(false);
        self.ctx
            .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
        Ok(true)
    }

    fn launch_gather_rows(&mut self, op: SliceOp) -> Result<bool, Error> {
        let (from, to, start, part, total, wire, local_bf16) =
            (op.from, op.to, op.start, op.len, op.total, op.wire, op.bf16);
        let ranks = self.mem.ranks as usize;
        if self.broken
            || part == 0
            || start != self.mem.rank as usize * part
            || part * ranks != total
        {
            return Ok(false);
        }
        let Ok(part_stride) = u32::try_from(part) else {
            return Ok(false);
        };
        let part_align = pipe_align(wire);
        let aligned = (from & 15) == 0 && (to & 15) == 0;
        let pipelined = self.mem.mesh
            && aligned
            && part.is_multiple_of(part_align)
            && wire_bytes(wire, total) > PIPE_GATHER_BYTES;
        let max_part = match (pipelined, wire) {
            (true, _) => (wire_elems(wire, ArxLink::SLOT_BYTES) / part_align) * part_align,
            (false, DType::Fp8) => wire_elems(wire, ArxLink::SLOT_BYTES - 4096),
            (false, _) => wire_elems(wire, ArxLink::SLOT_BYTES),
        };
        let elem_bytes = if local_bf16 { 2usize } else { 4usize };
        let mut off = 0usize;
        while off < part {
            let n = (part - off).min(max_part);
            let off_bytes = (off * elem_bytes) as u64;
            let use_pipe = pipelined
                && n.is_multiple_of(part_align)
                && wire_bytes(wire, n * ranks) > PIPE_GATHER_BYTES;
            let wbytes = wire_bytes(wire, n);
            let single = !use_pipe && self.mem.mesh && wbytes <= SINGLE_LANE_BYTES;
            let lanes = if single {
                self.mem.lanes | LANES_SINGLE_BIT
            } else {
                self.mem.lanes
            };
            let mut args = self.base_args();
            args.u64(from + off_bytes)
                .u64(to + off_bytes)
                .u32(part_stride)
                .u32(n as u32);
            self.finish_args_with(&mut args, lanes);
            let elems = (n * ranks) as u32;
            let grid = match (use_pipe, wbytes <= SINGLE_CTA_BYTES) {
                (true, _) => self.grid(elems.div_ceil(pipe_step(wire)), self.max_grid_cap),
                (false, true) => 1,
                (false, false) => self.grid(elems.div_ceil(pipe_step(wire)), self.gather_max_grid),
            };
            let kernel = match (use_pipe, local_bf16) {
                (true, true) => &self.gr_bf16[slot(wire)],
                (true, false) => &self.gr[slot(wire)],
                (false, true) => &self.gr1_bf16[slot(wire)],
                (false, false) => &self.gr1[slot(wire)],
            };
            self.ctx.programmatic(false);
            self.ctx
                .launch(kernel, (grid, 1, 1), (THREADS, 1, 1), 0, &mut args)?;
            off += n;
        }
        Ok(true)
    }
}

impl<D> Sum for Arx<D>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    fn capturable(&self) -> bool {
        true
    }

    fn wire(&self) -> DType {
        DType::Bf16
    }

    fn carries(&self, wire: DType) -> bool {
        matches!(wire, DType::F32 | DType::Bf16 | DType::Fp8)
    }

    fn check(&mut self) -> Result<(), tessera_run::Error> {
        if let Err(e) = self.link.check() {
            self.broken = true;
            return Err(tessera_run::Error::Sums(Box::new(Error::Comm(e))));
        }
        Ok(())
    }

    fn timing(&mut self, on: bool) {
        if self.timed != on {
            self.timed = on;
            crate::write_timed(&self.ctx, self.state.device_ptr() + 32, on);
        }
    }

    fn spent(&mut self) -> Result<Option<[f64; 2]>, tessera_run::Error> {
        if !self.timed {
            return Ok(None);
        }
        crate::read_ticks(&self.ctx, self.state.device_ptr() + 40, &mut self.last)
            .map(Some)
            .map_err(|e| tessera_run::Error::Sums(Box::new(e)))
    }

    fn sum(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<(), tessera_run::Error> {
        if !self.carries(wire) {
            return Err(tessera_run::Error::Wire(wire));
        }
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier arx sum failed".into(),
            ))));
        }
        if len == 0 {
            return Ok(());
        }
        arx_err(self.launch_sum(from, to, len, wire, false))
    }

    fn sum_bf16(
        &mut self,
        from: u64,
        to: u64,
        len: usize,
        wire: DType,
    ) -> Result<bool, tessera_run::Error> {
        if !self.carries(wire) {
            return Err(tessera_run::Error::Wire(wire));
        }
        if self.broken {
            return Err(tessera_run::Error::Sums(Box::new(Error::Plan(
                "an earlier arx sum failed".into(),
            ))));
        }
        if len == 0 {
            return Ok(true);
        }
        arx_err(self.launch_sum(from, to, len, wire, true))?;
        Ok(true)
    }

    fn gather(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather(from, to, part, total, rows, false))
    }

    fn gather_bf16(
        &mut self,
        from: u64,
        to: u64,
        part: usize,
        total: usize,
        rows: usize,
    ) -> Result<bool, tessera_run::Error> {
        arx_err(self.launch_gather(from, to, part, total, rows, true))
    }

    fn gather_rows(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        if !self.carries(op.wire) {
            return Err(tessera_run::Error::Wire(op.wire));
        }
        arx_err(self.launch_gather_rows(op))
    }

    fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, tessera_run::Error> {
        if !self.carries(op.wire) {
            return Err(tessera_run::Error::Wire(op.wire));
        }
        arx_err(self.launch_rs(op))
    }

    fn sum_add_norm(&mut self, args: AddNorm) -> Result<bool, tessera_run::Error> {
        if !self.carries(args.wire) {
            return Err(tessera_run::Error::Wire(args.wire));
        }
        arx_err(self.launch_sum_add_norm(args))
    }
}

fn arx_err<T>(res: Result<T, Error>) -> Result<T, tessera_run::Error> {
    res.map_err(|e| tessera_run::Error::Sums(Box::new(e)))
}

struct Start<'a>(ArxLink, &'a Knobs);

impl OnGpu for Start<'_> {
    type Out = Result<Box<dyn Sum>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(Arx::on(cached_context::<D>()?, self.0, self.1)?))
    }
}

/// Opens arx sums over `link` on the GPU `gpu` names.
pub fn open(gpu: Option<Gpu>, link: ArxLink, knobs: &Knobs) -> Result<Box<dyn Sum>, Error> {
    persistent(gpu, Start(link, knobs))
}

#[cfg(test)]
mod mod_test;
