//! OpenCL C to SPIR-V through the ocloc in-memory API.

use crate::Error;
use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr::{null, null_mut};
use std::sync::{Mutex, OnceLock};

type Invoke = unsafe extern "C" fn(
    u32,
    *mut *const c_char,
    u32,
    *mut *const u8,
    *const u64,
    *mut *const c_char,
    u32,
    *mut *const u8,
    *const u64,
    *mut *const c_char,
    *mut u32,
    *mut *mut *mut u8,
    *mut *mut u64,
    *mut *mut *mut c_char,
) -> c_int;
type Free = unsafe extern "C" fn(
    *mut u32,
    *mut *mut *mut u8,
    *mut *mut u64,
    *mut *mut *mut c_char,
) -> c_int;

tessera_dl::library! {
    pub(super) struct Compiler as "ocloc" in ["libocloc.so"] {
        invoke: Invoke = "oclocInvoke",
        free: Free = "oclocFreeOutput",
    }
}

pub(super) fn compiler() -> Result<&'static Compiler, Error> {
    static COMPILER: OnceLock<Result<Compiler, String>> = OnceLock::new();
    crate::dl::once(
        &COMPILER,
        || Compiler::open(&[]),
        |e| Error::Intel(e.into()),
    )
}

struct Outputs {
    count: u32,
    data: *mut *mut u8,
    lengths: *mut u64,
    names: *mut *mut c_char,
    free: Free,
}

impl Outputs {
    fn find(&self, suffix: &[u8]) -> Option<&[u8]> {
        for i in 0..self.count as usize {
            // ocloc returns parallel arrays of names, buffers, and lengths.
            let name = unsafe { CStr::from_ptr(*self.names.add(i)) };
            if name.to_bytes().ends_with(suffix) {
                let len = unsafe { *self.lengths.add(i) } as usize;
                if len == 0 {
                    return Some(&[]);
                }
                let buf = unsafe { std::slice::from_raw_parts(*self.data.add(i), len) };
                return Some(buf);
            }
        }
        None
    }
}

impl Drop for Outputs {
    fn drop(&mut self) {
        unsafe {
            (self.free)(
                &mut self.count,
                &mut self.data,
                &mut self.lengths,
                &mut self.names,
            )
        };
    }
}

impl Compiler {
    fn run(&self, args: &[&CStr], source: Option<(&CStr, &CStr)>) -> (c_int, Outputs) {
        static COMPILE: Mutex<()> = Mutex::new(());
        let mut args: Vec<_> = args.iter().map(|s| s.as_ptr()).collect();
        let (count, mut bytes, len, mut file) = match source {
            Some((text, name)) => (
                1,
                text.as_ptr().cast(),
                text.to_bytes_with_nul().len() as u64,
                name.as_ptr(),
            ),
            None => (0, null(), 0, null()),
        };
        let mut outputs = Outputs {
            count: 0,
            data: null_mut(),
            lengths: null_mut(),
            names: null_mut(),
            free: self.free,
        };
        let _compile = COMPILE.lock().unwrap_or_else(|e| e.into_inner());
        let code = unsafe {
            (self.invoke)(
                args.len() as u32,
                args.as_mut_ptr(),
                count,
                &mut bytes,
                &len,
                &mut file,
                0,
                null_mut(),
                null(),
                null_mut(),
                &mut outputs.count,
                &mut outputs.data,
                &mut outputs.lengths,
                &mut outputs.names,
            )
        };
        (code, outputs)
    }

    pub fn identity(&self) -> Option<&str> {
        static ID: OnceLock<Option<String>> = OnceLock::new();
        ID.get_or_init(|| {
            let mut version = Vec::new();
            for key in [c"OCL_DRIVER_VERSION", c"NEO_REVISION", c"IGC_REVISION"] {
                let (code, out) = self.run(&[c"ocloc", c"query", key], None);
                let value = out.find(key.to_bytes())?;
                let value = std::str::from_utf8(value)
                    .ok()?
                    .trim_end_matches('\0')
                    .trim();
                if code != 0 || value.is_empty() {
                    return None;
                }
                version.push(value.to_string());
            }
            Some(version.join("/"))
        })
        .as_deref()
    }

    pub fn spirv(&self, target: &str, source: &str, flags: &[&str]) -> Result<Vec<u8>, Error> {
        let target = CString::new(target).map_err(|e| Error::Intel(e.to_string()))?;
        let source = CString::new(source).map_err(|e| Error::Intel(e.to_string()))?;
        let options = CString::new(flags.join(" ")).map_err(|e| Error::Intel(e.to_string()))?;
        let file = c"kernel.cl";
        let args = [
            c"ocloc",
            c"compile",
            c"-file",
            file,
            c"-device",
            &target,
            c"-spv_only",
            c"-options",
            &options,
        ];
        let (code, outputs) = self.run(&args, Some((&source, file)));
        if code == 0
            && let Some(image) = outputs.find(b".spv").filter(|img| !img.is_empty())
        {
            return Ok(image.to_vec());
        }
        let log = String::from_utf8_lossy(outputs.find(b"stdout.log").unwrap_or_default());
        Err(Error::Intel(format!(
            "ocloc returned {code}: {}",
            log.trim_end_matches('\0').trim()
        )))
    }
}
