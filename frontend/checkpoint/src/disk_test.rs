#[cfg(all(
    target_os = "linux",
    target_env = "gnu",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn evicts_buffered_page_cache() {
    use crate::disk::Disk;
    use std::ffi::c_int;
    use std::io::ErrorKind;
    use std::os::fd::AsRawFd;
    use tessera_engine::Reads;

    const RWF_NOWAIT: c_int = 0x8;

    #[repr(C)]
    struct IoVec {
        base: *mut u8,
        len: usize,
    }

    unsafe extern "C" {
        fn preadv2(fd: c_int, iov: *const IoVec, cnt: c_int, off: i64, flags: c_int) -> isize;
    }

    fn probe_cached(file: &std::fs::File, off: i64) -> Result<bool, ErrorKind> {
        let mut buf = [0u8; 4096];
        let iov = IoVec {
            base: buf.as_mut_ptr(),
            len: buf.len(),
        };
        // SAFETY: `file` and `buf` stay live.
        let rc = unsafe { preadv2(file.as_raw_fd(), &iov, 1, off, RWF_NOWAIT) };
        if rc > 0 {
            return Ok(true);
        }
        match std::io::Error::last_os_error().kind() {
            ErrorKind::WouldBlock => Ok(false),
            kind => Err(kind),
        }
    }

    let payload = vec![0x3cu8; 256 << 10];
    let path = tessera_testkit::stage("evict_cache.bin", &payload);
    let raw = std::fs::File::open(&path).unwrap();
    raw.sync_all().unwrap();
    match probe_cached(&raw, 0) {
        Ok(true) => {}
        Err(ErrorKind::Unsupported) => {
            std::fs::remove_file(path).unwrap();
            return;
        }
        other => panic!("unexpected pre-eviction probe: {other:?}"),
    }

    let disk = Disk::new(&path, raw);
    let mut got = vec![0u8; payload.len()];
    disk.read(0, &mut got, Reads::Cached).unwrap();
    assert_eq!(got, payload);

    let probe = std::fs::File::open(&path).unwrap();
    assert_eq!(probe_cached(&probe, 0), Ok(false));
    assert_eq!(probe_cached(&probe, 128 << 10), Ok(false));
    std::fs::remove_file(path).unwrap();
}
