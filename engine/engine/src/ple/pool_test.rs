use super::pool::{MultiSpan, ReadPool, ReadTask, Span, drain_spans, read_multi};
use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Barrier, OnceLock};
use std::time::Duration;

fn spans_of(count: usize, width: usize) -> Vec<Span> {
    (0..count)
        .map(|i| Span {
            at: (i * width) as u64,
            bytes: width,
            buf_off: i * width,
            start: i,
            end: i + 1,
        })
        .collect()
}

#[test]
fn ple_pool_partial_startup() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-partial", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("spans.bin");
    let raw: Vec<u8> = (0u8..=255).collect();
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let spans = spans_of(16, 16);

    for allow in [1usize, 0] {
        let mut spawned = 0usize;
        let pool = ReadPool::new_with(
            4,
            |f| {
                if spawned < allow {
                    spawned += 1;
                    std::thread::Builder::new().spawn(f)
                } else {
                    Err(io::Error::other("injected spawn failure"))
                }
            },
            drain_spans,
        );
        assert_eq!(pool.worker_count(), allow);
        let mut buf = vec![0u8; raw.len()];
        pool.read_spans(&file, &spans, &mut buf).unwrap();
        assert_eq!(buf, raw);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ple_pool_worker_unwind() {
    static GATE: OnceLock<Barrier> = OnceLock::new();
    static ROLE: AtomicUsize = AtomicUsize::new(0);
    static SURVIVOR_DONE: AtomicBool = AtomicBool::new(false);

    fn panicking_worker(task: ReadTask, cursor: &AtomicUsize) -> io::Result<()> {
        let role = ROLE.fetch_add(1, Ordering::Relaxed);
        GATE.get_or_init(|| Barrier::new(2)).wait();
        if role == 0 {
            let _ = cursor.fetch_add(1, Ordering::Relaxed);
            panic!("injected ple worker panic");
        }
        std::thread::sleep(Duration::from_millis(20));
        let res = drain_spans(task, cursor);
        SURVIVOR_DONE.store(true, Ordering::Release);
        res
    }

    let dir = tessera_testkit::scratch(&format!("{}-ple-unwind", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("unwind.bin");
    let raw = vec![0x5Au8; 64];
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let spans = spans_of(4, 16);

    let pool = ReadPool::new_with(
        2,
        |f| std::thread::Builder::new().spawn(f),
        panicking_worker,
    );
    let mut buf = vec![0u8; raw.len()];
    assert!(pool.read_spans(&file, &spans, &mut buf).is_err());
    assert!(SURVIVOR_DONE.load(Ordering::Acquire));
    assert!(pool.read_spans(&file, &spans, &mut buf).is_err());
    drop(pool);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn warm_cache_hits() {
    let (_tmp, mut cfg) = crate::testing::ple_table();
    cfg.stop_at_eos = false;
    cfg.cache_rows = 256;

    // Simulate rejected drafts at pos 2, 3 left in history.
    let r = crate::testing::row;
    let prev = [r(0, 10, 0), r(0, 20, 1), r(0, 30, 2), r(0, 40, 3)];
    let wrong = [r(0, 99, 2), r(0, 88, 3)];
    let actual = [r(0, 55, 2), r(0, 66, 3), r(0, 77, 4)];

    let mut clean = crate::PleStore::open(cfg.clone()).unwrap();
    clean.fill(&prev, 4).unwrap();
    let want = clean.fill(&actual, 3).unwrap();

    // Warm wrong speculative rows first without polluting history.
    let mut warmed = crate::PleStore::open(cfg).unwrap();
    warmed.fill(&prev, 4).unwrap();
    warmed.warm_cache(wrong.to_vec());
    warmed.warm_cache(actual[..1].to_vec());
    warmed.warm_cache(actual[..2].to_vec());
    warmed.warm_cache(actual.to_vec());
    let got = warmed.fill(&actual, 3).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    // All `actual` rows were warmed, so `fill` reads nothing.
    assert_eq!(warmed.table_stats(0).1, 0);
}

#[test]
fn ple_read_multi_threshold() {
    let dir = tessera_testkit::scratch(&format!("{}-ple-multi", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("multi.bin");
    let raw: Vec<u8> = (0..300 * 16).map(|i| (i * 37 % 251) as u8).collect();
    std::fs::write(&path, &raw).unwrap();
    let file = File::open(&path).unwrap();
    let mut pool = None;
    for count in [1usize, 16, 256, 300] {
        let mut buf = vec![0u8; count * 16];
        let spans: Vec<MultiSpan> = (0..count)
            .map(|i| MultiSpan {
                file: &file,
                at: (i * 16) as u64,
                bytes: 16,
                // SAFETY: Each span covers a disjoint 16-byte slice of `buf`.
                dst: unsafe { buf.as_mut_ptr().add(i * 16) },
            })
            .collect();
        read_multi(&mut pool, &spans).unwrap();
        assert_eq!(buf, raw[..count * 16]);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
