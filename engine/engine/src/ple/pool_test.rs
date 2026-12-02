use super::pool::{ReadPool, ReadTask, Span, drain_spans};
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
