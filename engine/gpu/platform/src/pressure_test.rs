use crate::pressure::{
    Fragmentation, Level, Memory, Process, Snapshot, buddy_frag, darwin_level, psi_level, psi_stall,
};

#[test]
fn reads_psi() {
    let text = "some avg10=12.50 avg60=3.00 avg300=1.00 total=42\n\
                full avg10=0.00 avg60=0.00 avg300=0.00 total=7\n";
    assert_eq!(psi_stall(text), Some([12.5, 0.0]));
    assert_eq!(psi_stall("some avg10=1.00\n"), None);
    assert_eq!(psi_level([0.5, 0.0]), Level::Normal);
    assert_eq!(psi_level([12.5, 0.0]), Level::High);
    assert_eq!(psi_level([1.0, 0.1]), Level::Normal);
    assert_eq!(psi_level([8.0, 7.5]), Level::High);
    assert_eq!(psi_level([90.0, 75.0]), Level::Critical);
}

#[test]
fn reads_darwin() {
    assert_eq!(darwin_level(1), Some(Level::Normal));
    assert_eq!(darwin_level(2), Some(Level::High));
    assert_eq!(darwin_level(4), Some(Level::Critical));
    assert_eq!(darwin_level(0), None);
}

#[test]
fn warns_per_problem() {
    assert!(Snapshot::default().warnings().is_empty());
    let snapshot = Snapshot {
        memory: Memory {
            level: Some(Level::High),
            stall: Some([20.0, 12.0]),
            fragmentation: Some(Fragmentation {
                level: Level::Critical,
                unusable: 1.0,
                block_bytes: 512 << 20,
                largest_bytes: 64 << 20,
            }),
            ..Memory::default()
        },
        others: Some(vec![
            Process {
                pid: 1234,
                name: Some("python".into()),
            },
            Process {
                pid: 5678,
                name: None,
            },
        ]),
    };
    assert_eq!(
        snapshot.warnings(),
        [
            "warning: memory pressure is high (PSI some 20%, full 12%); load may be slow",
            "warning: memory fragmentation is critical (100% below 512 MiB, largest block 64 MiB); \
             drop caches and compact memory or reboot",
            "warning: 2 other processes are using this GPU (pids 1234 python, 5678); \
             load and first compile may be slow",
        ]
    );
}

#[test]
fn reads_buddyinfo() {
    let healthy = "Node 0, zone DMA 10 12 11 11 10 6 9 8 3 3 2 2 0 0\n\
                   Node 0, zone Normal 513 186 83 29 23 11 8 3 2 1 0 2 3 232\n";
    let frag = buddy_frag(healthy, 64 << 10, 512 << 20, Some(124 << 30)).unwrap();
    assert_eq!(frag.level, Level::Normal);
    assert_eq!(frag.largest_bytes, 512 << 20);

    let aged =
        "Node 0, zone Normal 22389 16186 15321 11771 9915 7135 5481 3571 1288 202 10 0 0 0\n";
    let frag = buddy_frag(aged, 64 << 10, 512 << 20, Some(124 << 30)).unwrap();
    assert_eq!(frag.level, Level::Critical);
    assert_eq!(frag.largest_bytes, 64 << 20);
    assert_eq!(buddy_frag(aged, 64 << 10, 512 << 20, Some(400 << 30)), None);

    let four_k = "Node 0, zone Normal 4096 2048 1024 512 256 128 64 32 16 4 0\n";
    let frag = buddy_frag(four_k, 4 << 10, 2 << 20, None).unwrap();
    assert_eq!(frag.level, Level::High);
    assert_eq!(frag.block_bytes, 2 << 20);
}
