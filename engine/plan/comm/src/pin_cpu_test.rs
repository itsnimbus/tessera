use crate::pin_cpu::pick_proxy_cpu;

#[test]
fn picks_fastest_cpu() {
    assert_eq!(pick_proxy_cpu(&[0], |_| 3_900_000), None);
    let gb10: Vec<usize> = (0..20).collect();
    let picked = pick_proxy_cpu(&gb10, |c| {
        if (5..=9).contains(&c) || (15..=19).contains(&c) {
            3_900_000
        } else {
            2_800_000
        }
    });
    assert_eq!(picked, Some(19));
}

#[cfg(target_os = "linux")]
#[test]
fn isolate_restores_across_reloads() {
    use crate::pin_cpu::isolate_current_thread;
    use std::sync::mpsc;
    use std::thread;

    let allowed = || -> String {
        std::fs::read_to_string("/proc/thread-self/status")
            .unwrap()
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:\t"))
            .unwrap()
            .to_owned()
    };
    let before = allowed();
    if !before.contains(['-', ',']) {
        return;
    }

    let (ask_tx, ask_rx) = mpsc::channel::<mpsc::Sender<String>>();
    let worker = thread::spawn(move || {
        while let Ok(tx) = ask_rx.recv() {
            let _ = tx.send(allowed());
        }
    });
    let worker_mask = || {
        let (tx, rx) = mpsc::channel();
        ask_tx.send(tx).unwrap();
        rx.recv().unwrap()
    };

    let mut first = None;
    for round in 0..25 {
        let (rtx, rrx) = mpsc::channel();
        let (stx, srx) = mpsc::channel();
        let proxy = thread::spawn(move || {
            let guard = isolate_current_thread().expect("isolate proxy cpu");
            let cpu = guard.cpu().unwrap();
            assert_eq!(allowed(), cpu.to_string());
            rtx.send(cpu).unwrap();
            srx.recv().unwrap();
            drop(guard);
        });
        let cpu = rrx.recv().unwrap();
        assert_eq!(*first.get_or_insert(cpu), cpu, "round {round} drifted");
        assert_ne!(allowed(), before);
        assert_ne!(worker_mask(), before);
        stx.send(()).unwrap();
        proxy.join().unwrap();
        assert_eq!(allowed(), before, "round {round} caller leaked");
        assert_eq!(worker_mask(), before, "round {round} worker leaked");
    }
    drop(ask_tx);
    worker.join().unwrap();
}
