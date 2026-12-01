use super::replay_chunks_for;
use tessera_lower::{Knobs, knobs};

#[test]
fn replay_knobs_isolated() {
    let all = knobs();
    let first = all
        .iter()
        .find(|k| k.kernel == "metal_replay" && k.name == "first_chunk")
        .expect("metal_replay:first_chunk registered");
    assert_eq!((first.least, first.most), (8, 256));
    let next = all
        .iter()
        .find(|k| k.kernel == "metal_replay" && k.name == "next_chunk")
        .expect("metal_replay:next_chunk registered");
    assert_eq!((next.least, next.most), (32, 2048));

    let mut runner_a = Knobs::default();
    runner_a.parse("metal_replay:first_chunk=8").unwrap();
    runner_a.parse("metal_replay:next_chunk=32").unwrap();

    let mut runner_b = Knobs::default();
    runner_b.parse("metal_replay:first_chunk=128").unwrap();
    runner_b.parse("metal_replay:next_chunk=1024").unwrap();

    let cpu_runner = Knobs::default();

    assert_eq!(replay_chunks_for(&runner_a, "apple9", 1), (8, 32));
    assert_eq!(replay_chunks_for(&cpu_runner, "cpu", 1), (64, 512));
    assert_eq!(replay_chunks_for(&runner_b, "apple9", 1), (128, 1024));
    // First runner stays intact after CPU and second runner open.
    assert_eq!(replay_chunks_for(&runner_a, "apple9", 1), (8, 32));
}

#[test]
fn replay_knobs_scoped() {
    let mut k = Knobs::default();
    k.parse("metal_replay:first_chunk=8,rows=1..2048").unwrap();
    k.parse("metal_replay:first_chunk=128,rows=2049..8192")
        .unwrap();
    k.parse("metal_replay:next_chunk=1024,chip=apple9").unwrap();

    assert_eq!(replay_chunks_for(&k, "apple9", 1), (8, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 2048), (8, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 4096), (128, 1024));
    assert_eq!(replay_chunks_for(&k, "apple9", 16384), (64, 1024));
    assert_eq!(replay_chunks_for(&k, "apple8", 1), (8, 512));
}
