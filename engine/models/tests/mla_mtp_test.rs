use tessera_graph::{
    EntryKind, MoeShard, Op, Parts, PathSeg, Placement, Role, Row, Stage, shard_mode, verify,
};
use tessera_models::mla::{Config, Moe, RotatedMoe, stepper, stepper_host_embed};
use tessera_models::mtp::{config, headless_host_embed, headless_stepper, shard, tap_layer};

#[test]
fn tapped_mla_unembed() {
    let mut c = Config::glm53_small();
    c.stack.taps = vec![tap_layer(&c)];
    for (g, host) in [
        (stepper::<RotatedMoe>(&c), false),
        (stepper_host_embed::<RotatedMoe>(&c), true),
        (stepper::<Moe>(&c), false),
        (stepper_host_embed::<Moe>(&c), true),
    ] {
        verify(&g).expect("tapped mla stepper verifies");
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        let has_ple = g.entries[0].inputs.iter().any(|p| p.role == Role::Ple);
        let has_embed = g
            .weights
            .iter()
            .any(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == "embed"));
        assert_eq!(has_ple, host);
        assert_eq!(has_embed, !host);
        let unembed = g
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::Forward)
            .expect("shared unembed entry");
        assert_eq!(unembed.inputs.len(), 1);
        assert_eq!(unembed.inputs[0].role, Role::Taps);
        assert!(unembed.outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(unembed.outputs.iter().any(|o| o.role == Role::Logits));
    }
}

#[test]
fn tapped_mla_shards_head() {
    let mut c = Config::glm53_small();
    c.stack.taps = vec![tap_layer(&c)];
    let parts = Parts::even(2);
    for g in [
        stepper::<RotatedMoe>(&c),
        stepper_host_embed::<RotatedMoe>(&c),
    ] {
        let sharded = shard_mode(&g, &parts, &|_, _, _, _| true, MoeShard::Tp)
            .expect("tapped mla shards cleanly");
        verify(&sharded.graph).expect("sharded tapped mla verifies");
        let head = sharded
            .graph
            .weights
            .iter()
            .find(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == "head"))
            .expect("head weight");
        assert_eq!(head.ty.placement, Placement::split(0));
        let gather = Op::Row(Row(vec![Stage::AllGather]));
        for entry in &sharded.graph.entries {
            let logits = entry
                .outputs
                .iter()
                .find(|o| o.role == Role::Logits)
                .expect("logits output");
            assert_eq!(sharded.graph.node(logits.node).op, gather);
        }
    }
}

#[test]
fn headless_mtp_shards() {
    let base = Config::glm53_small();
    let cfg = config(&base, true);
    let parts = Parts::even(2);
    for (g, host) in [
        (headless_stepper::<RotatedMoe>(&cfg), false),
        (headless_host_embed::<RotatedMoe>(&cfg), true),
    ] {
        verify(&g).expect("headless mtp verifies");
        assert!(!g.entries[0].outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(g.entries[0].outputs.iter().any(|o| o.role == Role::Taps));
        let has_head = g
            .weights
            .iter()
            .any(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == "head"));
        let has_embed = g
            .weights
            .iter()
            .any(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == "embed"));
        assert!(!has_head);
        assert_eq!(has_embed, !host);
        if host {
            assert_eq!(g.entries[0].inputs.len(), 6);
            assert_eq!(g.entries[0].inputs[5].role, Role::Ple);
        } else {
            assert_eq!(g.entries[0].inputs.len(), 5);
        }
        let sharded =
            shard(&g, &parts, &|_, _, _, _| true, MoeShard::Tp).expect("headless mtp shards");
        verify(&sharded.graph).expect("sharded headless mtp verifies");
    }
}
