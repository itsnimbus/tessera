use super::fuse_ar::{check_add_norm, slot_dead_after};
use tessera_lower::kernels::AllReduce;
use tessera_lower::{
    ByBackend, Kernel, KernelRef, Launch, Needs, Output, Plan, Resident, Slot, Source, Step,
};
use tessera_mem::DType;

#[derive(Clone, Debug)]
struct K(&'static str);
impl Kernel for K {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::from_fn(|_| ""),
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        vec![]
    }
    fn needs(&self) -> Needs {
        Needs::text()
    }
    fn resident(&self) -> Option<Resident> {
        None
    }
}

fn st(r: &[Slot], w: Slot, a: &[Slot], k: &'static str) -> Step {
    let kr = if k.is_empty() {
        KernelRef::new(AllReduce {
            len: w.len,
            wire: DType::F32,
            bf16: false,
        })
    } else {
        KernelRef::new(K(k))
    };
    Step {
        kernel: kr,
        rule: "t",
        site: None,
        reads: r.into(),
        write: w,
        also: a.into(),
        covers: vec![],
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

fn pl(steps: Vec<Step>, o: Option<Slot>) -> Plan {
    Plan {
        outputs: o
            .map(|slot| Output {
                slot,
                shape: vec![6144],
            })
            .into_iter()
            .collect(),
        steps,
        ..Default::default()
    }
}

#[test]
fn fuse_ar_checks() {
    let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|b| Slot::floats(b, 6144));
    let (sm0, sm3) = (Slot::floats(0, 2048), Slot::floats(3, 2048));
    let tl = Slot {
        offset: 8192,
        len: 4096,
        ..s1
    };
    let (b0, b1) = (st(&[s1, s2], s3, &[s2], ""), st(&[s3], sm0, &[], ""));
    let a = pl(
        vec![st(&[s1, s2], s1, &[s2], ""), st(&[s1], s3, &[], "")],
        Some(s1),
    );
    let b = pl(vec![b0.clone(), b1.clone(), st(&[sm0], sm3, &[], "")], None);
    let c = pl(
        vec![b0, b1, st(&[tl], Slot::floats(3, 4096), &[], "")],
        None,
    );
    assert!(slot_dead_after(&a, 0, s1));
    assert!(slot_dead_after(&b, 0, s1));
    assert!(!slot_dead_after(&c, 0, s1));
    let v = [1, 6144, 1e-5f32.to_bits()];
    let p = pl(
        vec![st(&[s0], s1, &[], ""), st(&[s1, s2], s3, &[], "block_norm")],
        None,
    );
    let g = check_add_norm(&p, &p.steps[0], 1, &p.steps[1], &v, |s| {
        s.buffer as u64 + 10
    })
    .unwrap();
    assert_eq!(
        (g.from, g.resid, g.weight, g.out, g.rows, g.width),
        (10, 0, 12, 13, 1, 6144)
    );
    let bad = st(&[s1, Slot::floats(2, 2048)], s3, &[], "lane_norm");
    assert!(check_add_norm(&p, &p.steps[0], 1, &bad, &v, |s| s.buffer as u64).is_none());
    let live = pl(p.steps, Some(s1));
    assert!(
        check_add_norm(&live, &live.steps[0], 1, &live.steps[1], &v, |s| s.buffer
            as u64)
        .is_none()
    );
}
