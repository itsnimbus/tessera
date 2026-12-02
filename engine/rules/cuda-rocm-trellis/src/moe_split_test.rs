use super::moe_split::{PickedTrellisReduce, PickedTrellisSplit, reduce_load, split_load};
use tessera_lower::form::named;
use tessera_lower::sites::Coded;

fn sample_site(turned: bool, post: u32, x_bf16: bool, y_bf16: bool, o_bf16: bool) -> Coded {
    let form = named("trellis_k3_pmcgx").unwrap();
    Coded {
        rows: 8,
        n: 1024,
        k: 2048,
        count: 8,
        repeat: 4,
        first: 0,
        turned,
        post,
        cap: 0.0,
        form,
        x_bf16,
        y_bf16,
        o_bf16,
    }
}

#[test]
fn split_reduce_load_stages() {
    let sk_u = PickedTrellisSplit {
        site: sample_site(false, 0, false, false, false),
        bits: 3,
        book: 2,
        ks: 2,
        chunk: None,
        min_blocks: Some(8),
        gen_min_blocks: Some(13),
        evict: None,
    };
    let lu = split_load(&sk_u, 0).unwrap();
    assert_eq!((lu.reads.len(), lu.written), (3, (4 * 8 * 1024 * 2) as f64));

    let turned_post0 = sample_site(true, 0, true, false, false);
    let turned_post2 = sample_site(true, 2, true, true, true);
    let lt0 = split_load(
        &PickedTrellisSplit {
            site: turned_post0,
            ..sk_u
        },
        0,
    )
    .unwrap();
    let lt2 = split_load(
        &PickedTrellisSplit {
            site: turned_post2,
            ..sk_u
        },
        0,
    )
    .unwrap();
    // Producer reads X, W, IDs, and SU only.
    assert_eq!(
        (lt0.reads.len(), &lt0.reads, lt0.written),
        (4, &lt2.reads, lt2.written)
    );

    // Reduce reads partials, IDs, SV, and post extra.
    let red = |site| {
        reduce_load(
            &PickedTrellisReduce {
                site,
                ks: 2,
                min_blocks: None,
            },
            0,
        )
        .unwrap()
    };
    let (r0, r2) = (red(turned_post0), red(turned_post2));
    assert_eq!((r0.reads.len(), r2.reads.len()), (3, 4));
    assert_eq!(
        (r0.written, r2.written),
        ((4 * 8 * 1024) as f64, (2 * 8 * 1024) as f64)
    );
    assert_eq!(r2.reads[3], (2 * 8 * 1024) as f64);
}
