use crate::{prefill_source, trellis_source};

#[test]
fn trellis_entries() {
    for entry in [
        "dtr_prep(",
        "DTR_PRE_DEF(dtr_pre_k4_t4,",
        "DTR_PRE_DEF(dtr_pre_k4_t4s,",
        "DTR_PRE_DEF(dtr_pre_k4_t4r,",
        "DTR_PRE_DEF(dtr_pre_k4_t8,",
        "DTR_PRE_DEF(dtr_pre_k4_t8s,",
        "DTR_PRE_DEF(dtr_pre_k4_t8r,",
        "DTR_PRE_DEF(dtr_pre_k4_t16,",
        "DTR_PRE_DEF(dtr_pre_k4_t16s,",
        "DTR_PRE_DEF(dtr_pre_k4_t16r,",
        "dtr_reduce_epi(",
    ] {
        assert!(prefill_source().contains(entry), "missing {entry}");
    }
    for entry in [
        "DTR_DEF(dtr_k4_t4s,",
        "DTR_DEF(dtr_k4_t4,",
        "DTR_GEN_DEF(dtr_gen4,",
        "dtr_reduce(",
        "PTR_PMCGX_DEF(ptr_k3_pmcgx_t,",
        "PTR_PMCGX_DEF(ptr_k4_pmcgx_t,",
        "ptr_pmcgx_t(",
        "ptr_gen(",
    ] {
        assert!(trellis_source().contains(entry), "missing {entry}");
    }
}
