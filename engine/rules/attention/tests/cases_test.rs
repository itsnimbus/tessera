//! JSON lowering cases under `tests/cases` for `tessera-attention`.

use tessera_attention as _;
use tessera_kernels as _;

tessera_rule_cases::cases_test!(
    attention_cases_match,
    [
        "attend",
        "conv",
        "delta",
        "dflash_conv",
        "indexer",
        "join_rope",
        "mla_kv_scatter",
        "qsa"
    ]
);
