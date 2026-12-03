#!/usr/bin/env bash
set -euo pipefail
exec python3 - "$@" <<'PYEOF'
#!/usr/bin/env python3
"""Analyze per-layer MoE routing counts and emit balanced EP expert permutations.

Input JSON is produced by running any prompt with:
    TESSERA_DUMP_ROUTE_COUNTS=/tmp/ergo_routes.json

Usage:
    bash tools/scripts/ep-route-analyze.sh /tmp/ergo_routes.json \
        --ranks 4 --dense-layers 1 --out /tmp/ergo_ep_lpt4.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def contiguous_perm(e: int) -> list[int]:
    return list(range(e))


def mod_perm(e: int, ranks: int) -> list[int]:
    out: list[int] = []
    for r in range(ranks):
        out.extend(range(r, e, ranks))
    return out


def snake_perm(scores: Sequence[float], ranks: int) -> list[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    bins: list[list[int]] = [[] for _ in range(ranks)]
    period = 2 * ranks
    for i, idx in enumerate(order):
        pos = i % period
        b = pos if pos < ranks else period - 1 - pos
        bins[b].append(idx)
    return [idx for b in bins for idx in b]


def lpt_card_perm(weights: Sequence[float], ranks: int) -> list[int]:
    """Cardinality-constrained Longest-Processing-Time (LPT) packing into `ranks` equal bins."""
    e = len(weights)
    cap = e // ranks
    order = sorted(range(e), key=lambda i: (-weights[i], i))
    bins: list[list[int]] = [[] for _ in range(ranks)]
    loads = [0.0] * ranks
    for idx in order:
        best = min((r for r in range(ranks) if len(bins[r]) < cap), key=lambda r: (loads[r], r))
        bins[best].append(idx)
        loads[best] += weights[idx]
    return [idx for b in bins for idx in b]


def eval_scheme(
    counts: list[list[int]], perms: list[list[int]], ranks: int
) -> tuple[float, float, float]:
    """Returns (total_mean_tokens, total_max_tokens, skew_ratio)."""
    tot_mean = 0.0
    tot_max = 0.0
    for row, perm in zip(counts, perms):
        e = len(row)
        chunk = e // ranks
        rank_loads = [sum(row[old] for old in perm[r * chunk : (r + 1) * chunk]) for r in range(ranks)]
        tot_mean += sum(rank_loads) / ranks
        tot_max += max(rank_loads)
    skew = (tot_max - tot_mean) / tot_mean if tot_mean > 0 else 0.0
    return tot_mean, tot_max, skew


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dump", type=Path, help="Path to TESSERA_DUMP_ROUTE_COUNTS JSON")
    ap.add_argument("--ranks", type=int, default=4, help="Number of EP ranks (default: 4)")
    ap.add_argument(
        "--dense-layers",
        type=int,
        default=1,
        help="Leading dense layers before first MoE layer (default: 1 for Ergo)",
    )
    ap.add_argument(
        "--source",
        choices=["prefill", "decode"],
        default="prefill",
        help="Which count matrix to pack on (default: prefill)",
    )
    ap.add_argument(
        "--scheme",
        choices=["lpt", "mod", "bias"],
        default="lpt",
        help="Permutation scheme to write to --out (default: lpt)",
    )
    ap.add_argument("--out", type=Path, help="Optional output path for TESSERA_EXPERT_PERM JSON")
    args = ap.parse_args()

    data = json.loads(args.dump.read_text())
    ranks = args.ranks
    counts: list[list[int]] = data[f"{args.source}_counts"]
    biases: list[list[float] | None] = data.get("router_bias", [None] * len(counts))
    n_layers = len(counts)
    experts = data["experts"]
    print(
        f"Loaded {args.dump}: moe_layers={n_layers} experts={experts} top_k={data['top_k']} "
        f"prefill_tokens={data['prefill_tokens']} decode_tokens={data['decode_tokens']}"
    )

    corrs: list[float] = []
    for row, b in zip(counts, biases):
        if b is not None:
            corrs.append(pearson([float(x) for x in row], b))
    if corrs:
        mean_r = sum(corrs) / len(corrs)
        abs_r = sum(abs(x) for x in corrs) / len(corrs)
        print(
            f"router_bias vs {args.source}_count correlation across {len(corrs)} layers: "
            f"mean_r={mean_r:+.4f}  mean_|r|={abs_r:.4f}  min={min(corrs):+.4f}  max={max(corrs):+.4f}"
        )

    schemes: dict[str, list[list[int]]] = {
        "contiguous": [contiguous_perm(experts) for _ in range(n_layers)],
        "mod": [mod_perm(experts, ranks) for _ in range(n_layers)],
        "lpt": [lpt_card_perm([float(x) for x in row], ranks) for row in counts],
    }
    if any(b is not None for b in biases):
        schemes["bias"] = [
            snake_perm(b, ranks) if b is not None else mod_perm(experts, ranks) for b in biases
        ]

    base_mean, base_max, base_skew = eval_scheme(counts, schemes["contiguous"], ranks)
    base_excess = max(base_max - base_mean, 1e-9)
    print(f"\n=== EP={ranks} {args.source} load balance across {n_layers} MoE layers ===")
    print(f"{'scheme':<12} {'mean_tok':>12} {'max_tok':>12} {'excess':>12} {'skew_%':>8} {'skew_elim_%':>12}")
    for name, perms in schemes.items():
        m, mx, sk = eval_scheme(counts, perms, ranks)
        ex = mx - m
        elim = 100.0 * (1.0 - ex / base_excess)
        print(f"{name:<12} {m:>12.1f} {mx:>12.1f} {ex:>12.1f} {sk*100:>7.2f}% {elim:>11.2f}%")

    if args.out is not None:
        chosen = schemes[args.scheme]
        payload = {
            "scheme": args.scheme,
            "ranks": ranks,
            "experts": experts,
            "dense_layers": args.dense_layers,
            "layers": {str(args.dense_layers + i): perm for i, perm in enumerate(chosen)},
        }
        args.out.write_text(json.dumps(payload))
        print(f"\nWrote {args.scheme} permutation ({n_layers} layers) -> {args.out}")


if __name__ == "__main__":
    main()
PYEOF
