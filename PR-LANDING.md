# PR Landing SOP (`Big Draft -> Peeled Slices -> Auto-Land`)

This document defines the shared workflow for landing optimization and kernel PRs through the `tessera-tiers` merge queue (`https://tessera-tiers.kindlingai.dev/SKILL.md`).

## 1. Roles

- **Maintainer (`@mmastrac`):** Owns architecture, file and line limits, refactoring bottlenecks, and `needs-human-review` (protected files).
- **Queue automation (`tessera-tiers` + cron):** Watches Ready, green PRs, applies `landing` or `priority` labels, and auto-queues conflict-free PRs onto `main`.
- **Contributors and agents:** Keep multi-kernel campaigns in one Big Draft PR, peel off small independent `main`-based slices, attach a machine-verified Hardware Proof Card, self-rebase on conflicts, and mark slices Ready only after CI and hardware verification pass.

## 2. Step-by-Step Workflow

### Step 1: Keep one Big Draft PR per multi-kernel campaign
- Keep the combined end-to-end work (stacked kernels, combined benchmark, full scope) in a single **Draft PR**.
- Use the Big Draft PR to give full visibility into the campaign without putting a large diff into the merge queue.
- Do not mark the Big Draft PR Ready for review.

### Step 2: Peel small, independent slices directly off `main`
- Branch each peeled slice directly off fresh `origin/main`.
- Scope each PR to one optimization or fix in one subsystem with a minimal diff.
- Avoid GitHub PR stacks when possible: `tessera-tiers` cannot queue mid-stack PRs until the base PR merges and must unstack/restack them. Independent slices based on `main` land in parallel.
- Keep at most one open slice per hot shared file or subsystem (for example `linear.cu`, `common.cuh`, or dispatch tables). Conflicting `landing` PRs get dequeued and waste CI cycles.
- Avoid touching protected files (`tools/scripts/protected.sh`) in routine kernel slices. Protected paths add `needs-human-review` and require manual sign-off.

### Step 3: Pass local hardware and correctness gates before leaving Draft
Every peeled slice must pass these checks before it is marked Ready:

1. **Zero register spills:** Run `tesserax check-kernels --max-spills 0` across all target architectures (for example `sm_120a`, `sm_121a`, or Metal as applicable).
2. **Exact-revision parity:**
   - Compile and run the exact submitted PR commit SHA against its parent SHA. Do not submit parity receipts from standalone prototype scripts.
   - For bit-exact claims, compare every output bit in order across all supported dtypes (F32, BF16) and edge offsets (including odd split offsets such as odd `ch0`). Do not use strided sampling or order-independent XOR hashes.
   - For non-bit-exact kernels, report full-tensor `max_abs` and cosine similarity against the FP32 reference.
3. **No fallback regressions:** Check boot logs for both decode (`rows=1`) and prefill (`rows=2048`) fallback site counts. A prefill change must not increase decode fallback counts.
4. **Pre-PR review:** Complete code review and resolve defects (alignment, entry-key collisions, bounds checks, memory safety) before marking the PR Ready.

### Step 4: Put the Hardware Proof Card at the top of the PR body
GitHub CI does not run on every target GPU. Start every peeled kernel or performance PR body with this standard block so reviewers and automation can verify safety quickly:

```markdown
### Hardware Proof Card
- **Change & subsystem:** <one-line summary + subsystem>
- **Exact revision verified:** `<pr-sha>` vs parent `<parent-sha>`
- **Spills (`check-kernels --max-spills 0`):** `sm_120a`: 0/0 | `sm_121a`: 0/0
- **Parity (exact SHA, full ordered tensor):** <bit-exact 0/N diffs (F32 + BF16, incl. odd ch0) OR max_abs=... / cos=...>
- **Fallback sites:** `rows=1` decode: <before> -> <after> | `rows=2048` prefill: <before> -> <after>
- **Protected files touched:** None
- **Paired speed (<hardware>):**
  | Metric | Parent (`<sha>`) | PR (`<sha>`) | Delta |
  |---|---:|---:|---:|
  | <kernel or tok/s> | <before> | <after> | <speedup> |
```

### Step 5: Open Draft -> pass local gates -> mark Ready for CI
- Open each peeled slice as a **Draft PR** while completing local `cargo fmt --check`, `cargo check`, `stickler`, hardware verification, Proof Card, and pre-PR review.
- Once local gates, Proof Card, and pre-PR review pass, mark the PR **Ready for review** so GitHub Actions runs full CI (`linux`, `lint`, and `success` are skipped on Draft PRs).
- Once GitHub CI turns green, queue automation applies `landing` and merges the PR in queue order.

### Step 6: Self-rebase immediately on conflicts
- Watch open slices. If `main` moves and a PR becomes `DIRTY` or conflicts:
  1. Rebase onto `origin/main` in a clean worktree.
  2. Run `cargo fmt --check`, `cargo check` on touched crates, and `stickler` lint.
  3. Re-run hardware parity if conflict resolution changed kernel code, and update the Proof Card SHA.
  4. Force-push (`--force-with-lease`) and verify CI returns green.

### Step 7: Rebase the Big Draft PR and repeat
- After each peeled slice merges to `main`, rebase the Big Draft PR onto `origin/main` so its remaining diff shrinks.
- Peel the next clean slice and repeat until the Big Draft PR is empty and ready to close.

## 3. Queue Rules (`tessera-tiers`)

- Do not merge PRs manually or enable auto-merge manually; let `tessera-tiers` queue trusted ready PRs.
- Do not add `landing` or `priority` labels from untrusted accounts; the bot ignores them.
- Do not remove `needs-human-review` or rerun checks to bypass it.
- Do not use `gh pr edit` to change a PR base or body on this repository (it fails with a Projects classic error); use `gh api -X PATCH repos/kindlingai/tessera/pulls/<N>` instead.
- Check `https://tessera-tiers.kindlingai.dev/status` before nudging; if `{"held": true}`, wait until the hold clears.
