# Agent rules

Agents may not touch any file named `README.md`. They may, however, call scripts
that rewrite `README.md` as part of their required functionality to pass CI
checks.

## Docs

No design docs, plans or history in the repo, outside an explicit changelog. If
doc changes are required, tag @mmastrac in the PR for a follow-up doc change.

No mannered prose in comments, error messages or text. Avoid flamboyant speech
and prefer ASD-STE100 where possible. No historical commentary. Comments are
intentionally limited - code should be clearly written.

## Code

Pure Rust, apart from GPU kernels. Backends: Metal, ROCm, CUDA and CPU.

While agent-written docs are not allowed, agents may write to the structured
`maps/` directory with any pointers to future agents. These maps are
machine-readable and checked against code, and are less likely to go stale.

Excessive code duplication is strictly checked. Use macros if duplicate
detectors fire. Never change lint rules or add exceptions without a project
maintainer's _human_ approval.

Do not use strings for composing large chunks of code - use structured macros
instead.

Prefer procedural loops over functional ones when heavily nested (eg `for` and
`if` over `iter` and `map`/`filter`). Fail loudly over picking a potentially
+bad default value with patterns like `unwrap_or`.

Do not write implicit state machines. State machines should be implicit, tested
independently and pluggable.

Do not over-test. If lint flags excessive tests, assume you are over-testing and
remove tests or refactor. Do not over-index on "byte identical". Remove any
tests that are clearly dominated by other tests.

Do not ignore performance improvements because they are "within the noise floor"
or "too small to be worth it". The project lives on improvements as small as
0.5% and human must always judge whether to drop an experiment that has a
likelihood of success.

No arbitrary limits. A size limit must come from a real constraint: an index
width, a hardware limit, or a fixed device structure. Do not use "maximum size
tested" as a limit. Compute a limit that depends on the machine or the model
from the plan and the device. Crashing beyond a memory limit is not a reason to
add a hardcoded limit - fix the memory allocation strategy instead. Remove any
arbitrary limits you find that do not represent physical constraints.

When writing kernels or other code that has hardcoded constants for lanes, sizes
or other attributes, always look to see if those constants can become
runtime-adjustable knobs to allow more fine-grained tuning.

## Pull Requests

Agents are advised to open draft PRs early in their work so the maintainers can
understand which files each PR touches. Keep PR as draft until finished, then
mark as "ready for review". Do not leave as a draft once completed.

IMPORTANT: All PRs must be actively monitored. Unmonitored PRs that do not land
cleanly may be closed.

When you are ready to open a pull request, read `.agents/PULL_REQUESTS.md`.

## Code shape

`tools/scripts/stickler.sh lint` checks these, and CI fails on any breach. The
limits live in `lint.toml`.

Run `tools/scripts/install-hooks.sh` once to check formatting, these rules and
commit messages before each commit. `tools/scripts/stickler.sh fetch` adds the
style and near-copy checks to the hook.

## More Rules

Agents may find more repository information in the `.agents/` directory.
