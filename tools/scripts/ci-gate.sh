#!/bin/sh
# Evaluates pull request checks and completed CI runs from main's
# trusted context. Posts the stickler comment, review labels, and the
# GitHub App check run on the tested commit.
# Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_SERVER_URL, GATE_RUN_ID,
# CI_EVENT, CI_SHA, CHECKS_DIR, REVIEW_FILE and CHECK_NAME.
# Optional: CHECKS_TOKEN, PR_NUMBER, PR_ACTION, CI_RUN_ID,
# CI_RUN_ATTEMPT, POST_COMMENT.
set -eu

repo="repos/$GITHUB_REPOSITORY"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

pr="${PR_NUMBER:-}"
pr_action="${PR_ACTION:-}"
ci_run_id="${CI_RUN_ID:-}"
ci_attempt="${CI_RUN_ATTEMPT:-1}"
post_comment="${POST_COMMENT:-false}"

label_files=false
case "$pr_action" in
opened | reopened | synchronize | ready_for_review | workflow_run | workflow_dispatch)
    label_files=true
    ;;
esac

# Verify the PR is still open, non-draft, and at CI_SHA before acting.
if [ -n "$pr" ]; then
    pr_state=$(gh api "$repo/pulls/$pr" --jq '[.state, (.draft | tostring), .head.sha] | join(" ")')
    read -r state draft head_sha <<EOF
$pr_state
EOF
    if [ "$state" != open ] || [ "$draft" = true ] || [ "$head_sha" != "$CI_SHA" ]; then
        echo "PR #$pr is not open and ready at $CI_SHA (state=$state draft=$draft head=$head_sha)."
        exit 0
    fi
fi

# pull_request_target before CI completes: give fast PR feedback only.
if [ -z "$ci_run_id" ]; then
    [ -n "$pr" ] || exit 0
    PR="$pr" SHA="$CI_SHA" LABEL_FILES="$label_files" REVIEW="" tools/scripts/pr-checks.sh
    exit 0
fi

jobs_url="$repo/actions/runs/$ci_run_id/attempts/$ci_attempt/jobs?per_page=100"
gh api --paginate "$jobs_url" \
    --jq '.jobs[] | select(.name != "report" and .name != "success")
        | "\(.name)\t\(.conclusion // "")"' >"$tmp/jobs"

changes=$(awk -F '\t' '$1 == "changes" { print $2; exit }' "$tmp/jobs")
# Draft PRs skip every job in CI.
if [ "$CI_EVENT" = pull_request ] && { [ -z "$changes" ] || [ "$changes" = skipped ]; }; then
    echo "CI skipped on draft PR."
    exit 0
fi

# Closed or superseded PRs do not receive a check run.
if [ "$CI_EVENT" = pull_request ] && [ -z "$pr" ]; then
    echo "No open PR at $CI_SHA."
    exit 0
fi

ci_failed=0
cancelled=0
log="$tmp/summary.txt"
: >"$log"
tab=$(printf '\t')
while IFS="$tab" read -r name conclusion; do
    [ -n "$name" ] || continue
    case "$conclusion" in
    success | skipped) ;;
    cancelled) cancelled=1 ;;
    *)
        printf '%s: %s\n' "$name" "${conclusion:-incomplete}" >>"$log"
        ci_failed=1
        ;;
    esac
done <"$tmp/jobs"

if [ "$CI_EVENT" = push ] && { [ "$cancelled" -eq 1 ] || [ -z "$changes" ]; }; then
    echo "Jobs cancelled on main, usually by a newer push."
    exit 0
fi

if [ "$changes" != success ]; then
    echo "changes job conclusion: ${changes:-missing}" >>"$log"
    ci_failed=1
fi

if [ "$cancelled" -eq 1 ] && [ "$ci_failed" -eq 0 ]; then
    if ! GITHUB_RUN_ID="$ci_run_id" GITHUB_RUN_ATTEMPT="$ci_attempt" \
        tools/scripts/runner-missing.sh >>"$log" 2>&1; then
        ci_failed=1
    fi
fi

failed=$ci_failed

if [ "$CI_EVENT" = pull_request ] && [ -n "$pr" ]; then
    if [ "$post_comment" = true ]; then
        set -- "$CHECKS_DIR"/*.json
        if [ -e "$1" ]; then
            if stickler render "$@" --markdown "$tmp/checks.md" \
                "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/blob/$CI_SHA" >>"$log" 2>&1; then
                PR="$pr" tools/scripts/pr-comment.sh "$tmp/checks.md" >>"$log" 2>&1 || true
            else
                echo "Could not render check reports." >>"$log"
                failed=1
            fi
        fi
    fi
    review=''
    if [ -f "$REVIEW_FILE" ]; then
        tr ' \t' '\n\n' <"$REVIEW_FILE" |
            grep -Ex 'lint-(file-lines|crate-files|crate-lines)' |
            sort -u >"$tmp/review" || true
        if [ -s "$tmp/review" ]; then
            if [ "$label_files" = true ]; then
                PR="$pr" tools/scripts/protected-label.sh <"$tmp/review" >>"$log" 2>&1 || failed=1
            fi
            review=$(tr '\n' ' ' <"$tmp/review" | sed 's/ $//')
        fi
    fi
    if ! PR="$pr" SHA="$CI_SHA" LABEL_FILES="$label_files" REVIEW="$review" \
        tools/scripts/pr-checks.sh >>"$log" 2>&1; then
        failed=1
    fi
fi

if [ "$ci_failed" -ne 0 ]; then
    GITHUB_RUN_ID="$ci_run_id" GITHUB_JOB="success" \
        tools/scripts/run-failures.sh >>"$log" 2>&1 || true
fi

if [ "$failed" -ne 0 ]; then
    conclusion=failure
    title="CI checks did not pass"
else
    conclusion=success
    title="All CI checks passed"
fi

if [ -s "$log" ]; then
    cat "$log"
    summary=$(head -c 60000 "$log")
else
    summary="CI run $ci_run_id passed."
fi

if [ -z "${CHECKS_TOKEN:-}" ]; then
    echo "CHECKS_TOKEN is required to post the check run." >&2
    exit 1
fi

GH_TOKEN="$CHECKS_TOKEN" gh api -X POST "$repo/check-runs" \
    -f "name=${CHECK_NAME:-success}" \
    -f "head_sha=$CI_SHA" \
    -f "status=completed" \
    -f "conclusion=$conclusion" \
    -f "details_url=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GATE_RUN_ID" \
    -f "output[title]=$title" \
    -f "output[summary]=$summary" >/dev/null

[ "$failed" -eq 0 ]
