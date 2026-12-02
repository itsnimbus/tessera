#!/bin/sh
# Evaluates a completed CI run from main's trusted context.
# Posts the stickler PR comment and size-review labels, runs the PR
# gate checks, and creates a check run on the tested commit.
# Needs GH_TOKEN, GITHUB_REPOSITORY, GITHUB_SERVER_URL, GATE_RUN_ID,
# CI_RUN_ID, CI_RUN_ATTEMPT, CI_EVENT, CI_SHA, CHECKS_DIR, REVIEW_FILE
# and CHECK_NAME in the environment.
set -eu

repo="repos/$GITHUB_REPOSITORY"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

jobs_url="$repo/actions/runs/$CI_RUN_ID/attempts/$CI_RUN_ATTEMPT/jobs?per_page=100"
gh api --paginate "$jobs_url" \
    --jq '.jobs[] | select(.name != "report" and .name != "success")
        | "\(.name)\t\(.conclusion // "")"' >"$tmp/jobs"

changes=$(awk -F '\t' '$1 == "changes" { print $2; exit }' "$tmp/jobs")
# Draft PRs skip every job in CI.
if [ "$CI_EVENT" = pull_request ] && { [ -z "$changes" ] || [ "$changes" = skipped ]; }; then
    echo "CI skipped on draft PR."
    exit 0
fi

failed=0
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
        failed=1
        ;;
    esac
done <"$tmp/jobs"

if [ "$cancelled" -eq 1 ] && [ "$CI_EVENT" = push ]; then
    echo "Jobs cancelled on main, usually by a newer push."
    exit 0
fi

if [ "$changes" != success ]; then
    echo "changes job conclusion: ${changes:-missing}" >>"$log"
    failed=1
fi

if [ "$cancelled" -eq 1 ] && [ "$failed" -eq 0 ]; then
    if ! GITHUB_RUN_ID="$CI_RUN_ID" GITHUB_RUN_ATTEMPT="$CI_RUN_ATTEMPT" \
        tools/scripts/runner-missing.sh >>"$log" 2>&1; then
        failed=1
    fi
fi

if [ "$CI_EVENT" = pull_request ]; then
    pr=$(gh api "$repo/commits/$CI_SHA/pulls" \
        --jq "[.[] | select(.state == \"open\" and .head.sha == \"$CI_SHA\")][0].number // empty")
    if [ -n "$pr" ]; then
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
        review=''
        if [ -f "$REVIEW_FILE" ]; then
            tr ' \t' '\n\n' <"$REVIEW_FILE" |
                grep -Ex 'lint-(file-lines|crate-files|crate-lines)' |
                sort -u >"$tmp/review" || true
            if [ -s "$tmp/review" ]; then
                PR="$pr" tools/scripts/protected-label.sh <"$tmp/review" >>"$log" 2>&1 || failed=1
                review=$(tr '\n' ' ' <"$tmp/review" | sed 's/ $//')
            fi
        fi
        if ! PR="$pr" REVIEW="$review" tools/scripts/pr-gate.sh >>"$log" 2>&1; then
            failed=1
        fi
        if ! SHA="$CI_SHA" tools/scripts/pr-checks-ran.sh >>"$log" 2>&1; then
            failed=1
        fi
    fi
fi

if [ "$failed" -ne 0 ]; then
    GITHUB_RUN_ID="$CI_RUN_ID" GITHUB_JOB="success" \
        tools/scripts/run-failures.sh >>"$log" 2>&1 || true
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
    summary="CI run $CI_RUN_ID passed."
fi

gh api -X POST "$repo/check-runs" \
    -f "name=${CHECK_NAME:-ci-gate}" \
    -f "head_sha=$CI_SHA" \
    -f "status=completed" \
    -f "conclusion=$conclusion" \
    -f "details_url=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GATE_RUN_ID" \
    -f "output[title]=$title" \
    -f "output[summary]=$summary" >/dev/null

[ "$failed" -eq 0 ]
