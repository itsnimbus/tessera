#!/bin/sh
# Runs pull request checks against live GitHub state: Conventional
# Commits title, AI Co-Authored-By trailers in the body, CREDITS.md,
# protected and big-PR review labels, and pr-gate.sh.
# Needs GH_TOKEN, GITHUB_REPOSITORY, PR and SHA.
# Optional: LABEL_FILES (true/false) and REVIEW (lint-* labels).
set -eu

repo="repos/$GITHUB_REPOSITORY"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

gh api "$repo/pulls/$PR" >"$tmp/pr.json"

title=$(jq -r '.title // ""' "$tmp/pr.json")
jq -r '.body // ""' "$tmp/pr.json" >"$tmp/body.txt"
author=$(jq -r '.user.login' "$tmp/pr.json")
author_type=$(jq -r '.user.type' "$tmp/pr.json")

status=0

# Squash merges copy the title to main for release-please.
title_re='^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([^()]+\))?!?: [^[:space:]]'
if ! printf '%s\n' "$title" | grep -qE "$title_re"; then
    echo "PR title must follow Conventional Commits (for example, feat(scope): summary): $title"
    status=1
fi

if ! tools/scripts/check-coauthors.sh --message "$tmp/body.txt"; then
    status=1
fi

if ! SHA="$SHA" AUTHOR="$author" AUTHOR_TYPE="$author_type" tools/scripts/credits-check.sh; then
    status=1
fi

if [ "${LABEL_FILES:-false}" = true ]; then
    gh api --paginate "$repo/pulls/$PR/files" >"$tmp/files"
    tools/scripts/review-paths.sh <"$tmp/files" | tools/scripts/protected.sh >"$tmp/hits"
    PR="$PR" BIG_PR_LINES=5000 tools/scripts/big-pr.sh <"$tmp/files" >>"$tmp/hits"
    if [ -s "$tmp/hits" ]; then
        cat "$tmp/hits"
        PR="$PR" tools/scripts/protected-label.sh <"$tmp/hits" || status=1
    fi
fi

if ! PR="$PR" REVIEW="${REVIEW:-}" tools/scripts/pr-gate.sh; then
    status=1
fi

exit "$status"
