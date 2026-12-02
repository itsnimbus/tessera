#!/bin/sh
# Prints true when the latest check run of a name passed on a commit,
# else false.
# Usage: check-passed.sh <sha> <check name>
# Needs GH_TOKEN and GITHUB_REPOSITORY.
set -e
passed=$(gh api -X GET "repos/$GITHUB_REPOSITORY/commits/$1/check-runs" \
    -f check_name="$2" -f filter=latest \
    --jq '[.check_runs[] | select(.conclusion == "success")] | length')
if [ "$passed" -gt 0 ]; then echo true; else echo false; fi
