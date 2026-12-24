#!/usr/bin/env bash
# Commit appended fx-1m/track/ data and push, rebasing before each push (other jobs also push to main).
# Refuses to commit anything outside fx-1m/track/, and refuses changes that are not pure appends.
set -euo pipefail
TRACK=fx-1m/track

outside="$(git status --porcelain --untracked-files=all | awk '{print $2}' | grep -v "^${TRACK}/" || true)"
if [ -n "$outside" ]; then
  echo "ERROR: changes outside ${TRACK}/:"; echo "$outside"; exit 2
fi
if git status --porcelain --untracked-files=all -- "$TRACK" | grep -q '^.D\|^D'; then
  echo "ERROR: a track file was deleted"; exit 2
fi
for f in $(git diff --name-only -- "$TRACK"); do
  n="$(git show "HEAD:$f" | wc -l)"
  if [ "$n" -gt 0 ] && ! diff <(git show "HEAD:$f") <(head -n "$n" "$f") >/dev/null; then
    echo "ERROR: $f was modified, not only appended"; exit 2
  fi
done

git add -- "$TRACK"
if git diff --cached --quiet; then
  echo "No change. No commit."; exit 0
fi
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit -q -m "FX 1M track record: daily mark"

branch="${GITHUB_REF_NAME:-$(git rev-parse --abbrev-ref HEAD)}"
for attempt in 1 2 3 4; do
  if ! git pull --rebase -q origin "$branch"; then
    echo "Rebase failed (conflict). Aborting rebase."; git rebase --abort || true; exit 2
  fi
  if git push -q origin "HEAD:$branch"; then
    echo "Pushed."; exit 0
  fi
  echo "Push attempt $attempt failed; retrying after rebase."
  sleep $((attempt * 3))
done
echo "ERROR: push failed after 4 attempts"; exit 2
