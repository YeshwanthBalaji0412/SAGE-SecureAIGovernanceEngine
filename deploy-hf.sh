#!/usr/bin/env bash
# Deploy a commit of the GitHub repo (default: origin/main) to the Hugging Face Space.
#
#   HF_TOKEN=hf_xxx ./deploy-hf.sh            # deploy origin/main
#   HF_TOKEN=hf_xxx ./deploy-hf.sh <commit>   # deploy another commit
#   DRY_RUN=1 ./deploy-hf.sh                  # build the deploy commit and list it, push nothing
#
# GitHub Actions runs this after CI passes on main (.github/workflows/deploy-hf.yml), so a push
# to main is all it takes; run it by hand only to deploy without GitHub.
#
# Create a write token at https://huggingface.co/settings/tokens.
#
# What it does, without touching your checkout or branches:
#   1. checks the commit out in a temporary worktree;
#   2. leaves out binary files the Space would reject without LFS (Documentation/ PDFs, the demo GIF);
#   3. adds the Space configuration (YAML front matter: sdk docker, port 8501) to the top of README.md,
#      and points the README's GIF at GitHub so the Space page still shows it;
#   4. force-pushes that as a single commit to the Space's main branch. HF then builds the Dockerfile.
#
# The public Space runs bring-your-own-key: do NOT set an OPENAI_API_KEY secret on it, or every
# visitor's questions are paid by that key.

set -euo pipefail

HF_USER="yeshwanthbalaji"
HF_SPACE="sage-compliance-assistant"
GITHUB_RAW="https://raw.githubusercontent.com/YeshwanthBalaji0412/SAGE-SecureAIGovernanceEngine"
LEAVE_OUT=(Documentation docs/demo/sage-demo.gif)

if [ -z "${HF_TOKEN:-}" ] && [ -z "${DRY_RUN:-}" ]; then
  echo "ERROR: set HF_TOKEN to a Hugging Face write token (or DRY_RUN=1 to check without pushing)." >&2
  exit 1
fi

REPO="$(git rev-parse --show-toplevel)"
REF="${1:-origin/main}"
git -C "$REPO" fetch -q origin
FULL="$(git -C "$REPO" rev-parse "$REF")"
SHA="${FULL:0:7}"

TMP="$(mktemp -d)"
cleanup() { git -C "$REPO" worktree remove --force "$TMP" >/dev/null 2>&1 || true; rm -rf "$TMP"; }
trap cleanup EXIT
git -C "$REPO" worktree add -q --detach "$TMP" "$FULL"
cd "$TMP"

for p in "${LEAVE_OUT[@]}"; do
  git rm -r -q --cached --ignore-unmatch "$p"
done

{
  cat <<'EOF'
---
title: SAGE Compliance Assistant
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Policy compliance answers with word-for-word verified quotes
---

EOF
  sed "s#](docs/demo/sage-demo.gif)#](${GITHUB_RAW}/${FULL}/docs/demo/sage-demo.gif)#" README.md
} > README.hf.md
mv README.hf.md README.md
git add README.md

TREE="$(git write-tree)"
COMMIT="$(git commit-tree "$TREE" -m "SAGE ${SHA} for Hugging Face Spaces ($(date -u +%Y-%m-%dT%H:%MZ))")"

echo "Deploy commit ${COMMIT:0:7} from ${SHA}: $(git ls-tree -r --name-only "$COMMIT" | wc -l | tr -d ' ') files"
if git ls-tree -r --name-only "$COMMIT" | grep -qE '\.(pdf|gif|png|jpg|docx)$'; then
  echo "ERROR: binary files left in the deploy commit:" >&2
  git ls-tree -r --name-only "$COMMIT" | grep -E '\.(pdf|gif|png|jpg|docx)$' >&2
  exit 1
fi

if [ -n "${DRY_RUN:-}" ]; then
  git show "$COMMIT:README.md" | head -16
  echo "DRY_RUN: nothing pushed."
  exit 0
fi

# The token goes in a request header for this one command, not in a remote URL or git config.
AUTH="$(printf '%s:%s' "$HF_USER" "$HF_TOKEN" | base64 | tr -d '\n')"
# In GitHub Actions, keep the encoded token out of the log too (the raw secret is masked already)
[ -n "${GITHUB_ACTIONS:-}" ] && echo "::add-mask::${AUTH}"
git -c "http.https://huggingface.co/.extraheader=Authorization: Basic ${AUTH}" \
  push --force "https://huggingface.co/spaces/${HF_USER}/${HF_SPACE}" "${COMMIT}:refs/heads/main"

echo
echo "Pushed ${SHA}. The Space now builds the image (about 10 minutes: it downloads the injection"
echo "classifier and the spaCy model). Watch it at https://huggingface.co/spaces/${HF_USER}/${HF_SPACE}"
echo "Live at: https://${HF_USER}-${HF_SPACE}.hf.space"
