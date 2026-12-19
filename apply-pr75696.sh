#!/bin/bash
# Apply vLLM draft PR #75696 ("Muse glimmer 1.5 -- draft changes", head 9a768a06, base 1bd35fc70) to the Muse venv.
# One file changes: vllm/model_executor/models/muse_glimmer.py. The stock copy is kept in ./vllm-stock-backup.
# Safe to re-run. Re-run it after reinstalling vllm in the venv. Undo: ./apply-pr75696.sh --revert
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
VENV=${VENV:-$HOME/venvs/vllm-muse}
SP=$VENV/lib/python3.12/site-packages
F=$SP/vllm/model_executor/models/muse_glimmer.py
DIFF=$HERE/patches/vllm-pr75696-muse-glimmer-1.5.diff
[ -f "$F" ] || { echo "no vLLM in $VENV" >&2; exit 1; }
if [ "${1:-}" = --revert ]; then
  cp "$HERE/vllm-stock-backup/muse_glimmer.py" "$F"; echo "restored stock muse_glimmer.py"; exit 0
fi
if grep -q use_ij_pos_encoding "$F"; then echo "already applied"; exit 0; fi
mkdir -p "$HERE/vllm-stock-backup"; cp "$F" "$HERE/vllm-stock-backup/muse_glimmer.py"
cd "$SP"
patch -p1 --dry-run < "$DIFF" >/dev/null || { echo "patch does not apply: this vLLM is not at the PR's base (1bd35fc70)" >&2; exit 1; }
patch -p1 < "$DIFF"
echo "applied PR #75696 to $F"
