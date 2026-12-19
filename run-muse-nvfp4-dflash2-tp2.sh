#!/bin/bash
# LogosIsLife 2x 3090 recipe for Muse 1.5 NVFP4: Muse Glimmer 1.5 30B, NVFP4 checkpoint, tensor parallel 2 with the NVFP4 DFlash2 drafter.
# Serving setup after the tonyd2wild/tech2wild Qwen4 recipe (https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090):
# TP=2, DFlash2 drafting, 4096 batched tokens, PCIe P2P all-reduce. See README.md here.
# Context and concurrency: 1,048,576 (the model limit) / 2 seqs since 2026-12-19; 524K / 2 on 2026-12-18; the Qwen4 recipe used 262K / 8
# (the K and P2P comparison in README.md was run at 262K / 8: MAXLEN=262144 MAX_SEQS=8 reproduces it; the
# 1,048,576 results are in README.md, "Results at 1,048,576 context").
#
# Runs in its own venv ~/venvs/vllm-muse (vLLM 0.36.0rc1.dev392+g1bd35fc70 + draft PR #75696 for Muse Glimmer 1.5,
# applied by ./apply-pr75696.sh). Set VENV to use another one.
# Machine-specific settings (for example HF_HUB_CACHE=/path/to/hub) can go in ./local.env, which git ignores.
#
# env: K=7 MAXLEN=1048576 UTIL=0.93 MAX_SEQS=2 MAX_BATCHED=4096 KV=auto|fp8 PORT=8099
#      P2P=ipc|car|nccl|off JIT=0|1 IMAGES=20 VIDEOS=0 NAME=muse-glimmer-1.5-30b-nvfp4
#      MODEL_DIR=... DRAFT_DIR=... FORCE=1 (skip the busy-GPU check) DRY_RUN=1 (print the command, start nothing)
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ -f "$HERE/local.env" ] && { set -a; . "$HERE/local.env"; set +a; }
VENV=${VENV:-$HOME/venvs/vllm-muse}
HUB=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
snap() { ls -d "$HUB/models--meta-models--$1"/snapshots/*/ 2>/dev/null | tail -1; }
MODEL_DIR=${MODEL_DIR:-$(snap Muse-Glimmer-1.5-30B-NVFP4)}
DRAFT_DIR=${DRAFT_DIR:-$(snap Muse-Glimmer-1.5-30B-NVFP4-assistant)}
MODEL_DIR=${MODEL_DIR%/}; DRAFT_DIR=${DRAFT_DIR%/}
NAME=${NAME:-muse-glimmer-1.5-30b-nvfp4}
PORT=${PORT:-8099}
# Draft tokens per step. 7 is the Qwen4 recipe's value and measured best overall here (2026-12-18, bench/):
# best prose and far better concurrent throughput. The drafter's block size is 16, so Meta documents K=15,
# but only ~4.5 of 15 drafts are accepted. K=11 is fastest for short single-stream code.
K=${K:-7}

# --- preflight -------------------------------------------------------------------------------------------------
[ -x "$VENV/bin/vllm" ] || { echo "no vLLM in $VENV (see README.md, 'Environment')" >&2; exit 1; }
grep -q use_ij_pos_encoding "$VENV"/lib/python3.12/site-packages/vllm/model_executor/models/muse_glimmer.py \
  || { echo "vLLM in $VENV lacks the Muse Glimmer 1.5 patch: run ./apply-pr75696.sh" >&2; exit 1; }
[ -f "$MODEL_DIR/config.json" ] || { echo "no model at '$MODEL_DIR' (download it, or set HF_HUB_CACHE or MODEL_DIR; see README.md, 'Models')" >&2; exit 1; }
[ -f "$DRAFT_DIR/config.json" ] || { echo "no drafter at '$DRAFT_DIR' (set DRAFT_DIR)" >&2; exit 1; }

# KV cache. auto = BF16, Meta's default for this checkpoint on vLLM and the quality-first choice.
# fp8 = about twice the KV pool; the drafter's own KV stays BF16, as in the Qwen4 recipe.
# Not used: nvfp4_swa_fp8 (Blackwell only), and the Qwen4 recipe's --block-size 2304 (a Qwen4 sparse-attention fix).
KV_ARGS=(); DRAFT_KV=""
case "${KV:-auto}" in
  auto) KV_ARGS=(--kv-cache-dtype auto);;
  fp8)  KV_ARGS=(--kv-cache-dtype fp8); DRAFT_KV=',"kv_cache_dtype":"bfloat16"';;
  *) echo "KV must be auto|fp8" >&2; exit 1;;
esac

# P2P: off  = all-reduce staged through host RAM
#      nccl = NCCL over PCIe P2P; car = same + vLLM custom all-reduce; ipc = same + FlashInfer PCIe IPC all-reduce
# (P2P needs the patched driver, see README.md 'GPU setup'; check: nvidia-smi topo -p2p r)
# default: ipc (fastest in the tests, see README.md) if the driver reports P2P OK, otherwise off
if [ -z "${P2P:-}" ]; then
  if nvidia-smi topo -p2p r | grep -qE 'GPU0.*X.*OK'; then P2P=ipc; else P2P=off; echo "WARNING: GPU P2P not available, using host RAM (see README.md, 'GPU setup')" >&2; fi
fi
CAR_ARGS=()
case "$P2P" in
  off)  export NCCL_P2P_DISABLE=1 NCCL_CUMEM_ENABLE=0; CAR_ARGS=(--disable-custom-all-reduce);;
  nccl) export NCCL_P2P_LEVEL=SYS; CAR_ARGS=(--disable-custom-all-reduce);;
  car)  export NCCL_P2P_LEVEL=SYS;;
  ipc)  export NCCL_P2P_LEVEL=SYS VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1;;
  *) echo "P2P must be off|nccl|car|ipc" >&2; exit 1;;
esac
# JIT=1 (implied by P2P=ipc): let FlashInfer compile kernels, with the venv's ninja + CUDA 13 nvcc (apt's 12.4 is too old)
if [ "${JIT:-0}" = 1 ] || [ "$P2P" = ipc ]; then
  export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
  export PATH=$VENV/bin:$CUDA_HOME/bin:$PATH
fi
# Python frontend: the Rust frontend (used by the Qwen4 launcher) has no muse_glimmer tool parser as of 1bd35fc70.
export HF_HUB_OFFLINE=1 VLLM_USE_RUST_FRONTEND=${RUST:-0}

CMD=("$VENV/bin/vllm" serve "$MODEL_DIR"
  --served-model-name "$NAME"
  --tensor-parallel-size 2 "${CAR_ARGS[@]}"
  --max-model-len "${MAXLEN:-1048576}" --gpu-memory-utilization "${UTIL:-0.93}"
  --max-num-batched-tokens "${MAX_BATCHED:-4096}" --max-num-seqs "${MAX_SEQS:-2}"
  --limit-mm-per-prompt "{\"image\":${IMAGES:-20},\"video\":${VIDEOS:-0}}"
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":$K$DRAFT_KV}"
  "${KV_ARGS[@]}"
  --host 127.0.0.1 --port "$PORT" "$@")

if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "# P2P=$P2P KV=${KV:-auto} K=$K"; env | grep -E '^(NCCL_|VLLM_|CUDA_HOME|HF_HUB_OFFLINE)' | sort
  printf '%q ' "${CMD[@]}"; echo; exit 0
fi

# Both cards must be free: this model and the Qwen4 server cannot be loaded at the same time.
if [ "${FORCE:-0}" != 1 ]; then
  for g in 0 1; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    [ "${used:-0}" -gt 2500 ] && { echo "GPU$g is busy (${used} MiB used). Stop the other model server first, or set FORCE=1." >&2; exit 1; }
  done
fi
if ss -ltn 2>/dev/null | grep -q "127.0.0.1:$PORT "; then echo "port $PORT is already in use (set PORT=...)" >&2; exit 1; fi

echo "starting $NAME on 127.0.0.1:$PORT  DFlash2 k=$K KV=${KV:-auto} P2P=$P2P util=${UTIL:-0.93} seqs=${MAX_SEQS:-2} ctx=${MAXLEN:-1048576}" >&2
exec "${CMD[@]}"
