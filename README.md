# LogosIsLife 2x 3090 recipe for Muse 1.5 NVFP4

Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) served by vLLM across two 24 GB
RTX 3090s with no NVLink: tensor parallel 2, the NVFP4 DFlash2 drafter, BF16 KV cache, the model's
full 1,048,576-token context, and all-reduce over direct PCIe peer-to-peer on unlocked cards.

## Wins

Measured on one machine (see "Test machine") on 2026-12-18 and 2026-12-19, mostly single runs; details
and conditions are in the sections named.

- **The full 1,048,576-token context on two 3090s, with an unquantized (BF16) KV cache.** The KV pool
  is 1,238,586 tokens, 1.18x the context. ("Parameters")
- **300+ tok/s single stream on structured work:** tool calls 337, SQL 322, code 314, math 311,
  image 307, JSON 301 tok/s (suite medians). Prose 181 and narrative 176 tok/s. First token in 0.15
  to 0.4 s on short text prompts. ("Results at 1,048,576 context")
- **Long documents work.** A needle was found in prompts of 103K, 206K and 515K tokens. Once a
  document is in the prefix cache, a follow-up question starts in 0.5 s at 103K and 2.0 s at 515K.
- **About 520 tok/s total with 8 streams** (472 with 4), at the earlier 262,144 / 8 setting.
  ("Draft length and P2P comparison")
- **Direct P2P is worth 30 to 45%** on long generations and concurrent streams, and about 15% on
  prompt processing, against staging the all-reduce through host RAM.
- **Faster than the exact-INT4 recipe in all eight suite categories** at the same draft length, by 5%
  to 32%, with 0.8 GiB less weight per card. ("What NVFP4 gives over INT4 on this machine")
- **One patched vLLM file, no model conversion.** The NVFP4 checkpoint loads as Meta ships it.
- **Draft length 7 instead of Meta's documented 15:** 21% faster prose and 39 to 59% more total
  throughput with 4 to 8 streams. Short code is the exception (200 against 260 tok/s).

Limits: a prompt near the 1,048,576 limit has not been run on this recipe, two full-context requests
do not fit in the KV pool at once, decode slows to 16 tok/s behind a 515K-token prompt, and answer
quality against the BF16 checkpoint has not been measured.

## Test machine

| | |
|---|---|
| System | Dell Precision 5820 Tower, Xeon W-2245, 64 GB RAM |
| GPU 0 | EVGA RTX 3090 24 GB, x16 slot |
| GPU 1 | RTX 3090 Founders Edition 24 GB, x8 PCIe 3.0 slot |
| Link between cards | PCIe only, no NVLink |
| OS | Ubuntu 26.04.1, kernel 7.0.0-48-generic, Secure Boot off |
| NVIDIA driver | 595.112.07 open kernel modules with the P2P patch, plus gpu-unlock 2.0.0 |
| Also on the cards | the desktop and a document-conversion service (docling-serve, about 1.4 GB on GPU 0), which is why `UTIL` is 0.93 |

## GPU setup: gpu-unlock and direct P2P

Both are in place on the test machine, and every number in this README was taken with both active. Neither
is part of vLLM. The recipe was not measured on locked cards, so the size of gpu-unlock's
contribution to these numbers is not known; P2P on against off is measured (see "Wins").

### 1. gpu-unlock

`gpu-unlock` 2.0.0 is a DKMS kernel module ("Ampere pre-driver hardware unlock") that unlocks each
3090 before the NVIDIA driver loads. On a 3090 in this machine it raised an 8192x8192 BF16 matmul
from 69-71 to about 115 TFLOPS and FP16 from 58-69 to about 111; FP32 is not affected.

```bash
# build and install from the gpu-unlock source tree (installs through DKMS, firmware in /lib/firmware/gpu-unlock)
sudo make install
# enable it: add gpu_unlock.targets=all to GRUB_CMDLINE_LINUX_DEFAULT in /etc/default/grub, then
sudo update-grub && sudo reboot
# check: one "unlocked" line per card
sudo journalctl -k -b | grep 'gpu_unlock: unlocked'
dkms status | grep gpu-unlock
```

`gpu_unlock.targets` takes `all` or a comma-separated list of PCI addresses. Secure Boot is off here
(the module is unsigned). DKMS rebuilds it for each new kernel.

### 2. Direct PCIe P2P (patched NVIDIA driver)

NVIDIA's driver does not allow GPU-to-GPU copies on GeForce cards, so without this the two cards
exchange every all-reduce through system RAM. The full notes for the test machine, with rollback,
are in [docs/p2p-steps-precision-5820.md](docs/p2p-steps-precision-5820.md); the general guide is
[how-to-enable-p2p-on-nvidia-gpus](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus).
In short:

1. **32 GB BAR1 on both cards.** Firmware must give each GPU a 64-bit window large enough for it
   (Above 4G Decoding and Resizable BAR; on this Dell Precision 5820 that took a hidden MMIO High
   setting written from a UEFI shell), and each card's VBIOS must advertise a 32 GB BAR1 (the
   Founders Edition needed NVIDIA's Resizable BAR VBIOS update). Check:

   ```bash
   cat /sys/bus/pci/devices/0000:{4f,bd}:00.0/resource1_resize   # ffc0 for both
   sudo lspci -vv -s 4f:00.0 | grep 'Region 1'                   # size=32G
   ```

2. **Patched open kernel modules at exactly the installed driver version.** Here: NVIDIA's
   `open-gpu-kernel-modules` tag `595.112.07` plus aikitoria's P2P commit `97fdda09`
   ([aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules)),
   installed beside the stock modules so they can be rolled back:

   ```bash
   cd open-gpu-kernel-modules && make modules -j$(nproc)    # your checkout of the patched branch
   sudo make modules_install -j$(nproc) INSTALL_MOD_DIR=updates/nvidia-p2p
   sudo depmod -a && sudo update-initramfs -u -k $(uname -r) && sudo reboot
   ```

3. **Verify.**

   ```bash
   nvidia-smi topo -p2p r            # GPU0 <-> GPU1 must say OK
   modinfo -F filename nvidia        # .../updates/nvidia-p2p/nvidia.ko
   ```

4. **Tell the software to use it.** NCCL picks shared memory by default here; the launcher sets
   `NCCL_P2P_LEVEL=SYS` and, with `P2P=ipc` (its default when the driver reports P2P OK),
   `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`.

Raw copies on the test machine: 5.19 and 6.59 GB/s card to card, against 4.20 and 4.29 GB/s through host RAM
(GPU1 sits in a x8 Gen3 slot). A kernel update drops the patched modules without warning (the
launcher then falls back to `P2P=off` and prints a warning); a driver update causes a version
mismatch until the modules are rebuilt. Both are covered in section 6 of the notes. If VT-d is ever
enabled, add `intel_iommu=on iommu=pt` to the kernel command line.

The serving setup otherwise follows a local vLLM launcher built on the tech2wild Qwen4 recipe
([tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090)): TP=2, DFlash2 speculative decoding, 4096 batched tokens. Context and concurrency differ:
1,048,576 and 2 sequences here, 262K and 8 there.

## Launch

```bash
# stop whatever holds the GPUs first (the launcher refuses to start if either card has > 2.5 GB in use)
./run-muse-nvfp4-dflash2-tp2.sh > server.log 2>&1 &

# print the command without starting anything
DRY_RUN=1 ./run-muse-nvfp4-dflash2-tp2.sh
```

Ready when the log says the OpenAI server is accepting requests. The first start with `P2P=ipc`
compiles FlashInfer kernels (the first start took 8 min 20 s); later starts at 262,144 / 8 took 1 to
2.5 minutes. The 2026-12-19 start at 1,048,576 / 2 took 7 min 17 s from launch to accepting requests.

Smoke test:

```bash
curl -s http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5-30b-nvfp4",
  "messages": [{"role": "user", "content": "Write a haiku about two GPUs."}],
  "reasoning_effort": "low", "max_tokens": 400}'
```

## Parameters

**Launcher defaults since 2026-12-19: 1,048,576-token context (the model's limit) and 2 concurrent
requests** (`MAXLEN=1048576 MAX_SEQS=2`), giving a 1,238,586-token BF16 KV pool, 1.18x the context.
The pool holds one full-context request, not two at once. Earlier defaults: 524,288 / 2 on 2026-12-18
(pool 1,177,283) and the Qwen4 recipe's 262,144 / 8 before that (pool 1,034,303);
`MAXLEN=262144 MAX_SEQS=8` brings the original setup back.

| Setting | Qwen4 launcher (tech2wild recipe, local) | This launcher | Why |
|---|---|---|---|
| Tensor parallel | 2 | 2 | same |
| Context (`MAXLEN`) | 262144 | 1048576 | the model's limit; the BF16 KV pool covers it 1.18x |
| `MAX_SEQS` / `MAX_BATCHED` | 8 / 4096 | 2 / 4096 | fewer sequences leave more VRAM for KV (pool 1,238,586 tokens at 2, 1,034,303 at 8 with 262K context) |
| GPU memory (`UTIL`) | 0.97 (0.93 with another service on the cards) | 0.93 | weights are much smaller here, so no need to push; safe with the desktop and a small service on the cards |
| Drafter | DFlash2, `K=7` | DFlash2, `K=7` | same. Meta documents `K=15` (the drafter's block size is 16), but 7 measured better overall here; see Results |
| KV cache (`KV`) | fp8 + `--block-size 2304`, drafter KV BF16 | `auto` (BF16); `KV=fp8` optional | BF16 is Meta's vLLM default for this checkpoint and the quality-first choice; the KV pool is not tight here. `--block-size 2304` is a Qwen4 sparse-attention fix and does not apply |
| P2P (`P2P`) | `ipc` (default), `car`, `nccl`, `off` | identical | needs the patched driver, see "GPU setup" |
| Images / video | 20 / 0 | 20 / 0 (`IMAGES`, `VIDEOS`) | same; the model does accept video, set `VIDEOS=1` to allow it |
| Parsers | `qwen4` | `muse_glimmer` (tool and reasoning) | model-specific |
| Dropped flags | `--trust-remote-code`, `--engram-config.disk_offload` | not used | Qwen4-specific |
| Frontend | Rust (`VLLM_USE_RUST_FRONTEND=1`) | Python (`RUST=0`) | the Rust frontend has no `muse_glimmer` tool parser at this vLLM commit and refuses to start |
| Port / name | 8099 / `qwen4-35b-a3b-w4a16` | 8099 / `muse-glimmer-1.5-30b-nvfp4` | same port, since only one of the two fits in VRAM at a time |

Sampling defaults come from the checkpoint's `generation_config.json` (temperature 1.0, top_p 0.95,
top_k 64, Meta's recommended values). `reasoning_effort` is `low | medium | high | xhigh`, default
`xhigh`; it can be sent top-level or in `chat_template_kwargs`.

## What NVFP4 gives over INT4 on this machine

Meta ships two quantization-aware-trained 4-bit checkpoints of this model, NVFP4 and INT4. Both were
run on these cards; the INT4 one through tonyd2wild's exact-INT4 recipe
([tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090)), adapted locally to run without docker and with BF16 KV, PCIe P2P and 1,048,576 context.
That adaptation is not published, so the "Exact INT4" numbers below describe it, not the upstream
recipe as shipped. NVFP4 is the everyday server for these reasons:

- **It loads in vLLM with one patched file.** The NVFP4 checkpoint is a ModelOpt package that vLLM
  reads directly once draft PR #75696 is applied. INT4 is stored in Meta's packed `fractional_q4`
  format, which stock vLLM rejects, so it needs a conversion step plus a plugin or further vLLM patches.
- **Smaller weights.** 9.66 GiB per card for target and drafter, against 10.48 GiB for exact INT4.
- **Faster decode at the same draft length.** Same settings on both: `K=7`, `P2P=ipc`, BF16 KV.

| Greedy benchmark, `xhigh` reasoning, tok/s | NVFP4 | Exact INT4 | NVFP4 ahead by |
|---|---|---|---|
| Prose, 1.5K / 3K tokens generated | 160 / 129 | 130 / 109 | 23% / 18% |
| Code, 1.5K / 4K tokens generated | 200 / 196 | 184 / 144 | 9% / 36% |
| Prompt processing, 4.6K / 22.6K / 89.5K prompt | 1,825 / 1,875 / 1,724 | 1,760 / 1,795 / 1,665 | about 4% |

| Suite median, sampling, `low` reasoning, tok/s | NVFP4 | Exact INT4 | NVFP4 ahead by |
|---|---|---|---|
| Prose | 181 | 152 | 19% |
| Narrative | 176 | 140 | 26% |
| Code | 314 | 297 | 6% |
| Tool calls | 337 | 320 | 5% |
| Math | 311 | 254 | 22% |
| SQL | 322 | 295 | 9% |
| Image | 307 | 283 | 8% |
| JSON | 301 | 228 | 32% |
| Prompts passed | 27/28 | 25/28 | |

- **Long prompts cost the same.** Time to first token at 103K / 206K / 515K prompt tokens is
  59.5 / 134.5 / 442.6 s on NVFP4 and 61.4 / 138.8 / 444.8 s on exact INT4 (the INT4 206K and 515K
  figures were taken at draft length 15).

The NVFP4 rows of the greedy table were measured at 262,144 context and 8 sequences, the exact-INT4
rows at 1,048,576 and 2; both suite columns are at 1,048,576 and 2. All are single runs, and the suite
uses sampling, so small differences and the pass counts carry little weight.

Where NVFP4 is not ahead, or the comparison is open:

- **KV pool.** Exact INT4 got a larger BF16 pool at the same draft length and batch size: 1,347,302
  tokens against 1,238,586. Both cover the 1,048,576 context.
- **Code and tool calls at draft length 15.** Exact INT4 at `K=15` reached 353 tok/s on code and 453
  on tool calls in the suite. NVFP4 was not run through the suite at `K=15`; in the greedy benchmark
  its short code went from 200 to 260 tok/s at `K=15` while prose and concurrency got slower.
- **Answer quality.** Not measured for either. On a 3090 NVFP4 keeps its trained 4-bit weights but
  runs the MLP activations in BF16 instead of the 4 bits it was trained with (next section); exact
  INT4 runs the INT8 activations it was trained with.
- **A prompt near the limit.** Only exact INT4 has been run at 1,039,536 tokens (20.7 minutes to the
  first token).

## What "NVFP4" means on a 3090

The checkpoint is a ModelOpt `MIXED_PRECISION` package (718 quantized layers):

| Layers | Stored as | Runs on Blackwell as | Runs on a 3090 (sm_86) as |
|---|---|---|---|
| 156 MLP projections | NVFP4 (W4A4) | 4-bit weights, 4-bit activations | 4-bit NVFP4 weights, **BF16 activations** (Marlin W4A16) |
| 260 attention projections, embeddings, `lm_head` | W4A16 NVFP4 | 4-bit weights, BF16 activations | same (Marlin W4A16) |
| 250 vision attention + MLP down-proj | MXFP8 | 8-bit weights | Marlin MXFP8 |
| 50 vision MLP up-proj | W4A16 NVFP4 | 4-bit weights | same |

The 3090 has no FP4 tensor cores, so vLLM's kernel selection falls through the Blackwell-only
NVFP4 kernels to the weight-only Marlin kernel (`MarlinNvFp4LinearKernel`, listed in vLLM as "a
fallback on a W4A4-capable checkpoint"). The weights are exactly the trained NVFP4 weights; only the
MLP inputs stay in BF16 instead of being quantized to 4 bits. Meta's model card describes this mode
("Runtimes without native NVFP4 ... can serve either LLM weight format in W4A16").

If the log ever shows `NVFP4 linear falling back to the slow and unoptimized emulation backend`,
Marlin was not picked; force it with `--linear-backend marlin` (extra flags pass through the launcher).

The 4-bit KV modes (`nvfp4`, `nvfp4_swa_fp8`) are Blackwell-only and are not offered by the launcher.

## Environment

A venv of its own, so the patched model file does not touch any other vLLM install.

```bash
uv venv --python 3.12 ~/venvs/vllm-muse
VIRTUAL_ENV=~/venvs/vllm-muse uv pip install 'vllm==0.36.0rc1.dev392+g1bd35fc70' \
  --extra-index-url https://wheels.vllm.ai/1bd35fc709ccf89ba182748e3ab71e194d4b774d/cu132 \
  --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match \
  ninja nvidia-cuda-nvcc nvidia-cuda-cccl
./apply-pr75696.sh
```

- vLLM is pinned to commit `1bd35fc70`, the base of draft PR
  [#75696](https://github.com/vllm-project/vllm/pull/75696) ("Muse glimmer 1.5 -- draft changes"),
  which Meta's `GETTING_STARTED.md` names as the vLLM reference change. Stock vLLM only knows
  Muse Glimmer 1.0.
- The PR changes one file, `vllm/model_executor/models/muse_glimmer.py` (+456/-46): `ij` image
  position encoding, the quantized vision encoder, 4-bit embeddings, 1.5 video encoding. The diff
  at PR head `9a768a06` is saved in `patches/`; the stock file is in `vllm-stock-backup/`.
  `./apply-pr75696.sh --revert` undoes it. Re-run the script after reinstalling vLLM in the venv.
- torch 2.14.0+cu132, flashinfer-python 0.7.7, transformers 5.27.1, NCCL 2.30.7.
- `ninja` + `nvidia-cuda-nvcc` (CUDA 13) are there for FlashInfer's JIT, which `P2P=ipc` needs.
- Once the PR merges, a plain nightly will do and the patch step can go.

## Models

From Hugging Face, into the hub cache. The launcher looks in `HF_HUB_CACHE` (default
`~/.cache/huggingface/hub`) and picks the latest snapshot of each.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
```

| Repo | Size | Role |
|---|---|---|
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4` @ `10be8b0a` | 17.4 GB | target |
| `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` @ `29586efd` | 1.9 GB | DFlash2 drafter (5 layers, W4A16 NVFP4, block size 16) |

To use copies elsewhere, set `MODEL_DIR` / `DRAFT_DIR`. Machine-specific settings such as
`HF_HUB_CACHE=/path/to/hub` can go in a `local.env` file beside the launcher; git ignores it. The
server runs with `HF_HUB_OFFLINE=1`, so both models must be downloaded first.

## Results at 1,048,576 context (2026-12-19)

Launcher defaults: `K=7 P2P=ipc`, BF16 KV,
2 sequences, `MAX_BATCHED=4096`, `UTIL=0.93`, cards uncapped. Run with the suite from
[tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090)
(`bench/suite.py --model muse-glimmer-1.5-30b-nvfp4`: Meta's sampling, `reasoning_effort: low`); raw
output in `bench/results-1m/`. One run each.

**Long prompts** (a needle question over a generated document):

| Prompt tokens | Time to first token | Prompt processing | Decode after it | Follow-up on the cached document |
|---|---|---|---|---|
| 8,437 | 4.4 s | 1,908 tok/s | 231 tok/s | |
| 33,091 | 17.7 s | 1,872 tok/s | 170 tok/s | |
| 103,130 | 59.5 s | 1,734 tok/s | 60 tok/s | 0.49 s (102,912 cached) |
| 206,065 | 134.5 s | 1,532 tok/s | 53 tok/s | |
| 514,813 | 442.6 s | 1,163 tok/s | 16 tok/s | 2.0 s (514,560 cached) |

The needle was found in every prompt. Prompt processing falls from about 1,900 tok/s to about
1,160 tok/s as the prompt grows to 515K tokens, and decode speed falls from 231 to 16 tok/s. A
follow-up question on a document already in the prefix cache starts in 0.5 to 2 s.

**Short prompts** (28 prompts, 3 per category, single stream): 27 passed. The miss is the strict
`json_schema` prompt, which this vLLM build does not enforce.

| Category | Median tok/s | Median time to first token | Median draft acceptance |
|---|---|---|---|
| Tool calls | 337 | 0.38 s | 68.1% |
| SQL | 322 | 0.21 s | 65.3% |
| Code | 314 | 0.17 s | 62.2% |
| Math | 311 | 0.16 s | 61.7% |
| Image | 307 | 0.78 s | 65.3% |
| JSON | 301 | 0.17 s | 60.3% |
| Prose | 181 | 0.15 s | 29.7% |
| Narrative | 176 | 0.15 s | 30.8% |

These use sampling and low reasoning effort, so they are not comparable with the greedy `xhigh`
numbers in the next section.

- **VRAM.** 9.66 GiB weights + drafter per card, 0.16 GiB CUDA graphs, 11.29 GiB available for KV;
  22.0 / 21.0 GB used per card at idle, other processes on the cards included.
- **Power and heat.** The cards ran at their default limits (420 W and 350 W); GPU 1 peaked at about
  84 C. A 250 W cap
  (`sudo nvidia-smi -pl 250`) was planned for long-context work but has not been applied, so nothing
  here was measured with it.

Not tested: a prompt near the 1,048,576 limit (the adapted exact-INT4 recipe took 20.7 minutes for
1,039,536 tokens), two long
requests at once, and the draft-length and P2P comparison at this context.

## Draft length and P2P comparison (2026-12-18, 262,144 / 8)

Taken before the context was raised, at `MAXLEN=262144 MAX_SEQS=8`; not re-run at 1,048,576 / 2.
Patched-driver PCIe P2P, `UTIL=0.93`, BF16 KV, greedy (`temperature=0`),
default `xhigh` reasoning. tok/s counts all generated tokens, reasoning included. Scripts and raw
output: `bench/` (`ab.sh`, `results-ipc.txt`, `results-ab.txt`).

| Config | Prose 1.5K | Code 1.5K | Prose 3K | Code 4K | x4 total | x8 total | Prefill 22K / 90K | KV pool |
|---|---|---|---|---|---|---|---|---|
| **`K=7 P2P=ipc` (default)** | **160** | 200 | **129** | 196 | **472** | **521** | 1,875 / 1,724 | 1,034,303 |
| `K=11 P2P=ipc` | 141 | **280** | 126 | 197 | 378 | 385 | 1,849 / n.r. | 1,014,155 |
| `K=15 P2P=ipc` | 132 | 260 | 119 | **206** | 339 | 327 | 1,891 / 1,746 | 994,006 |
| `K=15 P2P=off` | 126 | 180 | 91 | 145 | 245 | 256 | 1,627 / 1,530 | 994,006 |

- **Draft length.** Mean acceptance is about 4.5 tokens at `K=15` and about 4.2 at `K=7`, so the
  longer draft mostly adds verification work. `K=7` is best for prose and much better with several
  streams; `K=11` is fastest for short single-stream code; long code runs are about equal.
- **P2P.** FlashInfer PCIe IPC over the patched driver is worth 30 to 45% on long generations and
  concurrency and about 15% on prefill, against staging through host RAM.
- **Prefill** is about 1,800 tok/s (a 90K-token prompt takes about 52 s). This is a dense 30B
  model, so it is about a third of Qwen4's prefill speed on the same cards.
- **VRAM.** 9.66 GiB weights + drafter per card, 0.66 GiB CUDA graphs, 11.3 GiB KV; about
  20.8 / 19.8 GB used in total per card at idle.
- **Checks.** Arithmetic and factual sanity prompts, 1 image (448 px) and 4 images (896 px) read
  correctly, tool call returned through the `muse_glimmer` parser with reasoning separated.
- **Heat.** 78 to 87 C at 290 to 325 W per card during the runs.
- Kernels reported by vLLM: `MarlinNvFp4LinearKernel` for the language model and drafter,
  `MarlinMxfp8LinearKernel` for the vision encoder, `ModelOptNvFp4EmbeddingMethod` for embeddings.

Not tested: `KV=fp8`, video input, `P2P=car` / `nccl`, output quality against the BF16 checkpoint.

## Credits and licenses

- The model and drafter are Meta's; their licenses are on the Hugging Face model pages.
- `patches/vllm-pr75696-muse-glimmer-1.5.diff` is vLLM draft PR
  [#75696](https://github.com/vllm-project/vllm/pull/75696) and `vllm-stock-backup/muse_glimmer.py`
  is the unmodified vLLM file it changes. Both are vLLM code under the Apache License 2.0.
- The serving approach (TP=2 with a DFlash2 drafter on two 3090s) and the benchmark suite used for the
  1,048,576-context results come from tonyd2wild's recipes: [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) and
  [tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090).
- PCIe P2P on GeForce cards: [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules)
  and the [how-to-enable-p2p-on-nvidia-gpus](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) guide.
