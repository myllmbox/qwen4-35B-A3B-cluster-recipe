# Qwen4-35B-A3B on two DGX Sparks

### v1: RadixArk's [NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) checkpoint + the [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter on vLLM, TP=2 over RDMA — 147 tok/s on a thinking-on request, 203 tok/s on code at one request, 1,060 at 16, 300,000-token context, 16,379,591-token KV pool

Two boxes, one model, RDMA. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active, text +
image + video in) as quantized by [RadixArk](https://huggingface.co/RadixArk): NVFP4 experts, FP8 n-gram table, everything
else bf16 — served as shipped. Drafts come from RadixArk's 5-layer DFlash2 block drafter.

One box is enough for this model — see the [one-box kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe). Two boxes
split every layer in half: about 1.5× the speed of one box on a single request, and three times the KV pool.

## Quick start

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe.git
cd qwen4-35B-A3B-cluster-recipe
./run.sh        # first run: sets the cluster up (asks for the 2nd box), downloads ~48G, syncs it, serves on :8000
```

`./stop.sh` stops both boxes. `./view.sh` shows live stats plus the RDMA proof. Requirements: two DGX Sparks with docker +
the NVIDIA container runtime, connected by their ConnectX ports (a direct cable or a switch), ssh from the head to the
worker (a password once — `setup.sh` installs a key). With the weights on both boxes a boot reaches healthy in about four
minutes.

The first run starts [`setup.sh`](setup.sh): it asks for the worker's ssh address, probes both boxes, finds the interconnect
(never the management LAN), checks the firewall without root and writes `cluster.env`. Rerun `./setup.sh` after re-cabling.
Everything model-side is in [`recipe.yaml`](recipe.yaml); the cluster flags (TP=2, ranks, rendezvous, per-box NCCL pins and
the RoCE GID index) are added by `run.sh`.

## What is in the image

`myllmbox/qwen4-35b-a3b-cluster-vllm:v1` (`sha256:3fae2631ede0674afebcf6a2cd6e9dc10b0e9789563fee150896f4c44a0ff803`) — the one-box image (vLLM main `f247de72b`, `vllm/vllm-openai:qwen4`,
with DFlash2 on Qwen4, the NVFP4 KV cache on GB10, draft depth per request, an NVFP4 copy of the output head for the drafter,
GB10 GEMM plans) plus:

1. **One-shot RoCE all-reduce** for the small per-step exchanges between the boxes: RoCEnante from
   [b12x](https://github.com/local-inference-lab/b12x) (Apache-2.0), ported to b12x's prepared-plan API; larger messages
   stay on NCCL. +9 % on a thinking-on request against NCCL alone.
2. **Both halves of each ConnectX-7 port**, NCCL on four channels, the RoCE GID index probed per box at every launch.

## Measured

Two DGX Sparks, RDMA, image v1, the shipped `recipe.yaml`.

| | two boxes (this kit) | one box ([kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe)) |
|---|---|---|
| thinking-on request (pasture), c=1: average / best 2-s | **147** / **253** tok/s | 92 / 162 |
| KV pool | **16,379,591** tokens (NVFP4) | 5,589,473 |
| prefill, 128k-token prompt | **6,646** tok/s | 5,849 |
| first token, 1k prompt | **0.21** s | 0.30 s |
| same 128k prompt again (prefix cache) | **0.21** s first token | 0.29 s |

**Throughput** (tok/s; thinking off, every stream kept busy, 100-s windows)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 203 | 345 | 505 | 633 | 720 | 914 | 1,060 |
| mixed | 160 | 278 | 445 | 585 | 657 | 840 | 1,023 |
| structured (JSON) | 153 | 247 | 399 | 506 | 593 | 756 | 890 |
| prose | 88 | 149 | 254 | 323 | 391 | 485 | 589 |

**[sparkDash](https://github.com/MiaAI-Lab/sparkDash) 2.91 Decode bench** (400 tokens, temperature 0, thinking off, aggregate
tok/s, median of 3)

| concurrent requests | code | prose |
|---:|---:|---:|
| 1 | 278 | 141 |
| 2 | 428 | 211 |
| 4 | 576 | 361 |

## Tuning

- **Thinking**: on by default (`reasoning_effort: high`). Per request: `"chat_template_kwargs": {"reasoning_effort": "low"}`
  or `"off"`.
- **Longer context**: raise `max-model-len` (the model's window is 1,048,576).
- **Fixed draft depth**: `MBX_DEPTH_MODE: "off"` drafts 7 every step.
- **NCCL only**: `VLLM_ENABLE_ROCE_ALLREDUCE: "0"`.
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` on both boxes (needs sudo, shows what it runs first):
  without it the kernel's page compactor stalls a Spark serve for 4–5 s every ~37 s.

## Credits

[Qwen](https://huggingface.co/Qwen) (the model) · [RadixArk](https://huggingface.co/RadixArk) (the NVFP4 checkpoint and
the DFlash2 drafter) · [vLLM](https://github.com/vllm-project/vllm) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ·
[b12x](https://github.com/local-inference-lab/b12x) (RoCEnante) · [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (the benchmarks)
