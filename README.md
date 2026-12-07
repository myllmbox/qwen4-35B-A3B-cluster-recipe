# Qwen4-35B-A3B on two DGX Sparks

### v1.1: [uncensored](https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-NVFP4) by default, the original NVFP4 and Qwen's FP8 one line away, faster prefill — TP=2 over RDMA

Two boxes, one model, RDMA. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active, text +
image + video in), served as shipped. Drafts come from RadixArk's 5-layer
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter. Pick the checkpoint with the `model:` line
in `recipe.yaml`:

| `model:` | size | |
|---|---|---|
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` (default) | 47G | RadixArk's NVFP4 with [benthecarman](https://huggingface.co/benthecarman)'s uncensoring merged into 100 attention tensors |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 47G | the original: NVFP4 experts, FP8 n-gram table, everything else bf16 |
| `Qwen/Qwen4-35B-A3B-FP8` | 60G | Qwen's own FP8 weights |

One box is enough for this model — see the [one-box kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe). Two boxes
split every layer in half: about 1.5× the speed of one box on a single request, and three times the KV pool.

## Quick start

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe.git
cd qwen4-35B-A3B-cluster-recipe
./run.sh        # first run: sets the cluster up (asks for the 2nd box), downloads ~48G (FP8: ~61G), syncs it, serves on :8000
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

`myllmbox/qwen4-35b-a3b-cluster-vllm:v1.1` (`sha256:732539217e244bad7829faee8316187c5e810d5011252fd6f92c609ade58d2ee`) — the one-box image (vLLM main `f247de72b`, `vllm/vllm-openai:qwen4`,
with DFlash2 on Qwen4, the NVFP4 KV cache on GB10, draft depth per request, an NVFP4 copy of the output head for the drafter,
GB10 GEMM plans for the model and the drafter, the fused hyper-connection kernel on GB10 for 7–9 % faster prefill) plus:

1. **One-shot RoCE all-reduce** for the small per-step exchanges between the boxes: RoCEnante from
   [b12x](https://github.com/local-inference-lab/b12x) (Apache-2.0), ported to b12x's prepared-plan API; larger messages
   stay on NCCL. +9 % on a thinking-on request against NCCL alone.
2. **Both halves of each ConnectX-7 port**, NCCL on four channels, the RoCE GID index probed per box at every launch.

## Measured

Two DGX Sparks, RDMA, image v1.1, the shipped `recipe.yaml` (uncensored NVFP4).

| | two boxes (this kit) | one box ([kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe)) |
|---|---|---|
| thinking-on request (pasture), c=1: average / best 2-s | **142** / **264** tok/s | 97 / 185 |
| KV pool | **16,421,428** tokens (NVFP4) | 5,587,500 |
| prefill, 128k-token prompt | **7,244** tok/s | 6,311 |
| first token, 1k prompt | **0.20** s | 0.29 s |
| same 128k prompt again (prefix cache) | **0.20** s first token | 0.28 s |
| code planted in a 30k context, read back | right from a fresh and a cached context | same |

**Throughput** (tok/s; thinking off, every stream kept busy, 100-s window after a 20-s warm-up)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 199 | 331 | 487 | 615 | 695 | 897 | 1,027 |
| mixed | 124 | 266 | 428 | 571 | 655 | 826 | 986 |
| structured (JSON) | 145 | 239 | 387 | 496 | 578 | 739 | 865 |
| prose | 85 | 143 | 235 | 317 | 380 | 473 | 573 |

**[sparkDash](https://github.com/MiaAI-Lab/sparkDash) 2.91 Decode bench** (400 tokens, temperature 0, thinking off, aggregate
tok/s, median of 3)

| concurrent requests | code | prose |
|---:|---:|---:|
| 1 | 263 | 135 |
| 2 | 393 | 211 |
| 4 | 567 | 345 |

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
