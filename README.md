# Week 5-6: Inference Optimization Deep Dive

## What We Built

Compared 3 inference setups for a customer support chatbot LLM backend:

| Setup | Description | Hardware |
|---|---|---|
| **Setup 1** | Baseline — fp32, single prompt, HF generate | Any CPU |
| **Setup 2** | Optimized — int8 quantization + batch=4 | Any CPU |
| **Setup 3** | vLLM server (documented in `vllm_example.py`) | Linux + NVIDIA GPU |

---

## Benchmark Results

*(Run `python run_comparison.py` to populate)*

| Setup | Avg Latency (ms/prompt) | Throughput (prompts/s) | Peak Memory (MB) |
|---|---:|---:|---:|
| Setup 1 — Baseline (fp32, batch=1) | 5418.1 | 0.18 | 452.1 |
| Setup 2 — int8 quantized, batch=4 | 1276.9 | 0.78 | 384.6 |
| Setup 3 — vLLM (Linux+GPU, estimated) | ~50–200 | ~100–500 | GPU VRAM |

**Setup 2 vs Setup 1: 76.4% lower latency, 4.3x higher throughput, 15% less memory.**

---

## Key Concepts

### KV Caching

Each transformer layer computes **keys (K)** and **values (V)** for every input token during attention. Without caching, generating each new token requires recomputing K,V for all previous tokens — this is O(n²) compute.

**KV cache** stores those K,V tensors after the first pass and reuses them. Each new token only needs to compute K,V for itself, then attend to the cached past — reducing to **O(n) per new token**.

Memory cost formula:
```
num_layers × seq_len × hidden_dim × 2 (K + V) × bytes_per_element
```
For DialoGPT-small (12 layers, 768 hidden, fp32, seq=256):
`12 × 256 × 768 × 2 × 4 bytes ≈ 47 MB`

---

### Continuous Batching

**Static batching** (standard HF):
1. Collect N requests into a batch
2. Run them all together
3. Wait for the **longest** sequence to finish before accepting new requests
4. GPU idles while short sequences have already finished but the batch isn't done

GPU utilization: **30–50%**

**Continuous batching** (vLLM):
1. Run a batch
2. As soon as **any single sequence** finishes, immediately insert a new request into that slot
3. GPU never waits — always processing real work

GPU utilization: **80–95%**  
Result: **3–10x higher throughput** at the same per-request latency.

---

### PagedAttention

Standard HF allocates KV cache as **one contiguous memory block per sequence** at the maximum possible length. Since sequences vary in length, up to **60–80% of that memory is wasted** from fragmentation.

**PagedAttention** (vLLM) borrows from OS virtual memory:
- KV cache is divided into fixed-size **pages** (e.g., 16 tokens each)
- Pages are allocated **on demand** as the sequence grows
- Pages can be **shared** across requests (useful for prefix caching)
- Near-zero memory waste → supports **2–4x more concurrent sequences** on the same GPU

---

## Trade-offs

| | Setup 1 | Setup 2 | Setup 3 (vLLM) |
|---|---|---|---|
| **Latency (1 request)** | Slowest | Moderate | Fastest |
| **Throughput** | Low | Medium | High (10–100x) |
| **Setup complexity** | None | Low | High |
| **Hardware** | Any CPU | Any CPU | Linux + GPU |
| **Memory footprint** | High (fp32) | Lower (int8) | GPU VRAM |
| **Quality risk** | None | Minimal | Depends on quant |
| **Best for** | Dev/testing | CPU production | GPU production |

---

## When to Use Each

**Setup 1 — Baseline**  
Local development, testing logic, no optimization needed. Never deploy this to production under real load.

**Setup 2 — Quantized + Batch**  
CPU-only production with light-to-moderate traffic (under ~100 req/min). Good enough for early freelance projects and demos. Uses what you already know from Week 3.

**Setup 3 — vLLM**  
GPU production server with real traffic (100+ req/min). Latency-sensitive APIs. Any company running LLMs at scale uses something like this. This is the industry standard.

---

## How to Run

```bash
cd week5_6_inference
python run_comparison.py
```

Results saved to `results/inference_comparison.json`.

To study vLLM concepts:
```bash
python vllm_example.py   # prints summary, explains concepts
```

---

## Files

| File | Purpose |
|---|---|
| `run_comparison.py` | Benchmarks Setup 1 and Setup 2, saves results |
| `vllm_example.py` | vLLM code reference + KV cache / batching explanations |
| `results/inference_comparison.json` | Benchmark output |
| `README.md` | This file — trade-offs and key concepts |
