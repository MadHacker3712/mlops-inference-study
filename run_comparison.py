"""
Week 5-6: Inference Optimization Comparison

Benchmarks 2 CPU-runnable setups:
  Setup 1 - Baseline: fp32, batch_size=1, standard HF generate
  Setup 2 - Optimized: int8 quantization + batch_size=4

Setup 3 (vLLM) is documented in vllm_example.py — requires Linux + NVIDIA GPU.
"""
import os
import time
import json
import torch
import psutil
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Config ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
MODEL_PATH = str(SCRIPT_DIR / ".." / "project1_chatbot" / "models" / "chatbot-finetuned")
if not Path(MODEL_PATH).exists():
    MODEL_PATH = "microsoft/DialoGPT-small"
    print(f"Local model not found, using HF hub: {MODEL_PATH}")

RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MAX_NEW_TOKENS = 40
BATCH_SIZE = 4

PROMPTS = [
    "How do I reset my password?",
    "Where is my order?",
    "I want to cancel my subscription.",
    "How do I get a refund?",
    "My account is locked.",
    "How do I update my billing information?",
    "What is your return policy?",
    "I received a damaged product.",
    "How do I track my shipment?",
    "Can I change my delivery address?",
]


def get_rss_mb():
    return psutil.Process().memory_info().rss / (1024 ** 2)


def format_prompts(prompts):
    return [f"Customer: {p}\nAgent:" for p in prompts]


# ── Setup 1: Baseline (fp32, batch=1) ────────────────────────────────────────
def benchmark_setup1(tokenizer, model, prompts):
    """Standard HF generate — one prompt at a time, full fp32 weights."""
    tokenizer.padding_side = "right"
    model.eval()
    formatted = format_prompts(prompts)
    latencies = []
    mem_before = get_rss_mb()

    with torch.no_grad():
        for text in formatted:
            inputs = tokenizer(text, return_tensors="pt")
            t0 = time.perf_counter()
            model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            latencies.append((time.perf_counter() - t0) * 1000)

    mem_after = get_rss_mb()
    avg_ms = sum(latencies) / len(latencies)
    return {
        "setup": "Setup 1 — Baseline (fp32, batch=1)",
        "avg_latency_ms": round(avg_ms, 2),
        "throughput_prompts_per_sec": round(1000 / avg_ms, 3),
        "peak_memory_mb": round(mem_after, 1),
        "batch_size": 1,
        "quantized": False,
    }


# ── Setup 2: Quantized int8 + Batch Inference ────────────────────────────────
def benchmark_setup2(tokenizer, model, prompts):
    """
    Two optimizations combined:
      1. Dynamic int8 quantization on all Linear layers
      2. Batch multiple prompts together (batch_size=4)

    Left-padding is required for batch generation with causal LMs.
    """
    # Apply dynamic int8 quantization
    q_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    q_model.eval()

    # Left-pad for batch generation (causal LMs generate right, so pad on left)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    formatted = format_prompts(prompts)
    per_prompt_latencies = []
    mem_before = get_rss_mb()

    with torch.no_grad():
        for i in range(0, len(formatted), BATCH_SIZE):
            batch = formatted[i : i + BATCH_SIZE]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            t0 = time.perf_counter()
            q_model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            # Amortize batch time across individual prompts
            per_prompt_latencies.extend([elapsed_ms / len(batch)] * len(batch))

    mem_after = get_rss_mb()
    avg_ms = sum(per_prompt_latencies) / len(per_prompt_latencies)
    return {
        "setup": "Setup 2 — int8 quantized + batch=4",
        "avg_latency_ms": round(avg_ms, 2),
        "throughput_prompts_per_sec": round(1000 / avg_ms, 3),
        "peak_memory_mb": round(mem_after, 1),
        "batch_size": BATCH_SIZE,
        "quantized": True,
    }


# ── Reporting ─────────────────────────────────────────────────────────────────
def print_table(results):
    print("\n" + "=" * 72)
    print(f"{'Setup':<38} {'Latency':>12} {'Throughput':>14} {'Memory':>10}")
    print(f"{'':38} {'(ms/prompt)':>12} {'(prompts/s)':>14} {'(MB RSS)':>10}")
    print("=" * 72)
    for r in results:
        print(
            f"{r['setup']:<38} {r['avg_latency_ms']:>12.1f}"
            f" {r['throughput_prompts_per_sec']:>14.3f}"
            f" {r['peak_memory_mb']:>10.1f}"
        )
    print("=" * 72)

    if len(results) == 2:
        lat_imp = (
            (results[0]["avg_latency_ms"] - results[1]["avg_latency_ms"])
            / results[0]["avg_latency_ms"]
            * 100
        )
        tput_imp = (
            (results[1]["throughput_prompts_per_sec"] - results[0]["throughput_prompts_per_sec"])
            / results[0]["throughput_prompts_per_sec"]
            * 100
        )
        print(f"\nLatency improvement  (Setup 2 vs 1): {lat_imp:+.1f}%")
        print(f"Throughput improvement (Setup 2 vs 1): {tput_imp:+.1f}%")


def main():
    print(f"Model: {MODEL_PATH}")
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
    model.eval()

    print(f"\nBenchmarking {len(PROMPTS)} prompts per setup...\n")

    print("▶ Setup 1: Baseline (fp32, batch=1)...")
    r1 = benchmark_setup1(tokenizer, model, PROMPTS)
    print(f"  avg latency: {r1['avg_latency_ms']:.1f} ms")

    print("▶ Setup 2: int8 quantized + batch=4...")
    r2 = benchmark_setup2(tokenizer, model, PROMPTS)
    print(f"  avg latency: {r2['avg_latency_ms']:.1f} ms")

    results = [r1, r2]
    print_table(results)

    out_path = RESULTS_DIR / "inference_comparison.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()
