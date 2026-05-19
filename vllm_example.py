"""
Week 5-6: vLLM Code Example

Shows how vLLM would be used in production.

NOTE: vLLM requires Linux + NVIDIA GPU.
      This file is a study reference — not runnable on Windows CPU.

To install on Linux+GPU:
  pip install vllm
"""

# ── Key vLLM Innovations ──────────────────────────────────────────────────────
#
# 1. PAGED ATTENTION
#    Standard HF allocates KV cache as one contiguous block per sequence.
#    Because sequences vary in length, up to 80% of GPU memory is wasted.
#    PagedAttention stores KV cache in fixed-size "pages" (like OS RAM pages),
#    allocated on demand → near-zero waste → 2-4x more concurrent sequences.
#
# 2. CONTINUOUS BATCHING
#    HF (static batching):   collect N requests → run → wait for ALL to finish.
#    vLLM (continuous):      as soon as a sequence finishes, insert a new request.
#    Result: GPU utilization goes from ~40% → ~90%, 3-10x higher throughput.
#
# 3. OPTIMIZED CUDA KERNELS
#    FlashAttention, fused CUDA kernels, optional tensor parallelism.
#    Reduces memory bandwidth bottlenecks on large models.
#
# ─────────────────────────────────────────────────────────────────────────────


def vllm_offline_batch_example():
    """
    Offline batch inference.
    Use this for: benchmarking, batch processing jobs, pre-computing responses.
    """
    from vllm import LLM, SamplingParams  # noqa: import only on Linux+GPU

    # Load model — downloads from HF hub on first run, cached after
    llm = LLM(model="microsoft/DialoGPT-medium")

    # SamplingParams controls generation behavior
    params = SamplingParams(
        temperature=0.0,    # 0.0 = greedy / deterministic
        max_tokens=80,
        stop=["\n"],        # stop at newline (for single-turn dialogue)
    )

    prompts = [
        "Customer: How do I reset my password?\nAgent:",
        "Customer: Where is my order?\nAgent:",
        "Customer: I want a refund.\nAgent:",
        "Customer: My account is locked.\nAgent:",
        "Customer: What is your return policy?\nAgent:",
    ]

    # vLLM schedules all prompts optimally using continuous batching
    outputs = llm.generate(prompts, params)

    for output in outputs:
        prompt = output.prompt
        response = output.outputs[0].text
        print(f"Prompt:   {prompt!r}")
        print(f"Response: {response!r}\n")


def vllm_server_usage():
    """
    vLLM as an OpenAI-compatible HTTP server.
    This is the most common production deployment.

    Start the server (terminal on Linux+GPU):
        python -m vllm.entrypoints.openai.api_server \\
            --model microsoft/DialoGPT-medium \\
            --host 0.0.0.0 \\
            --port 8001

    Test with curl:
        curl http://localhost:8001/v1/completions \\
            -H "Content-Type: application/json" \\
            -d '{
              "model": "microsoft/DialoGPT-medium",
              "prompt": "Customer: How do I reset my password?\\nAgent:",
              "max_tokens": 80,
              "temperature": 0
            }'

    Works as a drop-in replacement for OpenAI API — same endpoint format.
    Your FastAPI app.py can call this instead of loading the model directly.
    """
    pass


def vllm_with_quantization():
    """
    vLLM supports multiple quantization backends natively.
    These are more powerful than dynamic int8 on CPU.
    """
    from vllm import LLM, SamplingParams  # noqa

    # AWQ (Activation-aware Weight Quantization) — best quality/speed tradeoff
    llm_awq = LLM(
        model="TheBloke/Mistral-7B-v0.1-AWQ",
        quantization="awq",
    )

    # GPTQ — another popular int4 quantization format
    llm_gptq = LLM(
        model="TheBloke/Mistral-7B-v0.1-GPTQ",
        quantization="gptq",
    )

    # FP8 — native on H100/H200 GPUs, near-zero quality loss
    llm_fp8 = LLM(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        quantization="fp8",
    )

    params = SamplingParams(temperature=0.0, max_tokens=80)
    return llm_awq, llm_gptq, llm_fp8, params


# ── Expected Performance: vLLM vs HF Pipeline ─────────────────────────────────
#
# These are approximate numbers for DialoGPT-medium on a single NVIDIA A100:
#
# | Setup                        | Throughput   | Latency (p50) |
# |------------------------------|--------------|---------------|
# | HF pipeline, batch=1         |  ~8 req/s    | ~120ms        |
# | HF pipeline, batch=32        | ~80 req/s    | ~400ms        |
# | vLLM continuous batching     | ~300 req/s   | ~80ms         |
# | vLLM + AWQ int4              | ~500 req/s   | ~50ms         |
#
# Key insight: vLLM's continuous batching means throughput scales with
# concurrency WITHOUT increasing per-request latency the way static
# batching does. This is the main reason it's the industry standard.
#
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("vLLM Study Reference")
    print("=" * 50)
    print("Requires Linux + NVIDIA GPU to run.")
    print()
    print("Key concepts covered in this file:")
    print("  - PagedAttention (near-zero KV cache memory waste)")
    print("  - Continuous batching (3-10x throughput vs HF)")
    print("  - Quantization support (AWQ, GPTQ, FP8)")
    print("  - OpenAI-compatible server mode")
    print()
    print("See README.md for full trade-off analysis.")
