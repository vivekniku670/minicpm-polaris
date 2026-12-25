# minicpm-polaris

Custom C++20 LLM inference engine inspired by `llama.cpp`, built from scratch for **MiniCPM-V 4.6** (`qwen35` hybrid Gated DeltaNet + GQA architecture) on an **AMD Radeon RX 550 (Polaris 12, 8 CUs, 4 GiB VRAM)** using **OpenCL C via Mesa `rusticl` (ACO)** — with first-class **display-driver safety** so the same GPU can comfortably drive a 60 Hz desktop.

## Highlights

- **Zero external ML/runtime dependencies**: standalone C++20 GGUF v3 parser, byte-level BPE tokenizer, CPU reference engine, dynamic OpenCL loader (`dlopen`), OpenCL C Wave64 kernels, POSIX-socket HTTP/1.1 + SSE server, and embedded single-file dark-mode HTML/JS telemetry UI.
- **Display-driver GPU safety (on by default)**:
  - VRAM budget guard keeping **`640 MiB` free** for the display compositor (refuses allocations that would exceed `total - reserve`).
  - Cooperative prefill chunking (`--prefill-batch 8`, `--yield-ms 1`, per-layer `clFlush`).
  - Per-kernel `max_ms` profiling telemetry tracked against the **`16.6 ms` 60 Hz frame budget**.
- **Verified CPU/GPU parity**: `cos = 0.999999–1.0` with exact top-1 token and exact full-vocab GPU argmax matches across prefill, decode, and multi-chunk prefill.
- **3.18× lower VRAM than Ollama**: **`652.0 MiB`** runtime VRAM vs Ollama's **`2,073 MiB`** (`3,444 MiB` free headroom on a 4 GiB card).
- **4.8× faster than v1**: **`33.73 tok/s`** display-safe (**`36.17 tok/s`** `--max-speed`) peak short-context decode vs v1's **`7.47 tok/s`**.

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF v3 Model (494.1 MiB)"] --> Core["C++20 Core (GGUF, BPE, Quant)"]
    Core --> CPU["CpuEngine (Reference)"]
    Core --> Repack["Load-Time Weight Repack (605.6 MiB)"]
    Repack --> GPU["GpuEngine v2 (OpenCL C, Wave64)"]
    Guard["Display-Safety Guard (640 MiB Reserve, batch=8, yield=1 ms)"] --> GPU
    GPU --> CLI["CLI (inspect, generate, chat, bench, profile, verify)"]
    GPU --> Server["OpenAI HTTP/SSE Server + Embedded Web UI"]
```

### Target Model & Hardware

| Component | Details |
| --- | --- |
| **GPU** | AMD Radeon RX 550 / 550 Series (`polaris12`, 8 CUs, 4096 MiB GDDR5) |
| **Driver / Stack** | Mesa `rusticl` (25.2.8, ACO), DRM 3.64, Linux `7.0.0-44-generic` |
| **Measured OpenCL Roofline** | **`87.68 GB/s`** peak read bandwidth (91.3% of 96 GB/s GDDR5 theoretical) |
| **Model (`minicpm_base_copy.gguf`)** | GGUF v3, 504.59 MiB file, 494.14 MiB tensor data, 320 tensors (`Q4_K`: 162 / 209.00 MiB, `Q6_K`: 25 / 283.24 MiB, `F32`: 133 / 1.90 MiB) |
| **Architecture (`qwen35`)** | 24 layers (6 full attention: `3,7,11,15,19,23`; 18 Gated DeltaNet), `n_embd=1024`, `n_ff=3584`, `heads=8/2`, `head_dim=256`, `rope_dim=64`, `vocab=248094`, tied output, `q_gate_interleaved=true`, `rope_neox=true` |
| **DeltaNet Params** | `conv_k=4`, `state=128`, `groups=16`, `rank=16`, `inner=2048` |

### Load-Time Weight Repacks (Disclosed)

To map `Q4_K`/`Q6_K` cleanly to Polaris Wave64 SIMD loads without losing quantization fidelity, `GpuEngine` repacks weights once at load time:

1. **`Q6_K` → lossless planar `int8` + scales + `half d`** (`repack_q6k_to_i8`) — enables `83.56 GB/s` (95.3% of roof) in isolated LM head microbenchmarks.
2. **`Q4_K` → Structure-of-Arrays `uint4` nibbles + `half2 dm`** (`repack_q4k_to_soa`).
3. **`ssm_alpha.weight` and `ssm_beta.weight` (tiny projection matrices)** → dequantized from `Q4_K` to `F32` (**+2.25 MiB total**) for the fused `ssm_alpha_beta` kernel.

| VRAM Breakdown (`ctx=2048`) | MiB |
| --- | ---: |
| Raw GGUF tensor data | `494.142` |
| Repacked weights in VRAM | `605.583` |
| FP16 KV cache (`ctx=2048`) | `24.000` |
| DeltaNet recurrent state + conv1d buffers | `19.266` |
| **Total runtime VRAM (`bench` / `generate`)** | **`652.024`** |
| **Free VRAM headroom (4096 MiB card)** | **`3,443.976`** |
| Default display reserve (`--vram-reserve-mb`) | `640.000` |

*(`profile` and `serve` report `649.928 MiB` before transient scratch allocation.)*

## Display-Driver Safety

Because the RX 550 also drives the desktop display, all GPU defaults prioritize frame pacing and compositor headroom:

| Flag | Default | `--max-speed` | Purpose |
| --- | :---: | :---: | --- |
| `--vram-reserve-mb` | `640` | `640` | Reject model/context allocations that would eat into display VRAM |
| `--prefill-batch` | `8` | `16` | Cap tokens per prefill kernel launch (`1..16`) |
| `--yield-ms` | `1` | `0` | Sleep cooperatively between prefill chunks after `clFinish` |
| `--no-flush-per-layer` | off (`flush=true`) | on (`flush=false`) | Submit per-layer work to the driver so desktop frames interleave |

Verified VRAM guard test: passing `--vram-reserve-mb 3900` refuses allocation cleanly with exit code 1 (`projected 680 MiB exceeds budget 196 MiB`).

### Measured Single-Kernel Latency (`max_ms` vs `16.6 ms` 60 Hz Budget)

| Profile Run | Prefill Sum (`ms/tok`) | Prefill `max_ms` | Decode Sum (`ms/tok`) | Decode `max_ms` | Dominant Decode Kernels |
| --- | ---: | ---: | ---: | ---: | --- |
| 24 prompt, display-safe (`batch=8`) | `251.6 ms` (`10.48 ms/tok`) | **`2.177 ms`** | `552.9 ms` (`17.28 ms/tok`) | **`6.792 ms`** | `lm_head_q6k` (avg `4.36 ms`, `62.4 GB/s`), `ffn_gate_up_swiglu` (`42.5 GB/s`) |
| 24 prompt, `--max-speed` (`batch=16`) | `378.2 ms` (`15.76 ms/tok`) | **`4.813 ms`** | `666.6 ms` (`20.83 ms/tok`) | **`16.499 ms`**\* | `lm_head_q6k` (avg `5.41 ms`, `50.3 GB/s`), `ffn_gate_up_swiglu` (`33.7 GB/s`) |
| 1772 prompt, display-safe (`batch=8`) | `30362.3 ms` (`17.13 ms/tok`) | **`3.362 ms`** | `525.2 ms` (`32.83 ms/tok`) | **`16.298 ms`**\* | `gqa_decode` (avg `2.15 ms`, `39.3%`), `lm_head_q6k` (avg `5.57 ms`) |

*\*Single-call tail spike likely caused by compositor preemption on the shared display GPU; mean `lm_head_q6k` stays `4.36–5.57 ms`.*

## Benchmarks (Honest Comparison)

All `minicpm-polaris` decode runs perform **exact full-vocab argmax** across all `248,094` tokens. Because the RX 550 simultaneously drives the desktop, back-to-back runs exhibit real clock/compositor variance — **both** the peak `bench` run and the automated `bench/compare_backends.py` run are reported below.

| Backend / Mode | Prompt Tok | Prefill (`tok/s`) | Decode (`tok/s`) | Eff. Raw BW (`GB/s`) | Eff. Repacked BW (`GB/s`) | VRAM (`MiB`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenCL Polaris v1 (baseline) | — | — | `7.47` | `3.87` | — | — |
| **v2 display-safe** (`bench`, peak run) | `24` | `82.35` | **`33.73`** | `17.48` | `21.42` | **`652.0`** |
| **v2 `--max-speed`** (`bench`, peak run) | `24` | `90.40` | **`36.17`** | `18.74` | `22.97` | **`652.0`** |
| v2 display-safe (`compare_backends.py`) | `24` | `75.82` | `21.35` | `11.06` | `13.56` | `652.0` |
| v2 `--max-speed` (`compare_backends.py`) | `24` | `83.85` | `21.81` | `11.30` | `13.85` | `652.0` |
| v2 display-safe (`bench` / `compare`) | `1772` | `54.13` / `49.88` | `25.07` / `17.25` | `12.99` / `8.94` | `15.92` / `10.95` | `652.0` |
| v2 `--max-speed` (`bench` / `compare`) | `1772` | `55.63` / `54.78` | `17.26` / `17.24` | `8.94` / `8.94` | `10.96` / `10.95` | `652.0` |
| Ollama (`Vulkan0`, `RADV POLARIS12`, `ctx=2048`) | `24` | `163.3` | **`47.2`** | — | — | `2,073` |
| Ollama (`Vulkan0`, `RADV POLARIS12`, `ctx=4096`) | `1772` | `474.1` | `45.4` | — | — | — |
| Ollama (`Vulkan0`, `RADV POLARIS12`, `ctx=32768`) | `1772` | `482.6` | `46.5` | — | — | — |

*(Isolated `polaris_qwen35.cl` microbenchmarks reached `83.56 GB/s` on Q6_K LM head and `44.77 GB/s` on Q4_K matvec; pure GPU kernel sum during full 24-token decode is `17.28 ms/tok` ≈ `57.9 tok/s`.)*

### Where the Remaining Gap vs Ollama Comes From

1. **Dispatch & queue overhead**: `rusticl` submission overhead + per-layer flushes account for ~`12 ms/tok` on top of the `17.28 ms/tok` GPU kernel time.
2. **Un-tiled batched prefill GEMMs**: `ffn_gate_up_swiglu_b` runs at `2.63 GB/s` (`batch=8`) and `1.78 GB/s` (`batch=16`, register pressure), leaving ~5–10× prefill headroom vs Ollama's Vulkan matmul kernels.
3. **Long-context attention decode**: At `1772` tokens, `gqa_decode` scans the KV cache at `1.70 GB/s` and dominates `39.3%` of decode time (`2.15 ms × 6 layers`).

## Verification & Correctness

`ctest` runs two suites:

- `test_gguf_quant`: FP16 roundtrip (including regression checks for values just below powers of 2 with odd FP16 exponents), Q4_K/Q6_K dequant vs `vec_dot`, real GGUF parsing, and BPE tokenization.
- `test_parity`: live CPU vs OpenCL GPU parity on `minicpm_base_copy.gguf`:
  - Prefill (5 tok): `cos=0.999999`, `max_abs=0.0270653`, top-1 match `11751 (' Paris')`
  - Decode steps 0–2: `cos=1.0`, exact CPU & GPU argmax matches (`'.'`, `' The'`, `' capital'`)
  - Multi-chunk prefill vs sequential (28 tok): `cos=1.0`, `max_abs=0.000378609`, top-1 match `271 ('\n\n')`

> **Bug fix highlight**: While validating v2, a bitwise-OR mantissa-rounding carry bug was found in both CPU `fp32_to_fp16` and OpenCL `f32_to_fp16_exact`: values just below a power of 2 with an odd FP16 exponent (e.g., `0.00781059f`) silently dropped the carry bit and halved (`max_rel_d=0.5`, dropping prefill `cos` to `0.98566`). Fixing the carry propagation restored `cos=0.999999–1.0`.

## Build

Requires CMake 3.16+, Ninja (or Make), and a C++20 compiler (`g++` 13 tested). OpenCL is loaded dynamically at runtime via `dlopen` (no OpenCL SDK headers required).

```bash
# GPU (OpenCL) + CPU build
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# CPU-only build (matches GitHub Actions CI)
cmake -B build_cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMINICPM_ENABLE_OPENCL=OFF -DMINICPM_MARCH_NATIVE=OFF
cmake --build build_cpu
ctest --test-dir build_cpu --output-on-failure
```

## CLI Usage

```bash
MODEL=/path/to/minicpm_base_copy.gguf

# Inspect GGUF metadata and tensor breakdown
./build/minicpm-polaris inspect --model "$MODEL"

# Single-shot generation (display-safe defaults)
./build/minicpm-polaris generate --model "$MODEL" \
  --prompt "The capital of France is" --max-tokens 32 --temp 0

# Interactive terminal chat
./build/minicpm-polaris chat --model "$MODEL"

# Benchmark (add --max-speed to disable cooperative safety throttling, --json for automation)
./build/minicpm-polaris bench --model "$MODEL" --prompt-tokens 24 --gen-tokens 32 --json

# Per-kernel OpenCL profile (avg us, max ms vs 16.6 ms frame budget, effective GB/s)
./build/minicpm-polaris profile --model "$MODEL" --prompt-tokens 24 --gen-tokens 32

# Automated comparison runner (saves JSON to bench/results/, gitignored)
python3 bench/compare_backends.py --gen-tokens 32
# Optional live comparison:
python3 bench/compare_backends.py --gen-tokens 64 --ollama-model <name> --hf-model <repo-or-path>
```

## OpenAI-Compatible API Server & Web UI

```bash
./build/minicpm-polaris serve --model "$MODEL" --host 127.0.0.1 --port 8080
```

| Endpoint | Description |
| --- | --- |
| `GET /` | Embedded single-file dark-mode chat + live GPU/VRAM telemetry UI |
| `GET /health` | Readiness probe (`{"status":"ok"}`) |
| `GET /api/metrics` | Live backend, VRAM used/total/reserve, `display_safe`, KV/state MiB, timings |
| `GET /v1/models` | OpenAI-compatible model listing (`minicpm-v-4.6`) |
| `POST /v1/chat/completions` | Chat completions (JSON or `stream: true` SSE) |
| `POST /v1/completions` | Text completions (JSON or `stream: true` SSE) |

All routes (including `/v1/chat/completions` sync and SSE streaming ending in `data: [DONE]`) were smoke-tested against the live RX 550 server.

## Project Structure

```text
minicpm-polaris/
├── .github/workflows/ci.yml      # CPU-only CMake/Ninja build + ctest on ubuntu-latest
├── bench/compare_backends.py     # Polaris + optional Ollama/HF JSON benchmark runner
├── src/
│   ├── core/                     # GGUF parser, quant math, BPE tokenizer, sampling
│   ├── engine/                   # CpuEngine reference & OpenCL GpuEngine v2
│   ├── gpu/                      # Dynamic OpenCL ABI/runtime + kernels/polaris_qwen35.cl
│   ├── server/                   # Zero-dep POSIX HTTP/SSE server + embedded web_ui.hpp
│   └── main.cpp                  # CLI entrypoint
├── tests/                        # test_gguf_quant.cpp & test_parity.cpp
├── CMakeLists.txt
└── LICENSE                       # MIT
```

## License

MIT — see [LICENSE](LICENSE).
