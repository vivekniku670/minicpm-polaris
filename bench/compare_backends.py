#!/usr/bin/env python3
"""Compare minicpm-polaris (display-safe & max-speed) against Ollama and optional HF Transformers.

Usage:
  python3 bench/compare_backends.py
  python3 bench/compare_backends.py --model /path/to/model.gguf --prompt-tokens 24 1772 --gen-tokens 64
  python3 bench/compare_backends.py --ollama-model minicpm-v --hf-model openbmb/MiniCPM-V-4
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any


ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "build" / "minicpm-polaris"
DEFAULT_MODEL = pathlib.Path("/home/vivekniku670/minicpm_wsp/minicpm_base_copy.gguf")
RESULTS_DIR = ROOT / "bench" / "results"


def run_polaris(
    binary: pathlib.Path,
    model: pathlib.Path,
    prompt_tokens: int,
    gen_tokens: int,
    max_speed: bool,
    vram_reserve_mb: int,
    ctx: int,
) -> dict[str, Any]:
    cmd = [
        str(binary),
        "bench",
        "--model",
        str(model),
        "--backend",
        "gpu",
        "--ctx",
        str(ctx),
        "--prompt-tokens",
        str(prompt_tokens),
        "--gen-tokens",
        str(gen_tokens),
        "--vram-reserve-mb",
        str(vram_reserve_mb),
        "--json",
    ]
    if max_speed:
        cmd.append("--max-speed")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"minicpm-polaris bench failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    # Last JSON line in stdout
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"No JSON output from minicpm-polaris: {proc.stdout!r}")
    data: dict[str, Any] = json.loads(lines[-1])
    data["label"] = "polaris-max-speed" if max_speed else "polaris-display-safe"
    return data


def probe_ollama(url: str, model_name: str, prompt_tokens: int, gen_tokens: int, ctx: int) -> dict[str, Any] | None:
    base = url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2.0) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    available = [m.get("name", "") for m in tags.get("models", [])]
    if model_name not in available:
        matches = [m for m in available if model_name in m]
        if not matches:
            return {"label": "ollama", "skipped": True, "reason": f"model {model_name!r} not found in {available}"}
        model_name = matches[0]

    # Build a deterministic prompt targeting approximately prompt_tokens words/tokens.
    unit = "The quick brown fox jumps over the lazy dog while benchmarking memory bandwidth. "
    prompt = (unit * max(1, (prompt_tokens // 13) + 1)).strip()
    payload = json.dumps(
        {
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_ctx": ctx, "num_predict": gen_tokens, "temperature": 0.0},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180.0) as resp:
            res = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"label": "ollama", "skipped": True, "reason": str(exc)}
    wall_ms = (time.perf_counter() - t0) * 1000.0

    p_cnt = int(res.get("prompt_eval_count", 0))
    p_ns = max(1, int(res.get("prompt_eval_duration", 1)))
    e_cnt = int(res.get("eval_count", 0))
    e_ns = max(1, int(res.get("eval_duration", 1)))
    return {
        "label": f"ollama ({model_name})",
        "prompt_tokens": p_cnt,
        "prefill_ms": round(p_ns / 1e6, 3),
        "prefill_tok_s": round(p_cnt * 1e9 / p_ns, 3),
        "gen_tokens": e_cnt,
        "decode_ms": round(e_ns / 1e6, 3),
        "decode_tok_s": round(e_cnt * 1e9 / e_ns, 3),
        "wall_ms": round(wall_ms, 3),
    }


def probe_hf(hf_model: str, gen_tokens: int) -> dict[str, Any] | None:
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(hf_model, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(hf_model, trust_remote_code=True).to(device).eval()
    inputs = tok("The capital of France is", return_tensors="pt").to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = mdl.generate(**inputs, max_new_tokens=gen_tokens, do_sample=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    new_toks = int(out.shape[1] - inputs["input_ids"].shape[1])
    return {
        "label": f"hf-transformers ({device})",
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "gen_tokens": new_toks,
        "decode_ms": round(elapsed_ms, 3),
        "decode_tok_s": round(new_toks * 1000.0 / max(1e-3, elapsed_ms), 3),
    }


def print_table(rows: list[dict[str, Any]]) -> None:
    hdr = f"{'Backend':<28} {'Prompt':>8} {'Prefill tok/s':>14} {'Gen':>6} {'Decode tok/s':>13} {'VRAM MiB':>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r.get("skipped"):
            print(f"{r['label']:<28} SKIPPED ({r.get('reason', 'unavailable')})")
            continue
        vram = f"{r['vram_used_mib']:.1f}" if "vram_used_mib" in r else "n/a"
        ptps = f"{r['prefill_tok_s']:.2f}" if "prefill_tok_s" in r else "n/a"
        print(
            f"{r['label']:<28} {r.get('prompt_tokens', 0):>8d} {ptps:>14} "
            f"{r.get('gen_tokens', 0):>6d} {r.get('decode_tok_s', 0.0):>13.2f} {vram:>10}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark minicpm-polaris vs Ollama/HF")
    ap.add_argument("--bin", type=pathlib.Path, default=DEFAULT_BIN)
    ap.add_argument("--model", type=pathlib.Path, default=DEFAULT_MODEL)
    ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[24, 1772])
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--vram-reserve-mb", type=int, default=640)
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="")
    ap.add_argument("--hf-model", default="")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if not args.bin.exists():
        print(f"[ERROR] Binary not found: {args.bin} (build with cmake --build build first)", file=sys.stderr)
        return 1
    if not args.model.exists():
        print(f"[ERROR] Model not found: {args.model}", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for ptok in args.prompt_tokens:
        needed_ctx = max(args.ctx, ptok + args.gen_tokens + 16)
        for max_speed in (False, True):
            rows.append(
                run_polaris(
                    args.bin,
                    args.model,
                    ptok,
                    args.gen_tokens,
                    max_speed,
                    args.vram_reserve_mb,
                    needed_ctx,
                )
            )
        if args.ollama_model:
            ores = probe_ollama(args.ollama_url, args.ollama_model, ptok, args.gen_tokens, needed_ctx)
            if ores is not None:
                rows.append(ores)

    if args.hf_model:
        hres = probe_hf(args.hf_model, args.gen_tokens)
        if hres is not None:
            rows.append(hres)
        else:
            rows.append({"label": "hf-transformers", "skipped": True, "reason": "torch/transformers not installed"})

    print_table(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = args.out or (RESULTS_DIR / f"compare_{stamp}.json")
    payload = {
        "timestamp_utc": stamp,
        "model": str(args.model),
        "roofline_gbps": 87.68,
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
