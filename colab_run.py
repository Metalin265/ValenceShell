"""
ValenceShell Colab GPU Runner (Gemma-4-E4B & Gemma-3-1B)
========================================================
Installs dependencies, checks GPU/VRAM and HuggingFace authentication, and runs
the selected ValenceShell benchmark suite in a single command inside Google Colab
CLI or a Colab VM.

Example usage (inside a Colab CLI session):
    export HF_TOKEN="hf_..."
    python -u colab_run.py --suite arena --mode full --model google/gemma-4-e4b-it
"""

import argparse
import os
import subprocess
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


def run_cmd(cmd: list[str], check: bool = True):
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check)


def ensure_dependencies(install_deps: bool = True):
    if not install_deps:
        return
    pkgs = ["transformers>=5.0.0", "accelerate", "bitsandbytes", "huggingface_hub"]
    print("[Colab Setup] Checking / installing required packages...")
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs])


def check_gpu_and_auth():
    import torch

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        bf16 = torch.cuda.is_bf16_supported()
        print(f"[GPU] {name} | VRAM: {vram:.1f} GB | bf16: {bf16}")
    else:
        print("[WARNING] No CUDA GPU detected! Continuing in CPU mode.")

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        from huggingface_hub import login

        login(token=hf_token, add_to_git_credential=False)
        print("[HF Auth] Logged in to HuggingFace via HF_TOKEN.")
    else:
        print(
            "[WARNING] HF_TOKEN environment variable not found. "
            "Set HF_TOKEN to access gated models such as google/gemma-4-e4b-it."
        )


def main():
    parser = argparse.ArgumentParser(description="ValenceShell Colab GPU Runner")
    parser.add_argument(
        "--suite",
        choices=["arena", "continual", "science", "all"],
        default="arena",
        help="Benchmark suite to run",
    )
    parser.add_argument("--model", type=str, default="google/gemma-4-e4b-it")
    parser.add_argument("--mode", choices=["quick", "full"], default="full")
    parser.add_argument("--profile", choices=["auto", "small", "e4b"], default="auto")
    parser.add_argument("--load-in-4bit", choices=["auto", "true", "false"], default="auto")
    parser.add_argument("--engram-dropout", type=float, default=0.35)
    parser.add_argument("--out", type=str, default="arena_gemma4")
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()

    ensure_dependencies(install_deps=not args.skip_install)
    check_gpu_and_auth()

    if args.suite in ("arena", "all"):
        run_cmd(
            [
                sys.executable,
                "-u",
                "valence_arena.py",
                "--model",
                args.model,
                "--mode",
                args.mode,
                "--profile",
                args.profile,
                "--load-in-4bit",
                args.load_in_4bit,
                "--engram-dropout",
                str(args.engram_dropout),
                "--out",
                args.out,
            ]
        )

    if args.suite in ("continual", "all"):
        run_cmd([sys.executable, "-u", "continual_benchmark.py"])

    if args.suite in ("science", "all"):
        run_cmd([sys.executable, "-u", "science_experiment.py"])

    print("\n[Colab Runner] Completed.")
    if args.suite in ("arena", "all"):
        print(f"  Downloadable outputs: {args.out}_telemetry.json & {args.out}_dashboard.html")


if __name__ == "__main__":
    main()
