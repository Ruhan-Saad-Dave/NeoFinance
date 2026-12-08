"""Command-line interface and local environment diagnostics for NeoFinance."""

import argparse
import json
import os
import sys
from typing import List, Optional


def detect_compute_device() -> str:
    """Detect the best available local PyTorch compute device (CUDA, Apple MPS, or CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return f"CUDA GPU ({gpu_name})"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "Apple Silicon GPU (MPS)"
        return "CPU"
    except Exception:
        return "Unavailable (PyTorch not installed)"


def run_preflight_check() -> int:
    """Print local environment readiness (Python, compute device, checkpoints, API key status)."""
    print("NeoFinance — Local Environment Check")
    print("-" * 40)
    print(f"Python:           {sys.version.split()[0]}")
    print(f"Compute Device:   {detect_compute_device()}")

    # Check config & bundled models
    model_count = 0
    if os.path.exists("config.json"):
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
            stocks = cfg.get("stocks", {})
            present = sum(1 for m in stocks.values() if os.path.exists(m.get("model_path", "")))
            model_count = present
            print(f"Bundled Models:   {present}/{len(stocks)} checkpoints ready in models/")
        except Exception as exc:
            print(f"Bundled Models:   Error reading config.json ({exc})")
    else:
        print("Bundled Models:   config.json not found in current directory")

    env_present = os.path.exists(".env")
    print(f".env File:        {'Found' if env_present else 'Not found (optional — you can enter keys in Settings UI)'}")

    from dotenv import load_dotenv

    load_dotenv()
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    has_alpha = bool(os.getenv("ALPHA_API_KEY"))
    print(f"GEMINI_API_KEY:   {'Configured in .env' if has_gemini else 'Not set (enter in ⚙️ API Key Settings)'}")
    print(f"ALPHA_API_KEY:    {'Configured in .env' if has_alpha else 'Not set (enter in ⚙️ API Key Settings)'}")
    print("-" * 40)
    if model_count == 0:
        print("Tip: Run from the NeoFinance project root so bundled models/ and data/ are detected.")
    else:
        print("Ready! Run `neofinance` (or `python app.py`) to launch the local web UI.")
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse NeoFinance CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="neofinance",
        description="Launch the NeoFinance local AI financial assistant.",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Host interface to bind (defaults to 127.0.0.1 locally, or 0.0.0.0 when PORT is set).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port to serve the Gradio UI on (default: 7860 or $PORT).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public Gradio share tunnel (disabled by default).",
    )
    parser.add_argument(
        "--byok-only",
        action="store_true",
        help="Disable server .env key fallback so all users must enter keys in ⚙️ API Key Settings.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser tab on launch.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a local environment & hardware diagnostics check and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for `neofinance`."""
    args = parse_args(argv)

    if args.check:
        return run_preflight_check()

    if args.byok_only:
        os.environ["ALLOW_SERVER_KEYS"] = "false"

    from app import build_demo

    server_name = args.host or os.getenv(
        "GRADIO_SERVER_NAME",
        "0.0.0.0" if os.getenv("PORT") else "127.0.0.1",
    )
    server_port = args.port or int(os.getenv("PORT", os.getenv("GRADIO_SERVER_PORT", "7860")))
    enable_share = args.share or (os.getenv("GRADIO_SHARE", "false").strip().lower() == "true")
    open_browser = (not args.no_browser) and (server_name in ("127.0.0.1", "localhost"))

    print(f"Starting NeoFinance on http://{server_name}:{server_port} (Device: {detect_compute_device()})")
    demo = build_demo()
    demo.launch(
        server_name=server_name,
        server_port=server_port,
        share=enable_share,
        inbrowser=open_browser,
        pwa=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
