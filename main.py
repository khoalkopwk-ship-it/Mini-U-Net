"""Entry point for Mini-U-Net Virtual Try-On V5 Stage A Gradio application.

Run with a single command (uses ONNX Runtime CPU — zero PyTorch required):
    python main.py
"""

from __future__ import annotations

import argparse

from ui.interface import build_interface


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch Mini-U-Net Virtual Try-On V5 Stage A Gradio Web UI (CPU-friendly)."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public Gradio link.")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser.")
    args = parser.parse_args()

    demo = build_interface()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
