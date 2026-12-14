"""Launch the Trustworthy Financial Analyst Web Workbench & Audit Dashboard."""

from __future__ import annotations

import argparse

from tfa.config import AppConfig
from tfa.server import build_dashboard_server


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Trustworthy Financial Analyst dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--live", action="store_true", help="Force live Cloud API LLM mode (requires TFA_LLM_API_KEY).")
    parser.add_argument("--with-hf", dest="with_hf", action="store_true", default=None, help="Force enable local HuggingFace DeBERTa-v3 & BGE models.")
    parser.add_argument("--no-hf", dest="with_hf", action="store_false", help="Disable local HuggingFace models.")
    args = parser.parse_args()

    cfg = AppConfig.from_yaml("configs/default.yaml")
    server = build_dashboard_server(
        cfg,
        host=args.host,
        port=args.port,
        live_mode=True if args.live else None,
        enable_hf=args.with_hf,
    )
    print(f"Trustworthy Financial Analyst Workbench listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
