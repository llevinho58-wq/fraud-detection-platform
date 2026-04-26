"""Entry point for training the fraud-detection ensemble (Phase 4)."""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to training YAML config")
    args = parser.parse_args()
    print(f"[train] config={args.config} — implementation lands in Phase 4")


if __name__ == "__main__":
    main()
