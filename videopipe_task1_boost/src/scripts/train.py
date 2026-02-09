from __future__ import annotations

from src.engine.trainer import run_training
from src.utils.config import parse_cli_with_config


def main() -> None:
    cfg = parse_cli_with_config()
    result = run_training(cfg)
    print("Training done.")
    for k, v in result.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()

