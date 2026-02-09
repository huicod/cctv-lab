from __future__ import annotations

from src.data.manifest_builder import build_manifest
from src.utils.config import parse_cli_with_config


def main() -> None:
    cfg = parse_cli_with_config()
    result = build_manifest(cfg)
    print("Manifest generation completed:")
    for k, v in result.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()

