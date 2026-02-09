from __future__ import annotations

from pathlib import Path

from src.utils.config import parse_cli_with_config
from src.utils.submission import build_submission_from_sample, zip_submission


def main() -> None:
    cfg = parse_cli_with_config()
    sample_csv = cfg["sample_submission"]
    pred_csv = cfg["prediction_csv"]
    out_csv = cfg.get("output_csv", "outputs/submission/submission.csv")
    out_zip = cfg.get("output_zip", "outputs/submission/submission.zip")
    zip_inner_name = cfg.get("zip_inner_name")

    _, class_cols = build_submission_from_sample(sample_csv, pred_csv, out_csv)
    zip_submission(out_csv, out_zip, arcname=zip_inner_name)
    print("Submission files generated:")
    print(f"- csv: {Path(out_csv)}")
    print(f"- zip: {Path(out_zip)}")
    print(f"- num_classes: {len(class_cols)}")


if __name__ == "__main__":
    main()

