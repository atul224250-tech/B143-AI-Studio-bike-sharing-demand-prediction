"""Single CLI entry point for the end-to-end BikeDemand AI training pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_loader import load_config, load_raw_data
from src.train import run_training_pipeline


def _resolve_raw_path(config_path: Path, raw_data_override: Path | None) -> Path:
    """Resolve raw dataset path from CLI override or training configuration."""
    if raw_data_override is not None:
        return raw_data_override

    config = load_config(config_path)
    raw_rel = config.get("data", {}).get("raw_path", "data/raw/hour.csv")
    candidate = Path(raw_rel)
    if candidate.is_absolute():
        return candidate

    resolved_cfg = config_path.resolve()
    base_dir = resolved_cfg.parent.parent if resolved_cfg.parent.name == "configs" else Path.cwd()
    return base_dir / candidate


def _print_pipeline_summary(
    quality_report: dict[str, Any],
    dataset_sha256: str,
    result: dict[str, Any],
    skip_plots: bool,
) -> None:
    """Print a structured summary of validation, candidates, ablation, and artefacts."""
    print("\n=== BikeDemand AI Pipeline Summary ===")
    print(
        f"Dataset         : {quality_report['row_count']:,} rows, "
        f"{quality_report['column_count']} columns "
        f"({quality_report['date_min']} to {quality_report['date_max']})"
    )
    print(f"Dataset SHA-256 : {dataset_sha256}")
    print(f"Champion Model  : {result['champion_model']} ({result['model_version']})")

    print("\nCandidate Model Comparison (sorted by validation RMSE):")
    print(f"  {'Model':<24s} | {'CV RMSE':>8s} | {'Val RMSE':>8s} | {'Val MAE':>8s} | {'Val R2':>7s}")
    print("  " + "-" * 66)
    for rec in result["candidates"]:
        print(
            f"  {rec['model_name']:<24s} | "
            f"{rec['cv_rmse']:>8.3f} | "
            f"{rec['val_rmse']:>8.3f} | "
            f"{rec['val_mae']:>8.3f} | "
            f"{rec['val_r2']:>7.4f}"
        )

    ablation = result["year_ablation"]
    print("\nYear Feature Ablation (Validation Set):")
    print(
        f"  Without 'yr' (prod): RMSE={ablation['without_year']['rmse']:.3f}, "
        f"R2={ablation['without_year']['r2']:.4f}"
    )
    print(
        f"  With 'yr' (offline): RMSE={ablation['with_year']['rmse']:.3f}, "
        f"R2={ablation['with_year']['r2']:.4f} "
        f"(policy={ablation['production_policy']})"
    )

    test_m = result["test_metrics"]
    val_m = result["validation_metrics"]
    print("\nChampion Performance:")
    print(
        f"  Validation : RMSE={val_m['rmse']:.3f}, MAE={val_m['mae']:.3f}, "
        f"R2={val_m['r2']:.4f}, WAPE={val_m['wape']:.4f}"
    )
    print(
        f"  Held-out   : RMSE={test_m['rmse']:.3f}, MAE={test_m['mae']:.3f}, "
        f"R2={test_m['r2']:.4f}, WAPE={test_m['wape']:.4f}"
    )

    print("\nPersisted Artefacts:")
    for key, path_str in result["artefact_paths"].items():
        print(f"  - {key:<16s}: {path_str}")
    if skip_plots:
        print("  - figures         : skipped (--skip-plots)")
    else:
        print(f"  - figures         : {len(result['figure_paths'])} PNG files generated")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the end-to-end training pipeline."""
    parser = argparse.ArgumentParser(
        description="Execute the end-to-end BikeDemand AI data, training, and evaluation pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training.yaml"),
        help="Path to training YAML config (default: configs/training.yaml).",
    )
    parser.add_argument(
        "--raw-data",
        type=Path,
        default=None,
        help="Optional override path to raw hour.csv dataset.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating EDA and evaluation PNG figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run raw data validation, training pipeline, optional plots, and summary output."""
    args = parse_args(argv)

    raw_path = _resolve_raw_path(args.config, args.raw_data)
    print(f"[1/3] Validating raw dataset at '{raw_path}' ...")
    _raw_df, quality_report, dataset_sha256 = load_raw_data(raw_path)
    print(
        f"      Validated {quality_report['row_count']:,} rows "
        f"({quality_report['date_min']} .. {quality_report['date_max']})."
    )

    mode_desc = (
        "training + evaluation (plots skipped)"
        if args.skip_plots
        else "EDA plots + training + evaluation charts"
    )
    print(f"[2/3] Running {mode_desc} using '{args.config}' ...")
    result = run_training_pipeline(
        config_path=args.config,
        raw_data_path=raw_path,
        generate_plots=not args.skip_plots,
    )

    print("[3/3] Pipeline completed successfully.")
    _print_pipeline_summary(
        quality_report=quality_report,
        dataset_sha256=dataset_sha256,
        result=result,
        skip_plots=args.skip_plots,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
