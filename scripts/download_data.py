"""Verify or download the UCI Bike Sharing hourly dataset and print a schema summary."""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_loader import compute_file_sha256, load_raw_data

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
)
EXPECTED_HOUR_CSV_SHA256 = (
    "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"
)
DEFAULT_RAW_PATH = Path("data/raw/hour.csv")
_ALLOWED_ARCHIVE_FILES = frozenset({"hour.csv", "day.csv", "Readme.txt"})


def download_and_extract_dataset(
    target_raw_path: Path,
    url: str = UCI_DATASET_URL,
) -> None:
    """Download the UCI Bike Sharing zip archive and safely extract dataset files."""
    target_dir = target_raw_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading UCI Bike Sharing dataset from {url} ...")
    with urllib.request.urlopen(url, timeout=60) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        extracted: list[str] = []
        for member in zf.infolist():
            if member.is_dir():
                continue
            member_name = Path(member.filename).name
            if member_name not in _ALLOWED_ARCHIVE_FILES:
                continue
            dest_name = (
                target_raw_path.name if member_name == "hour.csv" else member_name
            )
            dest_path = target_dir / dest_name
            with zf.open(member, "r") as src, dest_path.open("wb") as dst:
                dst.write(src.read())
            extracted.append(str(dest_path))

    if not target_raw_path.is_file():
        raise FileNotFoundError(
            f"Archive downloaded from {url}, but '{target_raw_path}' was not extracted."
        )
    print(f"Extracted files: {', '.join(extracted)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for dataset verification/download."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify data/raw/hour.csv exists, validate SHA-256 checksum and schema, "
            "and optionally download from the UCI repository if missing."
        )
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_PATH,
        help="Path to the raw hourly CSV dataset (default: data/raw/hour.csv).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and extract the dataset from UCI if --raw-path is missing.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=EXPECTED_HOUR_CSV_SHA256,
        help="Expected SHA-256 hex digest of hour.csv (pass empty string to skip).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Verify raw dataset availability, checksum, schema, and print summary."""
    args = parse_args(argv)
    raw_path: Path = args.raw_path

    if not raw_path.is_file():
        if not args.download:
            print(
                f"Error: Raw dataset not found at '{raw_path}'. "
                "Re-run with --download to fetch it from UCI.",
                file=sys.stderr,
            )
            return 1
        download_and_extract_dataset(raw_path)

    actual_sha256 = compute_file_sha256(raw_path)
    if args.expected_sha256 and actual_sha256.lower() != args.expected_sha256.lower():
        print(
            f"Error: SHA-256 mismatch for '{raw_path}'.\n"
            f"  Expected: {args.expected_sha256}\n"
            f"  Actual:   {actual_sha256}",
            file=sys.stderr,
        )
        return 1

    df, quality_report, verified_sha = load_raw_data(raw_path)

    print("=== UCI Bike Sharing Raw Dataset Summary ===")
    print(f"File Path       : {raw_path}")
    print(f"SHA-256         : {verified_sha} (verified)")
    print(f"Record Count    : {quality_report['row_count']:,}")
    print(f"Column Count    : {quality_report['column_count']}")
    print(
        f"Date Coverage   : {quality_report['date_min']} to {quality_report['date_max']}"
    )
    print(
        f"Target (cnt)    : min={quality_report['target_min']:.0f}, "
        f"max={quality_report['target_max']:.0f}, "
        f"mean={quality_report['target_mean']:.2f}, "
        f"std={quality_report['target_std']:.2f}"
    )
    print(f"Missing Values  : {quality_report['missing_values_total']}")
    print(f"Duplicate Rows  : {quality_report['duplicate_rows']}")
    print("\nSchema:")
    for col in df.columns:
        print(f"  - {col:<12s} | dtype={df[col].dtype!s:<8s} | nulls={int(df[col].isna().sum())}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
