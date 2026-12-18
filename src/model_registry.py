"""Model versioning, lineage registry, promotion gating, and rollback utilities."""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SEMVER_PATTERN = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def _parse_semver(version: str) -> tuple[int, int, int] | None:
    """Parse a semantic version string such as 'v1.0.2' into a (major, minor, patch) tuple."""
    match = _SEMVER_PATTERN.match(version.strip())
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON payload cleanly with UTF-8 encoding and parent directory creation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_registry(registry_path: str | Path) -> dict[str, Any]:
    """Load the model registry JSON file, or return an empty registry structure if missing."""
    path = Path(registry_path)
    if not path.is_file():
        return {"active_version": None, "versions": []}

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise TypeError(f"Registry file must contain a JSON object: {path}")

    versions = data.get("versions", [])
    if not isinstance(versions, list):
        raise TypeError(f"Registry 'versions' field must be a list: {path}")

    return {
        "active_version": data.get("active_version"),
        "versions": versions,
    }


def get_next_version(registry_path: str | Path) -> str:
    """Return the next semantic version string ('v1.0.0' if missing/empty, else patch + 1)."""
    registry = load_registry(registry_path)
    versions = registry.get("versions", [])
    if not versions:
        return "v1.0.0"

    parsed_versions: list[tuple[int, int, int]] = []
    for entry in versions:
        if isinstance(entry, dict) and isinstance(entry.get("model_version"), str):
            parsed = _parse_semver(entry["model_version"])
            if parsed is not None:
                parsed_versions.append(parsed)

    if not parsed_versions:
        return "v1.0.0"

    major, minor, patch = max(parsed_versions)
    return f"v{major}.{minor}.{patch + 1}"


def register_model_version(
    registry_path: str | Path,
    version: str,
    metadata: dict[str, Any],
    status: str = "approved",
) -> dict[str, Any]:
    """Register or update a model version entry in registry.json and persist it."""
    path = Path(registry_path)
    registry = load_registry(path)
    now_utc = datetime.now(UTC).isoformat()

    metrics = metadata.get("metrics", {})
    entry: dict[str, Any] = {
        "model_version": version,
        "status": status,
        "registered_at_utc": now_utc,
        "model_type": metadata.get("model_type"),
        "estimator_class": metadata.get("estimator_class"),
        "training_timestamp_utc": metadata.get("training_timestamp_utc"),
        "dataset_sha256": metadata.get("dataset_sha256"),
        "git_commit": metadata.get("git_commit"),
        "artefact_size_bytes": metadata.get("artefact_size_bytes"),
        "archived_model_path": metadata.get("archived_model_path"),
        "metrics": metrics,
        "metadata_snapshot": dict(metadata),
    }

    versions: list[dict[str, Any]] = list(registry["versions"])
    existing_idx = next(
        (idx for idx, item in enumerate(versions) if item.get("model_version") == version),
        None,
    )
    if existing_idx is not None:
        versions[existing_idx] = entry
    else:
        versions.append(entry)

    active_statuses = {"approved", "champion", "promoted"}
    active_version = version if status in active_statuses else registry.get("active_version")

    updated_registry: dict[str, Any] = {
        "active_version": active_version,
        "updated_at_utc": now_utc,
        "versions": versions,
    }
    _save_json(path, updated_registry)
    return updated_registry


def promote_candidate_if_better(
    registry_path: str | Path,
    candidate_rmse: float,
    candidate_r2: float,
    incumbent_rmse: float | None,
    min_improvement_rmse: float = 0.0,
    min_r2_threshold: float = 0.60,
) -> tuple[bool, str]:
    """Evaluate promotion gates for a retrained candidate against the current incumbent."""
    _ = load_registry(registry_path)

    if candidate_r2 < min_r2_threshold:
        msg = (
            f"Rejected: candidate R2 ({candidate_r2:.4f}) is below minimum threshold "
            f"({min_r2_threshold:.4f})."
        )
        return False, msg

    if incumbent_rmse is None:
        msg = (
            f"Promoted: no incumbent RMSE present; candidate satisfies R2 >= {min_r2_threshold:.4f} "
            f"(RMSE={candidate_rmse:.4f})."
        )
        return True, msg

    improvement = float(incumbent_rmse) - float(candidate_rmse)
    if improvement >= float(min_improvement_rmse):
        msg = (
            f"Promoted: candidate RMSE ({candidate_rmse:.4f}) improves over incumbent "
            f"({incumbent_rmse:.4f}) by {improvement:.4f} (>= {min_improvement_rmse:.4f}) "
            f"with R2={candidate_r2:.4f}."
        )
        return True, msg

    msg = (
        f"Rejected: RMSE improvement ({improvement:.4f}) is below required minimum "
        f"({min_improvement_rmse:.4f}); candidate={candidate_rmse:.4f}, "
        f"incumbent={incumbent_rmse:.4f}."
    )
    return False, msg


def rollback_to_version(
    registry_path: str | Path,
    metadata_path: str | Path,
    champion_model_path: str | Path,
    target_version: str,
) -> dict[str, Any]:
    """Roll back active champion metadata and model artefact (if archived) to target_version."""
    reg_path = Path(registry_path)
    meta_path = Path(metadata_path)
    champ_path = Path(champion_model_path)

    registry = load_registry(reg_path)
    versions: list[dict[str, Any]] = list(registry.get("versions", []))
    target_entry = next(
        (item for item in versions if item.get("model_version") == target_version),
        None,
    )
    if target_entry is None:
        raise ValueError(f"Target version '{target_version}' was not found in registry: {reg_path}")

    now_utc = datetime.now(UTC).isoformat()

    # Copy archived model artefact back to champion_model_path if available
    candidate_archive_paths = [
        target_entry.get("archived_model_path"),
        str(champ_path.parent / "versions" / target_version / "model.joblib"),
    ]
    for archived in candidate_archive_paths:
        if archived:
            archived_path = Path(archived)
            if archived_path.is_file():
                champ_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(archived_path, champ_path)
                break

    # Reconstruct metadata.json from archived snapshot or existing metadata.json
    restored_metadata: dict[str, Any] = {}
    if isinstance(target_entry.get("metadata_snapshot"), dict):
        restored_metadata = dict(target_entry["metadata_snapshot"])
    elif meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as handle:
            restored_metadata = json.load(handle)

    restored_metadata["model_version"] = target_version
    if target_entry.get("model_type") is not None:
        restored_metadata["model_type"] = target_entry["model_type"]
    if target_entry.get("metrics"):
        restored_metadata["metrics"] = target_entry["metrics"]
    restored_metadata["rolled_back_at_utc"] = now_utc
    _save_json(meta_path, restored_metadata)

    # Update registry active_version and status
    for item in versions:
        if item.get("model_version") == target_version:
            item["status"] = "champion"
            item["rolled_back_at_utc"] = now_utc
        elif item.get("status") == "champion":
            item["status"] = "archived"

    updated_registry: dict[str, Any] = {
        "active_version": target_version,
        "updated_at_utc": now_utc,
        "versions": versions,
    }
    _save_json(reg_path, updated_registry)
    return updated_registry
