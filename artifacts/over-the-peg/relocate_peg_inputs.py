#!/usr/bin/env python3
"""Copy and relocate the preserved peg reference without changing its data."""

import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    # Run inside the target checkout, whose sibling directories come from the
    # verified input archive. Never rewrite the transferred source artifacts.
    checkout = Path.cwd().resolve()
    parent = checkout.parent
    original = parent / "otp-preparation-original"
    target = parent / "otp-preparation-local"
    checkpoint = (
        parent / "otp-compliant-tcp/runs/otp-nominal-compliant-drlr/"
        "dp-train-20261218/models/final_model.pkl"
    )
    manifest = (
        parent / "otp-compliant-tcp/runs/otp-nominal-compliant-drlr/"
        "dp-working-collection-20261218/processed-train/manifest.json"
    )
    metrics_path = checkpoint.parent.parent / "training_metrics.json"
    original_metrics_path = checkpoint.parent.parent / "training_metrics.original.json"
    if target.exists():
        raise SystemExit(f"Refusing to overwrite {target}")
    if (
        sha256(checkpoint)
        != "cd8e5131ba9188635626eaa47f8c9c772238f5a29ad83e2c51c39e2e3298a652"
    ):
        raise SystemExit("DP checkpoint hash mismatch")
    if (
        sha256(manifest)
        != "b0962cbda45dfd8e89f8bb4a6aa6d9f37180acc2a54eac788b0c26176dc79578"
    ):
        raise SystemExit("Dataset manifest hash mismatch")
    if original_metrics_path.exists():
        raise SystemExit(f"Refusing to overwrite {original_metrics_path}")
    metrics = json.loads(metrics_path.read_text())
    if not metrics.get("dataset", {}).get("manifest"):
        raise SystemExit("Checkpoint training metadata has no dataset manifest")
    metadata = json.loads((original / "preparation.json").read_text())
    records = json.loads((original / "successful-reference-records.json").read_text())
    if len(records) != 100 or metadata["checkpoint_sha256"] != sha256(checkpoint):
        raise SystemExit("Unexpected reference records or checkpoint identity")
    for record in records:
        case_dir = Path(record["trajectory"]).parent.name
        if not (case_dir.startswith("case_") and case_dir[5:].isdigit()):
            raise SystemExit(f"Unexpected case directory: {case_dir}")
        folder = original / "reference-100hz" / case_dir
        for filename, field in (
            ("trajectory.npz", "trajectory_sha256"),
            ("contract.json", "contract_sha256"),
            ("model.mjb", "model_sha256"),
        ):
            if sha256(folder / filename) != record[field]:
                raise SystemExit(
                    f"Reference integrity check failed: {folder / filename}"
                )
    shutil.copytree(original, target)
    shutil.copy2(metrics_path, original_metrics_path)
    metrics["dataset"]["manifest"] = str(manifest)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    metadata["checkpoint"] = str(checkpoint)
    for record in records:
        case_dir = Path(record["trajectory"]).parent.name
        record["trajectory"] = str(
            target / "reference-100hz" / case_dir / "trajectory.npz"
        )
    (target / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (target / "successful-reference-records.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    provenance = {
        "purpose": "path relocation only; original files retained unchanged",
        "original_preparation_sha256": sha256(original / "preparation.json"),
        "original_records_sha256": sha256(
            original / "successful-reference-records.json"
        ),
        "local_preparation_sha256": sha256(target / "preparation.json"),
        "local_records_sha256": sha256(target / "successful-reference-records.json"),
        "original_training_metrics_sha256": sha256(original_metrics_path),
        "local_training_metrics_sha256": sha256(metrics_path),
        "reference_records_verified": len(records),
        "requires_new_physical_qualification": True,
    }
    (target / "relocation-provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    print(f"Verified and relocated {len(records)} reference trajectories to {target}")
    print(
        "The original qualification is invalid for the relocated preparation; "
        "requalify on this GPU."
    )


if __name__ == "__main__":
    main()
