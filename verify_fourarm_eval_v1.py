#!/usr/bin/env python3
"""Fail-closed verifier for one arm of the matched Covers test panel."""

import argparse
import hashlib
import json
import math
from pathlib import Path


METRICS = ("PSNR", "SSIM", "LPIPS_VGG", "LPIPS_ALEX")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_manifest(path):
    for line in path.read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        filename = filename.lstrip(" *")
        if sha256(Path(filename)) != expected:
            raise RuntimeError(f"Model hash changed: {filename}")


parser = argparse.ArgumentParser()
parser.add_argument("--arm", required=True,
                    choices=("baseline", "time_only", "pose_only", "full"))
parser.add_argument("--eval-root", required=True, type=Path)
parser.add_argument("--model-manifest", required=True, type=Path)
args = parser.parse_args()

check_manifest(args.model_manifest)
contract = json.loads((args.eval_root / "render_contract.json").read_text())
if (contract.get("schema") != "covers_r25_fourarm_eval_v2"
        or contract.get("status") != "PASS"
        or contract.get("arm") != args.arm):
    raise RuntimeError("Invalid render contract")
if (contract.get("synthetic_test_shift_frames") != 8
        or contract.get("train_shift_frames") != 0
        or contract.get("rendered_support_count") != 256
        or contract.get("support_names_sha256") !=
        "e643c5c4575f301557f3cb706727654f5347cb0662bd20d3611be04d1ec025d6"
        or not contract.get("truth_metadata_cleared_before_forward")
        or contract.get("renderer_reads_shift_truth")
        or contract.get("test_time_pose_or_fov_optimization")):
    raise RuntimeError("Evaluation protocol mismatch")
time_enabled = args.arm in {"time_only", "full"}
expected_offset = float(contract["applied_offset_frames"])
if (bool(contract.get("renderer_temporal_branch_applied_all")) != time_enabled
        or abs(float(contract["renderer_actual_delta_min_frames"])
               - expected_offset) > 5e-4
        or abs(float(contract["renderer_actual_delta_max_frames"])
               - expected_offset) > 5e-4
        or not (args.eval_root / "renderer_time_trace.json").is_file()):
    raise RuntimeError("Renderer-consumed clock audit failed")

method = contract["method"]
metrics = {}
counts = {}
names = None
for modality in ("rgb", "thermal"):
    base = args.eval_root / "test" / method / f"test_{modality}"
    render_names = sorted(path.name for path in (base / "renders").glob("*.png"))
    gt_names = sorted(path.name for path in (base / "gt").glob("*.png"))
    if render_names != gt_names or len(render_names) != 256:
        raise RuntimeError(f"Image contract failed for {modality}")
    if names is not None and render_names != names:
        raise RuntimeError("RGB/Thermal output names differ")
    names = render_names
    counts[f"{modality}_renders"] = len(render_names)
    counts[f"{modality}_gt"] = len(gt_names)
    payload = json.loads((args.eval_root / f"results_{modality}_new.json").read_text())
    values = payload[method]
    if set(values) != set(METRICS) or not all(
            math.isfinite(float(values[key])) for key in METRICS):
        raise RuntimeError(f"Invalid metrics for {modality}")
    metrics[modality] = {key: float(values[key]) for key in METRICS}

check_manifest(args.model_manifest)
audit = {
    "schema": "covers_r25_fourarm_eval_audit_v2",
    "status": "PASS",
    "arm": args.arm,
    "support_count": 256,
    "support_names_sha256": contract["support_names_sha256"],
    "test_time_optimization": False,
    "model_hashes_unchanged": True,
    "contract": contract,
    "counts": counts,
    "metrics": metrics,
}
path = args.eval_root / "fourarm_eval_audit_v1.json"
if path.exists():
    raise RuntimeError("Refusing existing evaluation audit")
path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
print("R25_FOURARM_EVAL_V1_PASS " + json.dumps(audit, sort_keys=True))
