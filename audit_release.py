#!/usr/bin/env python3
"""Static audit for the portable GeoFlowSync-GS release tree."""

import argparse
import json
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
root = args.root.resolve()

text_suffixes = {".py", ".sh", ".md", ".txt", ".json", ".yml", ".yaml"}
hardcoded_private_paths = []
private_home = "/home/" + "jiangzhenghan"
private_windows = "D:" + "\\wendang"
for path in root.rglob("*"):
    if path.is_file() and path.suffix.lower() in text_suffixes and ".git" not in path.parts:
        text = path.read_text(errors="replace")
        if private_home in text or private_windows in text:
            hardcoded_private_paths.append(str(path.relative_to(root)))

config = (root / "arguments/time_pose/covers_r25_fourarm_fullscene_v1.py").read_text()
stage = (root / "geoflow_softvolume_stage_v1.py").read_text()
formal = (root / "scripts/evaluate_covers.sh").read_text()
support = json.loads((root / "fixed_support_contract_v1.json").read_text())
checks = {
    "no_private_paths": not hardcoded_private_paths,
    "teacher_is_explicit": "ED3DGS_STAGE2_TEACHER" in config,
    "dynamic_selection_is_explicit": "ED3DGS_GEOFLOW_DYNAMIC_SELECTION" in stage,
    "formal_eval_shift_locked": "ED3DGS_EVAL_THERMAL_FRAME_SHIFT=8" in formal,
    "formal_eval_no_tto_audited": "verify_fourarm_eval_v1.py" in formal,
    "fixed_support_256": len(support.get("support_names") or []) == 256,
    "pose_lr_1e4": "thermal_pose_lr_r=1e-4" in config
        and "thermal_pose_lr_t=1e-4" in config,
    "gaussian_budget_exact": "scene_optimizer_every_iteration=True" in config,
}
report = {
    "schema": "geoflowsync_release_static_audit_v1",
    "status": "PASS" if all(checks.values()) else "FAIL",
    "checks": checks,
    "hardcoded_private_paths": hardcoded_private_paths,
}
print(json.dumps(report, indent=2, sort_keys=True))
if report["status"] != "PASS":
    raise SystemExit(9)
