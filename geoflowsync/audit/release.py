#!/usr/bin/env python3
"""Static audit for the portable GeoFlowSync-GS release tree."""

import argparse
import json
import re
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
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

config = (root / "configs/covers_geoflowsync.py").read_text()
stage = (root / "geoflowsync/temporal/alignment.py").read_text()
formal = (root / "scripts/evaluate.sh").read_text()
support = json.loads((root / "assets/covers_eval_support.json").read_text())
public_versioned_names = []
for path in root.rglob("*"):
    if not path.is_file() or ".git" in path.parts or "third_party" in path.parts or "__pycache__" in path.parts:
        continue
    if re.search(r"(?:^|[_-])v\d+(?:[_\.-]|$)", path.name):
        public_versioned_names.append(str(path.relative_to(root)))

allowed_root_entries = {
    ".git", ".github", ".gitignore", "__pycache__", "LICENSE", "README.md",
    "SOURCE_MANIFEST.sha256", "arguments", "assets", "configs", "docs",
    "gaussian_renderer", "geoflowsync", "requirements.txt", "scene",
    "scripts", "tests", "third_party", "train.py", "utils",
}
unexpected_root_entries = sorted(
    path.name for path in root.iterdir() if path.name not in allowed_root_entries)
checks = {
    "no_private_paths": not hardcoded_private_paths,
    "teacher_is_explicit": "ED3DGS_STAGE2_TEACHER" in config,
    "dynamic_selection_is_explicit": "ED3DGS_GEOFLOW_DYNAMIC_SELECTION" in stage,
    "formal_eval_shift_locked": "ED3DGS_EVAL_THERMAL_FRAME_SHIFT=8" in formal,
    "formal_eval_no_tto_audited": "geoflowsync/audit/evaluation.py" in formal,
    "fixed_support_256": len(support.get("support_names") or []) == 256,
    "pose_lr_1e4": "thermal_pose_lr_r=1e-4" in config
        and "thermal_pose_lr_t=1e-4" in config,
    "gaussian_budget_exact": "scene_optimizer_every_iteration=True" in config,
    "public_filenames_are_release_names": not public_versioned_names,
    "root_layout_is_clean": not unexpected_root_entries,
}
report = {
    "schema": "geoflowsync_release_static_audit_v1",
    "status": "PASS" if all(checks.values()) else "FAIL",
    "checks": checks,
    "hardcoded_private_paths": hardcoded_private_paths,
    "public_versioned_names": public_versioned_names,
    "unexpected_root_entries": unexpected_root_entries,
}
print(json.dumps(report, indent=2, sort_keys=True))
if report["status"] != "PASS":
    raise SystemExit(9)
