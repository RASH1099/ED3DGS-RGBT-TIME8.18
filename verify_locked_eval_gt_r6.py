import argparse
import hashlib
import json
import re
from pathlib import Path


LOCKED_RGB_GT_SHA256 = "5507df722fc156e8f2d58eae2e8d938eca616434aff27c8163901212567ff064"
LOCKED_THERMAL_GT_SHA256 = "b8be8664842d247e69c51185ca1b533e04374b61078cd13c902d0c7b8e0fd596"


def image_manifest(directory: Path):
    rows = []
    for path in sorted(directory.glob("*.png")):
        rows.append((path.name, hashlib.sha256(path.read_bytes()).hexdigest()))
    payload = "\n".join(f"{name} {digest}" for name, digest in rows) + "\n"
    return len(rows), hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--render-log", required=True)
    parser.add_argument("--expected-shift", required=True, type=int)
    args = parser.parse_args()

    root = Path(args.eval_root)
    audit_path = root / "locked_gt_manifest_audit_r6.json"
    if audit_path.exists():
        raise FileExistsError(f"Refusing existing GT audit: {audit_path}")

    method_root = root / "test" / "ours_30000"
    rgb_count, rgb_digest = image_manifest(method_root / "test_rgb" / "gt")
    thermal_count, thermal_digest = image_manifest(
        method_root / "test_thermal" / "gt")
    log_text = Path(args.render_log).read_text(errors="replace")
    pattern = re.compile(
        rf"\[TemporalCorruption\] split=test requested_shift={args.expected_shift} "
        rf"effective_shift={args.expected_shift} .* shifted=258/266 boundary_identity=8")
    checks = {
        "loader_effective_shift_exact": bool(pattern.search(log_text)),
        "rgb_count_256": rgb_count == 256,
        "thermal_count_256": thermal_count == 256,
        "rgb_gt_matches_locked_reference": rgb_digest == LOCKED_RGB_GT_SHA256,
        "thermal_gt_matches_locked_reference": (
            thermal_digest == LOCKED_THERMAL_GT_SHA256),
    }
    if not all(checks.values()):
        raise RuntimeError(json.dumps({
            "checks": checks,
            "rgb_count": rgb_count,
            "thermal_count": thermal_count,
            "rgb_gt_sha256": rgb_digest,
            "thermal_gt_sha256": thermal_digest,
        }, sort_keys=True))

    audit = {
        "schema": "covers_r25_locked_gt_manifest_audit_r6",
        "status": "PASS",
        "expected_shift_frames": args.expected_shift,
        "checks": checks,
        "rgb_gt_sha256": rgb_digest,
        "thermal_gt_sha256": thermal_digest,
        "reference_protocol": "r25-clockeval-v2",
    }
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print("R6_LOCKED_GT_MANIFEST_PASS " + json.dumps(audit, sort_keys=True))


if __name__ == "__main__":
    main()
