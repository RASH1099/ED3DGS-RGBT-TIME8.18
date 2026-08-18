import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ReleaseContractTest(unittest.TestCase):
    def test_fixed_support_has_256_unique_names(self):
        support = json.loads((ROOT / "assets/covers_eval_support.json").read_text())
        names = support["support_names"]
        self.assertEqual(len(names), 256)
        self.assertEqual(len(set(names)), 256)

    def test_portable_teacher_and_dynamic_inputs(self):
        config = (ROOT / "configs/covers_geoflowsync.py").read_text()
        stage = (ROOT / "geoflowsync/temporal/alignment.py").read_text()
        self.assertIn("ED3DGS_STAGE2_TEACHER", config)
        self.assertIn("ED3DGS_GEOFLOW_DYNAMIC_SELECTION", stage)
        self.assertNotIn("/home/" + "jiangzhenghan", config + stage)

    def test_exact_scene_budget_and_pose_lr(self):
        config = (ROOT / "configs/covers_geoflowsync.py").read_text()
        self.assertIn("scene_optimizer_every_iteration=True", config)
        self.assertIn("scene_optimizer_target_steps=ITERATIONS", config)
        self.assertIn("thermal_pose_lr_r=1e-4", config)
        self.assertIn("thermal_pose_lr_t=1e-4", config)

    def test_formal_evaluation_is_locked_and_no_tto_audited(self):
        script = (ROOT / "scripts/evaluate.sh").read_text()
        self.assertIn("ED3DGS_EVAL_THERMAL_FRAME_SHIFT=8", script)
        self.assertIn("geoflowsync/audit/ground_truth.py", script)
        self.assertIn("geoflowsync/audit/renderer_clock.py", script)
        self.assertIn("geoflowsync/audit/evaluation.py", script)

    def test_public_filenames_have_no_experiment_version_suffixes(self):
        versioned = []
        for path in ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts or "third_party" in path.parts or "__pycache__" in path.parts:
                continue
            if re.search(r"(?:^|[_-])v\d+(?:[_\.-]|$)", path.name):
                versioned.append(str(path.relative_to(ROOT)))
        self.assertEqual(versioned, [])


if __name__ == "__main__":
    unittest.main()
