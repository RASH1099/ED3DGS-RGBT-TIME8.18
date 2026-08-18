#!/usr/bin/env python3
"""Regression test for exact restoration of temporary camera overrides."""

import unittest

import torch

from geoflowsync.temporal.flow import clocked_camera


class FakeCamera:
    def __init__(self):
        self.frame_no = 10.0
        self.temporal_alignment_enabled = False
        self.temporal_observation_correction_enabled = False
        self.temporal_offset_max_frames = 24.0
        self.temporal_strict_common_support = False
        self.world_view_transform = torch.eye(4)
        self.znear = 0.01
        self.zfar = 100.0
        self.TFoVx = 1.0
        self.TFoVy = 1.0

    def get_temporal_rgb_world_view_transform(self):
        return torch.eye(4)

    def get_temporal_time(self):
        return torch.tensor(0.5)


class CameraOverrideTests(unittest.TestCase):
    def test_absent_override_is_deleted(self):
        camera = FakeCamera()
        self.assertFalse(hasattr(camera, "nctc_temporal_offset_raw_override"))
        with clocked_camera(camera, 12.0, torch.tensor(2.0), 23.0):
            self.assertTrue(hasattr(camera, "nctc_temporal_offset_raw_override"))
        self.assertFalse(hasattr(camera, "nctc_temporal_offset_raw_override"))
        self.assertEqual(camera.frame_no, 10.0)
        self.assertFalse(camera.temporal_alignment_enabled)

    def test_existing_override_is_restored_after_exception(self):
        camera = FakeCamera()
        original = torch.tensor(0.25)
        camera.nctc_temporal_offset_raw_override = original
        with self.assertRaisesRegex(ValueError, "forced test exception"):
            with clocked_camera(camera, 12.0, torch.tensor(2.0), 23.0):
                raise ValueError("forced test exception")
        self.assertIs(camera.nctc_temporal_offset_raw_override, original)
        self.assertEqual(camera.frame_no, 10.0)


if __name__ == "__main__":
    unittest.main()
