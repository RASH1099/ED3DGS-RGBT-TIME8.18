#!/usr/bin/env python3
"""Regression test for exact restoration of temporary camera overrides."""

import torch

from run_geoflowsync_gate_v1 import clocked_camera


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


def test_absent_override_is_deleted():
    camera = FakeCamera()
    assert not hasattr(camera, "nctc_temporal_offset_raw_override")
    with clocked_camera(camera, 12.0, torch.tensor(2.0), 23.0):
        assert hasattr(camera, "nctc_temporal_offset_raw_override")
    assert not hasattr(camera, "nctc_temporal_offset_raw_override")
    assert camera.frame_no == 10.0
    assert camera.temporal_alignment_enabled is False


def test_existing_override_is_restored_after_exception():
    camera = FakeCamera()
    original = torch.tensor(0.25)
    camera.nctc_temporal_offset_raw_override = original
    try:
        with clocked_camera(camera, 12.0, torch.tensor(2.0), 23.0):
            raise ValueError("forced test exception")
    except ValueError:
        pass
    assert camera.nctc_temporal_offset_raw_override is original
    assert camera.frame_no == 10.0


if __name__ == "__main__":
    test_absent_override_is_deleted()
    test_existing_override_is_restored_after_exception()
    print("GEOFLOW_CAMERA_OVERRIDE_RESTORE_TEST_PASS")
