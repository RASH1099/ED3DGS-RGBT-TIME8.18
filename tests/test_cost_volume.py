#!/usr/bin/env python3
"""CPU mechanical tests for the GeoFlowSync soft cost-volume operator."""

import math
import unittest

from geoflowsync.temporal.cost_volume import full_support_items, soft_volume


GRID = tuple(float(value) for value in range(-24, 25, 4))


def quadratic(center, scale=1.0, shift=0.0):
    return [shift + scale * ((value - center) / 8.0) ** 2 for value in GRID]


class SoftVolumeTests(unittest.TestCase):
    def test_full_support_has_every_registered_pair(self):
        items = full_support_items("left")
        self.assertEqual(len(items), 213)
        self.assertEqual(sorted(set(center for _, center, _ in items)),
                         list(range(29, 100)))
        self.assertEqual(sorted(set(stride for _, _, stride in items)),
                         [1, 2, 4])

    def test_recovers_single_well_and_is_differentiable(self):
        report = soft_volume(GRID, quadratic(8.0), device="cpu")
        self.assertLess(abs(report["delta_final_side_frames"] - 8.0), 0.25)
        self.assertGreaterEqual(report["differentiable_cells"], 2)
        self.assertTrue(all(math.isfinite(value)
                            for value in report["energy_gradient"]))
        entropies = [row["normalized_entropy"]
                     for row in report["stages"]]
        self.assertTrue(all(right <= left
                            for left, right in zip(entropies, entropies[1:])))

    def test_affine_energy_normalization_is_invariant(self):
        reference = soft_volume(GRID, quadratic(-8.0), device="cpu")
        transformed = soft_volume(
            GRID, quadratic(-8.0, scale=7.0, shift=19.0), device="cpu")
        self.assertLess(abs(reference["delta_final_side_frames"]
                            - transformed["delta_final_side_frames"]), 1.0e-10)

    def test_flat_volume_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError,
                                    "Degenerate cost-volume scale"):
            soft_volume(GRID, [1.0] * len(GRID), device="cpu")


if __name__ == "__main__":
    unittest.main()
