"""Tests for conditioning mounting-slip planning and the affine back-check."""

import math
import unittest

import numpy as np

from ringbench.mounting import back_check, bench_angle, plan_mounting_slip
from ringbench.values import InputError


TEACHING = {
    "radial_retention": 0.98,
    "tangential_retention": 0.90,
    "minimum_retention": 0.945,
}


class MountingPlannerTests(unittest.TestCase):
    def test_teaching_board_cannot_serve_both_oblique_stations(self):
        slip = plan_mounting_slip(TEACHING)
        self.assertEqual(slip["mounting_angle"], 30.0)
        self.assertEqual(slip["decision"], "single-station")
        self.assertEqual(slip["feasible_window"], [17.99, 42.01])
        signed = {row["label"] for row in slip["rulers"] if row["signed_for_delivery"]}
        self.assertIn("horizontal bench ruler", signed)
        self.assertIn("side-photo locating ruler", signed)
        self.assertNotIn("projection alignment ruler", signed)
        self.assertEqual(slip["blocked_stations"], ["projection"])

    def test_predicted_retentions_match_plane_decomposition(self):
        slip = plan_mounting_slip(TEACHING)
        rows = {row["label"]: row for row in slip["rulers"]}
        self.assertAlmostEqual(rows["horizontal bench ruler"]["predicted_retention"], 0.96062, places=4)
        self.assertAlmostEqual(rows["side-photo locating ruler"]["predicted_retention"], 0.96062, places=4)
        self.assertAlmostEqual(rows["projection alignment ruler"]["predicted_retention"], 0.9, places=4)

    def test_half_turn_equivalence_keeps_angles_below_180(self):
        slip = plan_mounting_slip(TEACHING)
        for ruler in slip["rulers"]:
            for low, high in ruler["feasible_mounting_intervals"]:
                self.assertGreaterEqual(low, 0.0)
                self.assertLessEqual(high, 180.0)
                self.assertLess(low, high)

    def test_generous_minimum_serves_all_stations(self):
        spec = dict(TEACHING, minimum_retention=0.90)
        slip = plan_mounting_slip(spec)
        self.assertEqual(slip["decision"], "all-stations")
        self.assertTrue(all(row["signed_for_delivery"] for row in slip["rulers"]))

    def test_horizontal_ruler_is_required(self):
        spec = dict(TEACHING, rulers=[
            {"label": "only oblique", "angle": 60, "station": "side-photo", "role": "oblique"}
        ])
        with self.assertRaises(InputError):
            plan_mounting_slip(spec)

    def test_duplicate_ruler_angles_rejected(self):
        with self.assertRaises(InputError):
            plan_mounting_slip(dict(TEACHING, rulers=[
                {"label": "horizontal bench ruler", "angle": 0, "station": "bench", "role": "horizontal"},
                {"label": "duplicate", "angle": 0, "station": "x", "role": "oblique"},
            ]))

    def test_radial_factor_must_lead_tangential(self):
        with self.assertRaises(InputError):
            plan_mounting_slip({"radial_retention": 0.8, "tangential_retention": 0.95,
                                "minimum_retention": 0.945})

    def test_bench_angle_is_counter_clockwise_half_turn(self):
        self.assertAlmostEqual(bench_angle(np.array([1.0, 0.0])), 0.0)
        self.assertAlmostEqual(bench_angle(np.array([0.0, 1.0])), 90.0)
        self.assertAlmostEqual(bench_angle(np.array([-1.0, 0.0])), 0.0)
        self.assertAlmostEqual(bench_angle(np.array([0.0, -1.0])), 90.0)


def _synthetic_payload(*, jitter=0.002, held_out_offset=(0.0, 0.0), wrong_axis=False):
    theta = math.radians(30.0)
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    deformation = np.array([[0.98, 0.012], [0.0, 0.90]])
    linear = rotation @ deformation @ rotation.T
    before = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 8.0], [0.0, 8.0]])
    after = np.linalg.solve(linear.T, (before - np.array([0.5, -0.3])).T).T
    rng = np.random.default_rng(1)
    after[:3] += rng.normal(0.0, jitter, (3, 2))
    after[3] += np.asarray(held_out_offset, dtype=float)
    scale = 0.02
    radial = np.array([math.cos(theta), math.sin(theta)]) * 30.0
    before_axis = [before[0].tolist(), (before[0] + radial).tolist()]
    after_axis = [after[0].tolist(), (after[0] + linear @ radial).tolist()]
    if wrong_axis:
        after_axis = [after[0].tolist(), (after[0] + np.array([0.0, 30.0])).tolist()]
    return {
        "before_origins": (before / scale).tolist(),
        "after_origins": (after / scale).tolist(),
        "before_radial_axis": (np.asarray(before_axis) / scale).tolist(),
        "after_radial_axis": (np.asarray(after_axis) / scale).tolist(),
        "mm_per_pixel_before": scale,
        "mm_per_pixel_after": scale,
        "point_tolerance_mm": 0.05,
        "orientation_tolerance_deg": 1.0,
        "check_origin": 4,
    }


class AffineBackCheckTests(unittest.TestCase):
    def setUp(self):
        self.slip = plan_mounting_slip(TEACHING)

    def test_conforming_return_verifies(self):
        report = back_check(self.slip, _synthetic_payload())
        self.assertEqual(report["status"], "verified")
        self.assertTrue(report["conforms"])
        self.assertTrue(report["fourth_origin_within_tolerance"])
        self.assertTrue(report["orientation"]["within_tolerance"])
        horizontal = next(row for row in report["rulers"] if row["role"] == "horizontal")
        self.assertAlmostEqual(horizontal["measured_retention"], 0.96062, delta=0.01)
        # Only signed rulers gate verification.
        unsigned = next(row for row in report["rulers"] if not row["signed_for_delivery"])
        self.assertFalse(unsigned["meets_minimum"])

    def test_held_out_fourth_origin_beyond_tolerance_is_nonconform(self):
        payload = _synthetic_payload(held_out_offset=(5.0, 0.0))
        report = back_check(self.slip, payload)
        self.assertEqual(report["status"], "nonconform")
        self.assertFalse(report["fourth_origin_within_tolerance"])
        self.assertGreater(report["held_out_residual_mm"], report["point_tolerance_mm"])

    def test_orientation_mismatch_is_nonconform(self):
        report = back_check(self.slip, _synthetic_payload(wrong_axis=True))
        self.assertEqual(report["status"], "nonconform")
        self.assertFalse(report["orientation"]["within_tolerance"])

    def test_half_turn_orientation_signatures_equivalent(self):
        payload = _synthetic_payload()
        # Reversing the radial axis direction must not change the half-turn angle.
        payload["after_radial_axis"] = [payload["after_radial_axis"][1], payload["after_radial_axis"][0]]
        report = back_check(self.slip, payload)
        self.assertTrue(report["orientation"]["within_tolerance"])

    def test_collinear_origins_rejected(self):
        payload = _synthetic_payload()
        payload["before_origins"] = [[0, 0], [5, 0], [9, 0], [12, 0]]
        with self.assertRaises(InputError):
            back_check(self.slip, payload)

    def test_scale_mismatch_rejected(self):
        payload = _synthetic_payload()
        payload["mm_per_pixel_after"] = 0.05
        with self.assertRaises(InputError):
            back_check(self.slip, payload)

    def test_held_out_origin_number_must_be_one_to_four(self):
        payload = _synthetic_payload()
        payload["check_origin"] = 5
        with self.assertRaises(InputError):
            back_check(self.slip, payload)

    def test_reflected_transform_rejected(self):
        payload = _synthetic_payload()
        payload["after_origins"][1][0] *= -1.0
        with self.assertRaises(InputError):
            back_check(self.slip, payload)

    def test_oblique_rulers_need_affine_not_edge_scaling(self):
        # An isotropic edge scaling would hide the directional loss; the affine map must
        # report different retention along the two oblique bench directions.
        report = back_check(self.slip, _synthetic_payload())
        rates = {row["bench_angle"]: row["measured_retention"] for row in report["rulers"]}
        self.assertGreater(abs(rates[60.0] - rates[120.0]), 0.04)


if __name__ == "__main__":
    unittest.main()
