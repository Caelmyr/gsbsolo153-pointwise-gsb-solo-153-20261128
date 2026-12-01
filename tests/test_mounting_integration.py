"""Persistence and HTTP integration for mounting slips and back-checks."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from ringbench.demo import survey_frames
from ringbench.store import MissingRecord, WorkspaceStore
from ringbench.web import create_app

from tests.test_mounting import TEACHING, _synthetic_payload


class MountingStoreTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.store = WorkspaceStore(Path(self.root.name))
        workspace = self.store.create_workspace("Mounting survey", "Bench bay")
        self.workspace_id = workspace["id"]
        frames = survey_frames()
        self.before = self.store.add_capture(self.workspace_id, frames[0])
        self.after = self.store.add_capture(self.workspace_id, frames[1])

    def tearDown(self):
        self.root.cleanup()

    def test_slip_round_trip_and_fingerprint_check(self):
        from ringbench.mounting import plan_mounting_slip

        report = plan_mounting_slip(TEACHING)
        slip = self.store.create_mounting_slip(self.workspace_id, TEACHING, report)
        loaded = self.store.find_mounting_slip(slip["id"], self.workspace_id)
        self.assertEqual(loaded["report"]["mounting_angle"], 30.0)
        self.store.verify_mounting_slip(loaded)
        self.assertEqual(len(self.store.list_mounting_slips(self.workspace_id)), 1)

    def test_back_check_history_records_verified_and_nonconform(self):
        from ringbench.mounting import back_check, plan_mounting_slip

        report = plan_mounting_slip(TEACHING)
        slip = self.store.create_mounting_slip(self.workspace_id, TEACHING, report)
        payload = _synthetic_payload()
        good = back_check(slip["report"], payload)
        saved_good = self.store.create_mounting_check(
            slip, self.before.id, self.after.id, payload, good
        )
        self.assertEqual(saved_good["status"], "verified")

        bad_payload = _synthetic_payload(held_out_offset=(6.0, 0.0))
        bad = back_check(slip["report"], bad_payload)
        saved_bad = self.store.create_mounting_check(
            slip, self.before.id, self.after.id, bad_payload, bad
        )
        self.assertEqual(saved_bad["status"], "nonconform")
        history = self.store.list_mounting_checks(slip["id"])
        self.assertEqual(sorted(row["status"] for row in history), ["nonconform", "verified"])
        self.assertEqual({row["before_capture_id"] for row in history}, {self.before.id})

    def test_foreign_workspace_slip_is_missing(self):
        from ringbench.mounting import plan_mounting_slip

        slip = self.store.create_mounting_slip(
            self.workspace_id, TEACHING, plan_mounting_slip(TEACHING)
        )
        other = self.store.create_workspace("Other survey", "")
        with self.assertRaises(MissingRecord):
            self.store.find_mounting_slip(slip["id"], other["id"])


class MountingAPITests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.app = create_app(Path(self.root.name))
        self.client = self.app.test_client()
        created = self.client.post("/api/workspaces", json={"title": "API mounting", "location": ""})
        self.workspace_id = created.get_json()["id"]
        for frame in survey_frames()[:2]:
            self._upload(frame)
        captures = self.client.get(f"/api/workspaces/{self.workspace_id}").get_json()["captures"]
        self.before_id, self.after_id = [item["id"] for item in captures[:2]]

    def tearDown(self):
        self.root.cleanup()

    def _upload(self, frame):
        from io import BytesIO
        from PIL import Image

        buffer = BytesIO()
        Image.fromarray(frame.rgb).save(buffer, format="PNG")
        buffer.seek(0)
        response = self.client.post(
            f"/api/workspaces/{self.workspace_id}/captures",
            data={
                "photo": (buffer, "section.png"),
                "name": frame.metadata.name,
                "mm_per_pixel": str(frame.metadata.mm_per_pixel),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)

    def test_plan_save_and_verify_flow(self):
        plan = self.client.post(
            f"/api/workspaces/{self.workspace_id}/mounting/plan", json=TEACHING
        ).get_json()
        self.assertEqual(plan["report"]["mounting_angle"], 30.0)

        saved = self.client.post(
            f"/api/workspaces/{self.workspace_id}/mounting/slips", json=TEACHING
        )
        self.assertEqual(saved.status_code, 201)
        slip_id = saved.get_json()["id"]

        payload = _synthetic_payload()
        payload.update(before_capture_id=self.before_id, after_capture_id=self.after_id)
        preview = self.client.post(slip_url(slip_id, "check/preview"), json=payload)
        self.assertEqual(preview.get_json()["report"]["status"], "verified")

        stored = self.client.post(slip_url(slip_id, "check"), json=payload)
        self.assertEqual(stored.status_code, 201)
        self.assertEqual(stored.get_json()["status"], "verified")

        detail = self.client.get(slip_url(slip_id)).get_json()
        self.assertEqual(len(detail["checks"]), 1)

    def test_incomplete_evidence_previews_but_cannot_be_saved(self):
        slip_id = self.client.post(
            f"/api/workspaces/{self.workspace_id}/mounting/slips", json=TEACHING
        ).get_json()["id"]
        preview = self.client.post(slip_url(slip_id, "check/preview"), json={})
        body = preview.get_json()["report"]
        self.assertEqual(body["status"], "incomplete")
        self.assertIn("before_origins", body["missing_evidence"])

        refused = self.client.post(slip_url(slip_id, "check"), json={})
        self.assertEqual(refused.status_code, 400)

    def test_nonconform_is_persisted_for_retake_workflow(self):
        slip_id = self.client.post(
            f"/api/workspaces/{self.workspace_id}/mounting/slips", json=TEACHING
        ).get_json()["id"]
        payload = _synthetic_payload(held_out_offset=(6.0, 0.0))
        payload.update(before_capture_id=self.before_id, after_capture_id=self.after_id)
        response = self.client.post(slip_url(slip_id, "check"), json=payload)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.get_json()["status"], "nonconform")


def slip_url(slip_id, suffix=""):
    base = f"/api/mounting/slips/{slip_id}"
    return f"{base}/{suffix}" if suffix else base


if __name__ == "__main__":
    unittest.main()
