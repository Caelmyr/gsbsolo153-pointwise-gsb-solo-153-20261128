"""End-to-end API checks for focus brackets and edge overshoot via the Flask app."""

import io

from ringbench.demo import survey_frames
from ringbench.frame import pack_frame
from ringbench.web import create_app


def upload_frame(client, workspace_id, frame):
    data = io.BytesIO()
    pack_frame(frame, data)
    # Re-encode an in-memory PNG for the upload endpoint.
    from ringbench.render import png_bytes

    photo = io.BytesIO(png_bytes(frame.rgb))
    support = io.BytesIO(png_bytes((frame.valid * 255).astype("uint8")))
    payload = {
        "name": frame.metadata.name, "mm_per_pixel": str(frame.metadata.mm_per_pixel),
        "photo": (photo, "photo.png"), "support": (support, "support.png"),
    }
    response = client.post(f"/api/workspaces/{workspace_id}/captures", data=payload,
                           content_type="multipart/form-data")
    assert response.status_code == 201, response.get_json()
    return response.get_json()["id"]


def main():
    app = create_app(data_root="/tmp/ringbench-api-smoke")
    client = app.test_client()
    created = client.post("/api/workspaces", json={"title": "API smoke", "location": "bench"})
    workspace = created.get_json()["id"]

    frames = survey_frames()
    for frame in frames[:2]:
        upload_frame(client, workspace, frame)
    overview = client.get(f"/api/workspaces/{workspace}").get_json()
    captures = overview["captures"]
    first_id, second_id = captures[0]["id"], captures[1]["id"]

    tools = client.get("/api/tools").get_json()["tools"]
    assert "focus-brackets" in tools and tools["focus-brackets"]["maximum"] == 2
    assert tools["edge-resolution"]["defaults"]["overshoot_limit"] == 0.02

    # Preview both priorities inside the same rectangle, then save the adopted one.
    rectangle = {"points": [[40, 40], [410, 40], [410, 240], [40, 240]]}
    for priority in ("coverage", "weakest"):
        body = {
            "operation": "focus-brackets", "captures": [first_id, second_id], "save": False,
            "params": {"focus_priority": priority, **rectangle},
        }
        response = client.post(f"/api/workspaces/{workspace}/measure", json=body)
        assert response.status_code == 200, response.get_json()
        report = response.get_json()["report"]
        assert report["statistics"]["focus_priority"] == priority
        assert len(report["captures"]) == 2

    save_body = {
        "operation": "focus-brackets", "captures": [first_id, second_id], "save": True,
        "params": {"focus_priority": "weakest", **rectangle},
    }
    saved = client.post(f"/api/workspaces/{workspace}/measure", json=save_body)
    assert saved.status_code == 201, saved.get_json()
    focus_result = saved.get_json()
    focus_id = focus_result["id"]
    assert [c["id"] for c in focus_result["report"]["captures"]] == [first_id, second_id]

    layers = client.get(f"/api/results/{focus_id}/layers").get_json()["layers"]
    assert "uncertain" in layers
    image = client.get(f"/api/results/{focus_id}/view.png?layer=uncertain")
    assert image.status_code == 200 and image.data[:8] == b"\x89PNG\r\n\x1a\n"
    reproduce = client.post(f"/api/results/{focus_id}/reproduce", json={})
    assert reproduce.status_code == 200 and reproduce.get_json()["match"] is True
    table = client.get(f"/api/results/{focus_id}/table.csv?name=windows")
    assert table.status_code == 200 and b"first_relative_sharpness" in table.data

    # Edge resolution with overshoot: build and upload a slanted-edge target frame.
    import numpy as np
    from ringbench.colour import linear_to_srgb
    from ringbench.frame import Frame, Scene
    from ringbench.optical_quality import _edge_geometry

    h, w = 220, 260
    yy, xx = np.indices((h, w))
    edge_y = 110 + 0.15 * (xx - w / 2)
    linear = np.where(yy < edge_y, 0.72, 0.18)
    markers = np.array([[128.0, 40.0], [134.0, 180.0]])
    geometry = _edge_geometry(markers, (h, w))
    ring = (geometry.signed_distance < -7.5) & (geometry.signed_distance >= -10.0)
    linear = np.where(ring, 0.9, linear)
    rgb = linear_to_srgb(np.repeat(linear[..., None], 3, axis=2))
    target = Frame(rgb, np.ones((h, w), dtype=bool),
                   Scene.read({"name": "edge target", "mm_per_pixel": 0.01}))
    edge_id = upload_frame(client, workspace, target)

    edge_body = {
        "operation": "edge-resolution", "captures": [edge_id], "save": True,
        "params": {"markers": markers.tolist(), "half_width_px": 12.0, "overshoot_limit": 0.02},
    }
    edge_saved = client.post(f"/api/workspaces/{workspace}/measure", json=edge_body)
    assert edge_saved.status_code == 201, edge_saved.get_json()
    edge_result = edge_saved.get_json()
    assert edge_result["report"]["overshoot"]["overshoot"] is True
    assert edge_result["report"]["statistics"]["overshoot"] is True
    assert edge_result["report"]["statistics"]["mtf50_cycles_per_px"] is not None

    # A loose limit on the same archive must clear the flag but keep the same MTF.
    calm = client.post(f"/api/workspaces/{workspace}/measure", json={
        "operation": "edge-resolution", "captures": [edge_id], "save": False,
        "params": {"markers": markers.tolist(), "half_width_px": 12.0, "overshoot_limit": 0.5},
    })
    calm_report = calm.get_json()["report"]
    assert calm_report["overshoot"]["overshoot"] is False
    assert calm_report["statistics"]["mtf50_cycles_per_px"] == edge_result["report"]["statistics"]["mtf50_cycles_per_px"]

    # The flagged finding stays review-eligible: overshoot is a mark, not a hard block.
    detail = client.get(f"/api/results/{edge_result['id']}").get_json()
    assert detail["review"]["eligibility"]["eligible"] is True
    review = client.post(f"/api/results/{edge_result['id']}/review",
                         json={"status": "verified", "revision": 0, "reviewer": "AB", "note": "overshoot noted"})
    assert review.status_code == 201, review.get_json()

    print("API SMOKE PASSED")


if __name__ == "__main__":
    main()
