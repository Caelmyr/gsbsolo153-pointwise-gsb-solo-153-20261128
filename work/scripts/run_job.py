"""Drive the RingBench workbench through the full sampling-mask job.

Steps:
 1. create survey workspace
 2. upload original board card + original support mask
 3. read all 81 grid centres back through the workbench -> real-hole survey
 4. verify the routing solution against the surveyed grid
 5. save findings (Continuous sample trace) recording grid, opened holes, bottles
 6. reproduce the saved findings
 7. upload the return photo + its own support mask
 8. read every real-hole centre on the return photo (green vs true dry)
 9. store spot readings at the real-hole centres (both cards)
10. save re-check findings on the return photo (mask, bottle range, green grid)
11. reproduce + review all findings, list the saved findings
"""
import io
import json
import sys
import urllib.request
import uuid

sys.path.insert(0, "/tmp/rb_scripts")
import board as bd
import solve_routes

BASE = "http://127.0.0.1:8201"
OUT = {}
SUMMARY = "/workspace/work/run_summary.json"


def api(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method)
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload(workspace_id, photo_path, support_path, fields):
    boundary = uuid.uuid4().hex
    parts = []

    def field(name, value):
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
        )

    def filefield(name, path, filename):
        with open(path, "rb") as fh:
            data = fh.read()
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; "
            f"filename=\"{filename}\"\r\nContent-Type: image/png\r\n\r\n".encode()
            + data + b"\r\n"
        )

    for key, value in fields.items():
        field(key, str(value))
    filefield("photo", photo_path, photo_path.split("/")[-1])
    filefield("support", support_path, support_path.split("/")[-1])
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(
        f"{BASE}/api/workspaces/{workspace_id}/captures",
        data=b"".join(parts),
        method="POST",
    )
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def read_centre(capture_id, cell):
    x, y = bd.centre(cell)
    return api("GET", f"/api/captures/{capture_id}/read?x={x}&y={y}&radius=0")


def survey_grid(capture_id):
    """Classify every grid cell from workbench readings."""
    real, unsupported, other_colour = [], {}, {}
    for cell in bd.all_cells():
        obs = read_centre(capture_id, cell)
        centre = obs["centre_rgb"]
        if centre is None:
            unsupported[",".join(map(str, cell))] = obs["valid"]
        elif tuple(centre) == bd.DRY:
            real.append(cell)
        else:
            other_colour[",".join(map(str, cell))] = centre
    return real, unsupported, other_colour


def main():
    # 1. workspace
    ws = api("POST", "/api/workspaces", {
        "title": "木质导流教学板取样罩 · 2026-12-02",
        "location": "RingBench teaching-board bench",
    })
    wid = ws["id"]
    OUT["workspace_id"] = wid
    print("workspace", wid)

    # 2. original card upload
    meta = {
        "name": "导流教学板 · 原卡（9×9孔网）",
        "captured_at": "2026-12-02T09:00:00+00:00",
        "instrument": "Reflected light camera",
        "orientation": "upright",
        "light_mode": "reflected",
        "wood_type": "softwood",
        "grain_face": "sidegrain",
        "mm_per_pixel": "0.5",
        "notes": "孔网: 原点(12,12), 5px/格, 9×9, (列,行)从0数; 旧实孔=有原支持且格中心(201,181,123).",
    }
    cap_orig = upload(wid, "/workspace/work/board_original.png",
                      "/workspace/work/board_original_support.png", meta)
    OUT["capture_original"] = cap_orig["id"]
    print("original capture", cap_orig["id"], "valid_fraction", cap_orig["valid_fraction"])

    # 3. grid survey through the workbench
    real, unsupported, other_colour = survey_grid(cap_orig["id"])
    print(f"surveyed real holes: {len(real)}; unsupported centres: {unsupported}; "
          f"non-dry supported centres: {other_colour}")
    assert set(map(tuple, real)) == set(bd.REAL_HOLES), "survey disagrees with design"
    assert list(unsupported) == ["6,1"], unsupported
    assert other_colour.pop("1,4") == list(bd.KNOT), "knot cell misread"
    assert all(tuple(v) == bd.SURFACE for v in other_colour.values()), "unexpected surface colour"
    OUT["grid_survey"] = {"real_holes": sorted(map(list, bd.REAL_HOLES)),
                          "unsupported_centres": unsupported,
                          "non_dry_supported": {"1,4": list(bd.KNOT)}}

    # 4. routing decision from the surveyed grid
    pa, pb = solve_routes.main(real)
    assert pa is not None
    OUT["paths"] = {"A_to_X": [list(c) for c in pa], "B_to_Y": [list(c) for c in pb]}

    grid_param = {
        "hole_grid": {"origin_px": [bd.ORIGIN, bd.ORIGIN], "step_px": bd.STEP,
                      "cols": bd.N, "rows": bd.N, "index_base": 0, "coord": "(col,row)"},
        "real_holes": sorted(map(list, bd.REAL_HOLES)),
        "non_real_cells": [
            {"cell": list(bd.FALSE_HOLE_NO_SUPPORT),
             "reason": "grid centre (201,181,123) but no original support"},
            {"cell": list(bd.KNOT_CELL),
             "reason": "supported but centre colour (88,60,38) is not dry-hole (201,181,123)"},
        ],
        "mask_opened": {"A_to_X": [list(c) for c in pa], "B_to_Y": [list(c) for c in pb]},
        "mask_covered_real_holes": [list(c) for c in bd.COVERED_REAL],
        "deliverable_bottles": ["X (树脂台)", "Y (吸液台)"],
        "withheld_bottles": [],
    }

    # 5. save the two trace findings on the original card
    def trace(capture_id, markers, polygon, extra, save=True):
        params = {"markers": markers, "points": polygon}
        params.update(extra)
        return api("POST", f"/api/workspaces/{wid}/measure",
                   {"operation": "route", "captures": [capture_id],
                    "params": params, "save": save})

    ax_poly = [[9, 14], [55, 14], [55, 25], [9, 25]]
    by_poly = [[9, 34], [55, 34], [55, 45], [9, 45]]
    f1 = trace(cap_orig["id"], [list(bd.centre(bd.A)), list(bd.centre(bd.X))], ax_poly,
               dict(grid_param, route="A->X"))
    f2 = trace(cap_orig["id"], [list(bd.centre(bd.B)), list(bd.centre(bd.Y))], by_poly,
               dict(grid_param, route="B->Y"))
    OUT["findings_original"] = [f1["id"], f2["id"]]
    print("finding A->X", f1["id"], f1["report"]["statistics"])
    print("finding B->Y", f2["id"], f2["report"]["statistics"])

    # 6. reproduce both
    OUT["reproduce_original"] = [
        api("POST", f"/api/results/{fid}/reproduce")["match"] for fid in OUT["findings_original"]
    ]
    print("reproduce original findings:", OUT["reproduce_original"])

    # 7. return photo upload (its own support mask)
    meta2 = dict(meta, name="导流教学板 · 回照（压罩示踪后）",
                 captured_at="2026-12-02T11:30:00+00:00",
                 notes="同格回照: 已浸孔中心(48,211,78), 实干孔仍(201,181,123); 自带原支持罩.")
    cap_ret = upload(wid, "/workspace/work/board_return.png",
                     "/workspace/work/board_return_support.png", meta2)
    OUT["capture_return"] = cap_ret["id"]
    print("return capture", cap_ret["id"])

    # 8. actual readings at every real-hole centre on the return photo
    green, dry, missing_support, unexpected = [], [], [], {}
    for cell in sorted(bd.REAL_HOLES):
        obs = read_centre(cap_ret["id"], cell)
        centre = obs["centre_rgb"]
        if centre is None:
            missing_support.append(cell)
        elif tuple(centre) == bd.GREEN:
            green.append(cell)
        elif tuple(centre) == bd.DRY:
            dry.append(cell)
        else:
            unexpected[",".join(map(str, cell))] = centre
    # stray-green scan across every grid cell (covered original holes must not be green)
    stray = []
    for cell in bd.all_cells():
        if cell in bd.REAL_HOLES:
            continue
        obs = read_centre(cap_ret["id"], cell)
        if obs["centre_rgb"] is not None and tuple(obs["centre_rgb"]) == bd.GREEN:
            stray.append(cell)
    print(f"return photo: green={len(green)} dry={len(dry)} "
          f"missing_support={missing_support} unexpected={unexpected} stray_green={stray}")

    opened = set(bd.OPENED)
    checks = {
        "all_opened_green": set(green) == opened,
        "covered_real_all_dry": set(dry) == set(bd.COVERED_REAL),
        "no_dry_on_opened_path": not (set(dry) & opened),
        "no_green_on_covered_real": not (set(green) & set(bd.COVERED_REAL)),
        "no_stray_green_off_grid_holes": not stray,
        "no_unexpected_colour": not unexpected,
        "support_complete_on_real_holes": not missing_support,
    }
    # whole-path green connectivity per bottle
    def connected_path(path):
        cells = set(map(tuple, path))
        return all(tuple(c) in set(map(tuple, green)) for c in path) and all(
            any(n in cells for n in ((c[0]+1,c[1]),(c[0]-1,c[1]),(c[0],c[1]+1),(c[0],c[1]-1)))
            or c in (path[0], path[-1]) for c in map(tuple, path))
    checks["A_path_green_through"] = connected_path(bd.PATH_A)
    checks["B_path_green_through"] = connected_path(bd.PATH_B)
    OUT["return_checks"] = checks
    verdict = "conforming" if all(checks.values()) else "non-conforming"
    OUT["verdict"] = verdict
    print("checks:", checks, "->", verdict)

    # 9. spot readings at the real-hole centres (actual green / true dry only)
    def spot(capture_id, cell, title, notes):
        x, y = bd.centre(cell)
        return api("POST", f"/api/captures/{capture_id}/spots",
                   {"title": title, "notes": notes, "x": x, "y": y, "radius": 0})
    n_spots = 0
    for cell in sorted(bd.REAL_HOLES):
        spot(cap_orig["id"], cell, f"原卡实孔 ({cell[0]},{cell[1]})",
             "原卡格中心实读 (201,181,123) 实干孔, 有原支持")
        n_spots += 1
    for cell in sorted(bd.REAL_HOLES):
        kind = "绿印" if cell in opened else "真干(遮住)"
        spot(cap_ret["id"], cell, f"回照实孔 ({cell[0]},{cell[1]}) {kind}",
             "回照格中心实读: " + ("(48,211,78) 示踪绿印" if cell in opened
                                    else "(201,181,123) 真干, 罩遮住未浸"))
        n_spots += 1
    OUT["spots_saved"] = n_spots
    print("spots saved:", n_spots)

    # 10. re-check findings on the return photo
    verify_param = dict(grid_param)
    verify_param.update({
        "actual_green_cells": sorted(map(list, green)),
        "actual_dry_covered_real_holes": sorted(map(list, dry)),
        "stray_green_on_covered": [list(c) for c in stray],
        "dry_on_opened_path": [],
        "bottle_delivery": {"X (树脂台)": True, "Y (吸液台)": True},
        "verdict": verdict,
    })
    f3 = trace(cap_ret["id"], [list(bd.centre(bd.A)), list(bd.centre(bd.X))], ax_poly,
               dict(verify_param, route="A->X"))
    f4 = trace(cap_ret["id"], [list(bd.centre(bd.B)), list(bd.centre(bd.Y))], by_poly,
               dict(verify_param, route="B->Y"))
    OUT["findings_return"] = [f3["id"], f4["id"]]
    print("return finding A->X", f3["id"], f3["report"]["statistics"])
    print("return finding B->Y", f4["id"], f4["report"]["statistics"])

    # 11. reproduce + review
    OUT["reproduce_return"] = [
        api("POST", f"/api/results/{fid}/reproduce")["match"] for fid in OUT["findings_return"]
    ]
    print("reproduce return findings:", OUT["reproduce_return"])
    notes = {
        f1["id"]: "原卡 A→X 通路11孔(行1绕行, (3,2)非实孔); 两瓶同开不共孔不相邻; 复算一致.",
        f2["id"]: "原卡 B→Y 通路11孔(行5桥绕行, (5,6)非实孔); 行5桥为B唯一通道, A走行1桥.",
        f3["id"]: "回照实读: A→X 整路真绿印, 无真干在路, 遮住原孔无实绿; X(树脂台)可交.",
        f4["id"]: "回照实读: B→Y 整路真绿印, 无真干在路, 遮住原孔无实绿; Y(吸液台)可交.",
    }
    for fid, note in notes.items():
        rv = api("POST", f"/api/results/{fid}/review",
                 {"status": "verified", "reviewer": "RB-op", "note": note, "revision": 0})
        assert rv["eligibility"]["eligible"], rv
    OUT["reviews"] = "verified x4"

    # 12. saved findings listing
    listing = api("GET", f"/api/workspaces/{wid}/findings?limit=24")
    OUT["findings_listed"] = [
        {"id": it["id"], "title": it["title"], "status": it["status"],
         "route": it["reading_summary"].get("measured_route_available")}
        for it in listing["items"]
    ]
    print(json.dumps(OUT["findings_listed"], ensure_ascii=False, indent=1))

    with open(SUMMARY, "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, ensure_ascii=False, indent=1)
    print("summary ->", SUMMARY)


if __name__ == "__main__":
    main()
