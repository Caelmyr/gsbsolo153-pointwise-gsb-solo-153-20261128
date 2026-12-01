"""Conditioning mounting-slip planning and same-ruler affine back-check.

The bench keeps its original ruler directions fixed while the wood specimen is
rotated inside the circular mount.  The two wood axes (radial and tangential)
turn with the specimen.  A bench ruler at bench angle ``phi`` therefore keeps a
unit length after conditioning of::

    L(phi, theta) = sqrt((k_r cos(phi - theta))**2 + (k_t sin(phi - theta))**2)

where ``theta`` is the mounting angle of the radial axis from the bench
horizontal positive vector and ``k_r`` / ``k_t`` are the measured radial and
tangential calibrated length retention factors.

The back-check fits one plane affine transform (uniform scale plus shear, no
per-edge rescaling) from four numbered same-ruler origin pairs read on the
pre-conditioning and post-conditioning photographs.
"""

from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin, sqrt

import numpy as np

from .values import InputError, integer, rounded, value_range


HALF_TURN = 180.0
# Planner scan step in degrees over the half-turn of equivalent orientations.
PLAN_STEP = 0.01


def _retention_rate(radial_factor, tangential_factor, mounting_angle, ruler_angle):
    """Predicted post-conditioning length retention for one bench ruler."""
    delta = radians(ruler_angle - mounting_angle)
    radial = radial_factor * cos(delta)
    tangential = tangential_factor * sin(delta)
    return sqrt(radial * radial + tangential * tangential)


def _normalise_half_turn(angle):
    return float(angle) % HALF_TURN


def _retention_inputs(payload):
    data = payload if isinstance(payload, dict) else {}
    radial_factor = value_range(data.get("radial_retention", 0.98), "Radial length retention", 0.5, 1.0)
    tangential_factor = value_range(
        data.get("tangential_retention", 0.90), "Tangential length retention", 0.5, 1.0
    )
    minimum = value_range(data.get("minimum_retention", 0.945), "Minimum ruler length retention", 0.5, 1.0)
    if tangential_factor > radial_factor:
        raise InputError("The radial retention factor must be no smaller than the tangential factor.")
    return radial_factor, tangential_factor, minimum


def _ruler_specs(payload):
    """Parse the ruler list, tolerating the teaching-board shorthand."""
    raw = payload.get("rulers")
    if raw is None:
        raw = [
            {"label": "horizontal bench ruler", "angle": 0.0, "station": "bench", "role": "horizontal"},
            {"label": "side-photo locating ruler", "angle": 60.0, "station": "side-photo", "role": "oblique"},
            {"label": "projection alignment ruler", "angle": 120.0, "station": "projection", "role": "oblique"},
        ]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 8:
        raise InputError("List one to eight bench rulers.")
    rulers = []
    seen_angles = set()
    has_horizontal = False
    for item in raw:
        if not isinstance(item, dict):
            raise InputError("Each ruler needs a label, a bench angle and a station.")
        label = str(item.get("label", "")).strip() or "Bench ruler"
        angle = _normalise_half_turn(value_range(item.get("angle", 0.0), "Ruler bench angle", 0.0, 360.0))
        station = str(item.get("station", "")).strip() or "bench"
        role = str(item.get("role", "")).strip() or ("horizontal" if abs(angle) < 1e-9 else "oblique")
        if role not in {"horizontal", "oblique"}:
            raise InputError("Ruler role must be horizontal or oblique.")
        rounded_angle = round(angle, 6)
        if rounded_angle in seen_angles:
            raise InputError("Two rulers cannot share the same bench angle.")
        seen_angles.add(rounded_angle)
        if role == "horizontal":
            if has_horizontal:
                raise InputError("Only one horizontal bench ruler can be protected.")
            if abs(angle) > 1e-9:
                raise InputError("The horizontal ruler must sit on the bench 0 degree direction.")
            has_horizontal = True
        rulers.append({"label": label[:80], "angle": rounded_angle, "station": station[:60], "role": role})
    if not has_horizontal:
        raise InputError("The horizontal bench ruler at 0 degrees must be included and protected.")
    return rulers


def _feasible_intervals(grid, masks):
    """Connected half-turn intervals where every mask is satisfied."""
    feasible = np.logical_and.reduce(masks)
    indices = np.flatnonzero(feasible)
    if indices.size == 0:
        return []
    intervals = []
    start = int(indices[0])
    previous = int(indices[0])
    for index in indices[1:]:
        index = int(index)
        if index != previous + 1:
            intervals.append((grid[start], grid[previous]))
            start = index
        previous = index
    intervals.append((grid[start], grid[previous]))
    # Merge the wrap-around interval across the equivalent 0/180 degree ends.
    if len(intervals) > 1 and intervals[0][0] == 0.0 and abs(intervals[-1][1] - HALF_TURN) < 1e-9:
        head = intervals.pop(0)
        tail = intervals.pop()
        intervals.insert(0, (tail[0], head[1] + HALF_TURN))
    return [(float(low), float(high)) for low, high in intervals]


def _fold_intervals(intervals):
    """Fold wrap-around half-turn intervals back into 0-180 degree display ranges."""
    folded = []
    for low, high in intervals:
        start = _normalise_half_turn(low)
        width = high - low
        if start + width <= HALF_TURN + 1e-9:
            folded.append((start, _normalise_half_turn(start + width)))
        else:
            folded.append((start, HALF_TURN))
            folded.append((0.0, (start + width) % HALF_TURN))
    return [(rounded(low, 3), rounded(high, 3)) for low, high in folded]


def _interval_midpoint(intervals):
    low, high = max(intervals, key=lambda pair: pair[1] - pair[0])
    middle = (low + high) / 2.0
    return _normalise_half_turn(middle), low, high


def plan_mounting_slip(payload):
    """Choose a practical mounting angle and record which stations can be served."""
    radial_factor, tangential_factor, minimum = _retention_inputs(payload)
    rulers = _ruler_specs(payload)
    grid = np.arange(0.0, HALF_TURN + PLAN_STEP / 2.0, PLAN_STEP)
    grid[-1] = HALF_TURN
    ruler_masks = []
    ruler_intervals = []
    for ruler in rulers:
        rates = np.array([
            _retention_rate(radial_factor, tangential_factor, theta, ruler["angle"]) for theta in grid
        ])
        mask = rates >= minimum
        ruler_masks.append(mask)
        ruler_intervals.append(_feasible_intervals(grid, [mask]))
    full_intervals = _feasible_intervals(grid, ruler_masks)
    oblique = [ruler for ruler in rulers if ruler["role"] == "oblique"]
    horizontal = next(ruler for ruler in rulers if ruler["role"] == "horizontal")

    if full_intervals:
        chosen, low, high = _interval_midpoint(full_intervals)
        decision = "all-stations"
        delivered = {ruler["label"] for ruler in rulers}
        summary = "A single mounting angle keeps the horizontal ruler and every oblique ruler above the minimum retention."
    else:
        # Keep the horizontal ruler protected and serve as many oblique stations as possible.
        horizontal_mask = ruler_masks[next(i for i, ruler in enumerate(rulers) if ruler["role"] == "horizontal")]
        candidates = []
        for ruler in oblique:
            index = next(i for i, item in enumerate(rulers) if item is ruler)
            intervals = _feasible_intervals(grid, [horizontal_mask, ruler_masks[index]])
            if intervals:
                candidates.append((ruler, intervals))
        if not candidates:
            raise InputError(
                "No mounting angle protects even the horizontal ruler with one oblique station at the entered retention."
            )
        # Prefer the station whose feasible window is widest.
        winner, intervals = max(candidates, key=lambda entry: max(high - low for low, high in entry[1]))
        chosen, low, high = _interval_midpoint(intervals)
        decision = "single-station"
        delivered = {horizontal["label"], winner["label"]}
        blocked = [ruler["label"] for ruler in oblique if ruler["label"] != winner["label"]]
        summary = (
            f"The two oblique stations cannot be served together. Mount for the {winner['station']} station; "
            f"{' and '.join(blocked)} cannot reach the minimum retention at any shared angle."
        )

    ruler_rows = []
    for ruler, intervals in zip(rulers, ruler_intervals, strict=True):
        predicted = _retention_rate(radial_factor, tangential_factor, chosen, ruler["angle"])
        ruler_rows.append({
            "label": ruler["label"],
            "station": ruler["station"],
            "role": ruler["role"],
            "bench_angle": rounded(ruler["angle"], 3),
            "predicted_retention": rounded(predicted, 5),
            "margin": rounded(predicted - minimum, 5),
            "meets_minimum": bool(predicted + 1e-12 >= minimum),
            "signed_for_delivery": bool(ruler["label"] in delivered),
            "feasible_mounting_intervals": _fold_intervals(intervals),
        })

    blocked_rows = [row for row in ruler_rows if not row["signed_for_delivery"]]
    return {
        "title": "Conditioning mounting slip",
        "radial_retention": rounded(radial_factor, 5),
        "tangential_retention": rounded(tangential_factor, 5),
        "minimum_retention": rounded(minimum, 5),
        "original_grain_axis": {
            "reference": "original grain page radial axis",
            "radial_marked_on_end_grain": True,
            "tangential_perpendicular": True,
        },
        "bench_frame": {
            "ruler_directions_fixed": True,
            "wood_axes_rotate_with_specimen": True,
            "horizontal_ruler_angle": 0.0,
        },
        "mounting_angle": rounded(chosen, 3),
        "feasible_window": [rounded(low, 3), rounded(high, 3)],
        "decision": decision,
        "served_stations": sorted({row["station"] for row in ruler_rows if row["signed_for_delivery"]}),
        "blocked_stations": sorted({row["station"] for row in blocked_rows}),
        "rulers": ruler_rows,
        "summary": summary,
        "legend": (
            "Mounting angle is the radial wood axis measured counter-clockwise from the bench horizontal "
            "positive vector. Orientations are equivalent modulo 180 degrees."
        ),
    }


# ---------------------------------------------------------------------------
# Same-ruler four-origin affine back-check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AffineFit:
    linear: np.ndarray
    translation: np.ndarray
    residuals: np.ndarray
    check_residual: float
    design_condition: float


def _point_pairs(payload, key):
    raw = payload.get(key)
    if not isinstance(raw, list) or len(raw) != 4:
        raise InputError("Provide exactly four numbered same-ruler origins for each photograph.")
    points = []
    for index, item in enumerate(raw, start=1):
        if not isinstance(item, list) or len(item) != 2:
            raise InputError(f"Origin {index} must be an [x, y] coordinate pair.")
        try:
            x, y = float(item[0]), float(item[1])
        except (TypeError, ValueError) as exc:
            raise InputError(f"Origin {index} coordinates must be numeric.") from exc
        if not (np.isfinite(x) and np.isfinite(y)):
            raise InputError(f"Origin {index} coordinates must be finite.")
        points.append((x, y))
    return np.asarray(points, dtype=np.float64)


def _axis_vector(payload, key):
    raw = payload.get(key)
    if not isinstance(raw, list) or len(raw) != 2 or not all(isinstance(pair, list) and len(pair) == 2 for pair in raw):
        raise InputError(f"{key} needs two points marking the radial grain axis.")
    try:
        start = np.asarray(raw[0], dtype=np.float64)
        finish = np.asarray(raw[1], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{key} points must be numeric.") from exc
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(finish)):
        raise InputError(f"{key} points must be finite.")
    if np.linalg.norm(finish - start) < 1e-6:
        raise InputError(f"{key} needs two distinct points to define the grain axis.")
    return finish - start


def bench_angle(vector):
    """Counter-clockwise angle in degrees from horizontal +x, folded to 0-180."""
    angle = degrees(atan2(float(vector[1]), float(vector[0]))) % HALF_TURN
    return angle


def _angle_difference(actual, expected):
    diff = abs((actual - expected + HALF_TURN / 2.0) % HALF_TURN - HALF_TURN / 2.0)
    return diff


def fit_affine_origins(before, after, check_index):
    """Fit one plane affine transform and predict the held-out fourth origin."""
    if before.shape != (4, 2) or after.shape != (4, 2):
        raise InputError("Four origin pairs are required for the affine back-check.")
    check_index = int(check_index)
    if not 0 <= check_index <= 3:
        raise InputError("The held-out fourth origin must be one of the four numbered origins.")
    training = [index for index in range(4) if index != check_index]
    source = after[training]
    target = before[training]
    design = np.column_stack([source, np.ones(3)])
    if np.linalg.matrix_rank(design, tol=1e-8) < 3:
        raise InputError("The three fitting origins are collinear; spread the numbered origins over the wood face.")
    coeff, _, _, singular = np.linalg.lstsq(design, target, rcond=None)
    condition = float(singular[0] / max(singular[-1], 1e-15)) if singular.size == 3 else float("inf")
    linear = coeff[:2, :].T
    translation = coeff[2, :]

    def mapped(points):
        return points @ linear.T + translation

    predicted = mapped(after)
    residuals = np.linalg.norm(predicted - before, axis=1)
    held_out = float(residuals[check_index])

    # Reject reflected or physically implausible deformations before trusting it.
    determinant = float(np.linalg.det(linear))
    singular_values = np.linalg.svd(linear, compute_uv=False)
    if determinant <= 0:
        raise InputError("The fitted affine transform reflects the specimen; re-read the numbered origins.")
    if float(singular_values.min()) < 0.5 or float(singular_values.max()) > 1.2:
        raise InputError("The fitted affine stretch is outside a plausible conditioning deformation.")
    return AffineFit(linear, translation, residuals, held_out, condition)


def ruler_retention(linear, ruler_angle):
    """Length retention of a unit bench-direction vector under the affine map."""
    direction = np.array([cos(radians(ruler_angle)), sin(radians(ruler_angle))])
    return float(np.linalg.norm(linear @ direction))


def _shear_angle(linear):
    """Small-angle shear in degrees derived from the column dot product."""
    columns = [linear[:, 0], linear[:, 1]]
    cosine = float(np.dot(*columns) / (np.linalg.norm(columns[0]) * np.linalg.norm(columns[1])))
    cosine = min(1.0, max(-1.0, cosine))
    return degrees(abs(np.arccos(cosine)) - np.pi / 2.0)


def back_check(slip, payload):
    """Verify mounting orientation and measure each signed ruler's real retention."""
    before = _point_pairs(payload, "before_origins")
    after = _point_pairs(payload, "after_origins")
    point_tolerance = value_range(
        payload.get("point_tolerance_mm", 0.1), "Fourth-origin displacement tolerance (mm)", 0.001, 5.0
    )
    orientation_tolerance = value_range(
        payload.get("orientation_tolerance_deg", 1.0), "Mounting orientation tolerance (degrees)", 0.05, 15.0
    )
    scale_before = value_range(payload.get("mm_per_pixel_before"), "Pre-conditioning scale", 0.0001, 10.0)
    scale_after = value_range(payload.get("mm_per_pixel_after"), "Post-conditioning scale", 0.0001, 10.0)
    if abs(scale_before - scale_after) / max(scale_before, scale_after) > 0.02:
        raise InputError("Compare the two photographs on the same mount ruler scale before running the check.")
    check_index = integer(payload.get("check_origin", 4), "Held-out origin number", 1, 4) - 1

    fit = fit_affine_origins(before, after, check_index)
    scale = (scale_before + scale_after) / 2.0
    residuals_mm = fit.residuals * scale
    held_out_mm = fit.check_residual * scale
    fourth_within = bool(held_out_mm <= point_tolerance + 1e-12)

    before_axis = _axis_vector(payload, "before_radial_axis")
    after_axis = _axis_vector(payload, "after_radial_axis")
    actual_before = bench_angle(before_axis)
    actual_after = bench_angle(after_axis)
    planned = float(slip["mounting_angle"])
    orientation_gap = _angle_difference(actual_before, planned)
    repeat_gap = _angle_difference(actual_before, actual_after)
    orientation_ok = bool(
        orientation_gap <= orientation_tolerance + 1e-12 and repeat_gap <= orientation_tolerance + 1e-12
    )

    linear = fit.linear
    principal = np.linalg.svd(linear, compute_uv=False)
    ruler_rows = []
    minimum = float(slip["minimum_retention"])
    for ruler in slip["rulers"]:
        measured = ruler_retention(linear, float(ruler["bench_angle"]))
        ruler_rows.append({
            "label": ruler["label"],
            "station": ruler["station"],
            "role": ruler["role"],
            "bench_angle": ruler["bench_angle"],
            "signed_for_delivery": bool(ruler["signed_for_delivery"]),
            "measured_retention": rounded(measured, 5),
            "minimum_retention": rounded(minimum, 5),
            "meets_minimum": bool(measured + 1e-12 >= minimum),
        })
    signed_failures = [row["label"] for row in ruler_rows if row["signed_for_delivery"] and not row["meets_minimum"]]
    geometry_ok = bool(fourth_within)
    conforms = bool(geometry_ok and orientation_ok and not signed_failures)

    reasons = []
    if not geometry_ok:
        reasons.append("The held-out fourth origin moves beyond the entered affine tolerance.")
    if not orientation_ok:
        reasons.append("The mounting orientation signature does not match the slip within the angular tolerance.")
    if signed_failures:
        reasons.append("Signed ruler(s) measured below the minimum retention: " + ", ".join(signed_failures) + ".")
    if not reasons:
        reasons.append("All signed rulers, orientation and affine residuals are within their entered limits.")

    return {
        "title": "Mounting slip back-check",
        "status": "verified" if conforms else "nonconform",
        "affine": {
            "linear": [[rounded(value, 6) for value in row] for row in linear.tolist()],
            "translation_mm": [rounded(value * scale, 5) for value in fit.translation.tolist()],
            "determinant": rounded(float(np.linalg.det(linear)), 6),
            "principal_stretches": [rounded(float(value), 5) for value in principal.tolist()],
            "shear_angle_deg": rounded(_shear_angle(linear), 4),
            "design_condition": rounded(fit.design_condition, 3),
        },
        "origin_residuals_mm": [rounded(float(value), 5) for value in residuals_mm.tolist()],
        "held_out_origin": check_index + 1,
        "held_out_residual_mm": rounded(held_out_mm, 5),
        "point_tolerance_mm": rounded(point_tolerance, 4),
        "fourth_origin_within_tolerance": fourth_within,
        "orientation": {
            "planned_mounting_angle": rounded(planned, 3),
            "measured_before_angle": rounded(actual_before, 3),
            "measured_after_angle": rounded(actual_after, 3),
            "slip_gap_deg": rounded(orientation_gap, 4),
            "repeat_gap_deg": rounded(repeat_gap, 4),
            "tolerance_deg": rounded(orientation_tolerance, 3),
            "within_tolerance": orientation_ok,
        },
        "rulers": ruler_rows,
        "conforms": conforms,
        "reason": " ".join(reasons),
        "legend": (
            "One plane affine transform (uniform scale and shear) is fitted to three origins; the fourth is "
            "held out. Ruler retention is measured from the affine-transformed bench direction, not from "
            "separate horizontal and vertical edge lengths."
        ),
    }
