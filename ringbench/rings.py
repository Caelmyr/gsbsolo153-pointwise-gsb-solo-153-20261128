"""Read latewood candidates and original spacing from a prepared wood end grain."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import along_line, image_points, sample
from .values import InputError, integer, member, rounded, value_range


@dataclass(frozen=True)
class RadialRead:
    marks: np.ndarray
    path: object
    luminance: np.ndarray
    original: np.ndarray
    measured_plane: np.ndarray


def endgrain(frame):
    if frame.metadata.grain_face not in ("endgrain", "increment-core"):
        raise InputError("Choose a prepared wood end-grain or radial core photograph.")
    return luminance_from_frame(frame)


def radial_read(frame, params):
    light, original = endgrain(frame)
    marks = image_points(params.get("points"), frame.shape, "Radial transect", 2, 20)
    scale = frame.metadata.mm_per_pixel
    interval = value_range(params.get("spacing_mm", scale), "Radial station spacing (mm)", .003, 45)
    path = along_line(marks, interval/scale, scale)
    measured, _ = sample(light, original, path.pixels, .98)
    return RadialRead(marks, path, light, original, measured)


def measured_bands(trace, cutoff, minimum):
    light = trace.measured_plane
    visible = np.isfinite(light)
    lower = visible & (light <= cutoff)
    edges = np.flatnonzero(np.diff(np.r_[False, lower, False]))
    rows = []
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop-start < minimum or start == 0 or stop == len(light) or not (visible[start-1] and visible[stop]):
            continue
        mid = (int(start)+int(stop)-1)//2
        station = trace.path.pixels[mid]
        extent = trace.path.distances[stop]-trace.path.distances[start]
        middle = float(np.median(light[start:stop]))
        contrast = min(float(light[start-1]), float(light[stop]))-middle
        rows.append({
            "start_station": int(start), "first_station_after": int(stop),
            "original_position": [int(v) for v in np.rint(station)],
            "from": [rounded(v, 4) for v in trace.path.pixels[start]],
            "to": [rounded(v, 4) for v in trace.path.pixels[stop]],
            "dark_width_mm": rounded(extent, 5),
            "central_luminance": rounded(middle, 6),
            "local_contrast": rounded(contrast, 6),
        })
    return rows


def display_trace(frame, trace, rows):
    original = np.zeros(frame.shape, dtype=bool)
    candidate = np.zeros_like(original)
    known = np.isfinite(trace.measured_plane)
    x, y = np.rint(trace.path.pixels[known]).astype(int).T
    original[y,x] = True
    for row in rows:
        x, y = np.rint(trace.path.pixels[row["start_station"]:row["first_station_after"]]).astype(int).T
        candidate[y,x] = True
    return {"main": np.where(original, trace.luminance, np.nan), "support": original,
            "path": original, "latewood": candidate}


def latewood_candidates(frame, params):
    trace = radial_read(frame, params)
    cutoff = value_range(params.get("maximum_band_luminance", .25), "Maximum latewood-band luminance", .008, .85)
    minimum = integer(params.get("minimum_band_stations", 2), "Minimum band station count", 1, 60)
    rows = measured_bands(trace, cutoff, minimum)
    opening = max(rows, key=lambda row: row["local_contrast"], default=None)
    guidance = None
    if opening:
        guidance = {"position": opening["original_position"], "after_column": int(round(opening["to"][0])),
                    "width_mm": opening["dark_width_mm"], "grid": list(frame.shape)}
    return {
        "title": "Latewood band candidates", "annotation": trace.marks.tolist(),
        "statistics": {"original_stations": int(np.isfinite(trace.measured_plane).sum()), "bracketed_bands": len(rows),
                       "strongest_band_contrast": opening["local_contrast"] if opening else None},
        "bands": rows, "guidance": guidance,
        "legend": "A band has native lighter stations immediately on both ends of the marked radial profile.",
    }, display_trace(frame, trace, rows)


def ring_cadence(frame, params):
    trace = radial_read(frame, params)
    cutoff = value_range(params.get("maximum_band_luminance", .25), "Maximum latewood-band luminance", .008, .85)
    minimum = integer(params.get("minimum_band_stations", 2), "Minimum band station count", 1, 60)
    rows = measured_bands(trace, cutoff, minimum)
    widths = []
    supported = np.isfinite(trace.measured_plane)
    for a, b in zip(rows[:-1], rows[1:], strict=True):
        start = a["start_station"]
        finish = b["start_station"]
        complete = bool(supported[start:finish+1].all())
        length = trace.path.distances[finish]-trace.path.distances[start]
        fraction = float(supported[start:finish+1].mean())
        widths.append({"first_boundary": a["original_position"], "second_boundary": b["original_position"],
                       "measured_spacing_mm": rounded(length, 5), "coverage": rounded(fraction, 5),
                       "complete_interval": complete})
    actual = [row["measured_spacing_mm"] for row in widths if row["complete_interval"]]
    return {
        "title": "Ring width ledger", "annotation": trace.marks.tolist(),
        "statistics": {"candidate_intervals": len(widths), "fully_read_intervals": len(actual),
                       "median_interval_mm": rounded(np.median(actual), 5) if actual else None},
        "widths": widths, "legend": "Spacing between visible band candidates with separate original coverage.",
    }, display_trace(frame, trace, rows)


def boundary_check(frame, params):
    light, original = endgrain(frame)
    h, w = frame.shape
    x = integer(params.get("x", w//2), "Band column", 0, w-1)
    y = integer(params.get("y", h//2), "Band row", 0, h-1)
    after_column = integer(params.get("after_column", min(w-1, x+1)), "First column after the band", 0, w-1)
    reach = integer(params.get("following_width_px", 5), "Following observation window (px)", 2, 28)
    dark_limit = value_range(params.get("maximum_band_luminance", .25), "Maximum observed band luminance", .008, .85)
    light_limit = value_range(params.get("minimum_earlywood_luminance", .46), "Minimum surrounding earlywood light", .015, .98)
    follow = np.arange(after_column, min(after_column+reach, w))
    coverage = original[y,follow]
    region = np.zeros(frame.shape, dtype=bool)
    region[y,follow] = coverage
    region[y,x] = original[y,x]
    valid_values = light[y,follow[coverage]]
    mean = float(np.median(valid_values)) if len(valid_values) else None
    central = float(light[y,x]) if original[y,x] else None
    usable = bool(central is not None and central <= dark_limit and mean is not None and mean >= light_limit)
    return {
        "title": "Ring boundary check", "annotation": [[x,y]],
        "statistics": {"original_following_pixels": int(coverage.sum()), "required_window_pixels": reach,
                       "band_centre_luminance": rounded(central, 6), "following_median_luminance": rounded(mean, 6),
                       "bright_following_pixels": int(np.count_nonzero(valid_values>=light_limit))},
        "decision": {"usable": usable, "reason": "The centre and following window show an optical band contrast." if usable
                     else "The centre or following window lacks the expected optical contrast."},
        "legend": "Reports the original dark centre and the following measured earlywood-window median.",
    }, {"main": np.where(region, light, np.nan), "support": region, "selection": region}

