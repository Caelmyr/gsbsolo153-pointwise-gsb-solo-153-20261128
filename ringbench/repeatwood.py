"""Original bark edges, hand-marked growth arcs and aligned repeat surface reads."""

import numpy as np
from scipy.ndimage import label

from .colour import local_average, luminance_from_frame
from .cover import share, summaries
from .rings import radial_read
from .spatial import read_polygon
from .values import InputError, integer, member, rounded, value_range


def bark_margin(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    cutoff = value_range(params.get("minimum_wood_luminance", .19), "Minimum visible wood tone", .01, .85)
    minimum = integer(params.get("minimum_inward_pixels", 4), "Minimum material pixels inward of the edge", 2, 25)
    qualified = np.zeros(frame.shape, dtype=bool)
    scanned = native & region
    rows = []
    for y in np.where(region.any(axis=1))[0]:
        columns = np.flatnonzero(scanned[y] & (light[y] >= cutoff))
        if not len(columns):
            continue
        end = int(columns[-1])
        start = end-minimum+1
        if start<0 or end+1>=frame.shape[1] or not scanned[y,start:end+2].all():
            continue
        if (light[y,start:end+1] < cutoff).any() or light[y,end+1] >= cutoff:
            continue
        qualified[y,end] = True
        rows.append({"original_row": int(y), "outer_wood_column": end, "next_original_luminance": rounded(light[y,end+1], 6)})
    return {
        "title": "Measured bark margin", "annotation": outline.tolist(),
        "statistics": {"requested_rows": int(region.any(axis=1).sum()), "qualified_edges": len(rows),
                       "median_margin_column": rounded(np.median([row["outer_wood_column"] for row in rows]), 4) if rows else None},
        "edges": rows, "legend": "Marks the last contiguous bright wood pixel with original darker evidence just outside.",
    }, {"main": np.where(scanned, light, np.nan), "support": scanned, "edge": qualified, "uncertain": region&~native}


def marked_radius(frame, params):
    trace = radial_read(frame, params)
    x0 = value_range(params.get("pith_x", 0), "Pith reference column", -5000, 5000)
    y0 = value_range(params.get("pith_y", frame.shape[0]/2), "Pith reference row", -5000, 5000)
    known = np.isfinite(trace.measured_plane)
    r = np.hypot(trace.path.pixels[:,0]-x0, trace.path.pixels[:,1]-y0)*frame.metadata.mm_per_pixel
    use = np.nonzero(known)[0]
    points = np.rint(trace.path.pixels[known]).astype(int)
    mask = np.zeros(frame.shape, dtype=bool)
    radius = np.full(frame.shape, np.nan)
    mask[points[:,1],points[:,0]] = True
    radius[points[:,1],points[:,0]] = r[known]
    positions = [
        {"station": int(i), "radius_mm": rounded(r[i], 5), "distance_mm": rounded(trace.path.distances[i], 5)}
        for i in use
    ]
    return {
        "title": "Growth-arc radius check", "annotation": trace.marks.tolist(),
        "statistics": {"observed_stations": int(known.sum()), "unmeasured_stations": int((~known).sum()),
                       "median_radius_mm": rounded(np.median(r[known]), 5) if use.size else None,
                       "radius_spread_mm": rounded(np.ptp(r[known]), 5) if use.size else None},
        "radii": positions, "legend": "Measures the radial spread of a traced arc around the supplied pith reference.",
    }, {"main":radius, "support":mask, "path":mask}


def sanding_repeat(first, second, params):
    if first.shape != second.shape or abs(first.metadata.mm_per_pixel/second.metadata.mm_per_pixel-1)>.005:
        raise InputError("Choose repeated views on the same original wood grid and scale.")
    outline, region = read_polygon(params.get("points"), first.shape)
    a, a_mask = luminance_from_frame(first)
    b, b_mask = luminance_from_frame(second)
    radius = value_range(params.get("neighborhood_px", 4), "Local brightness neighbourhood (px)", 1, 30)
    departure = value_range(params.get("minimum_contrast_change", .12), "Minimum local contrast change", .005, .8)
    softer_cap = value_range(params.get("maximum_softer_share", .35), "Maximum weaker-change share per candidate box", 0, 1)
    preference = member(params.get("candidate_preference", "fewer_soft"), ("clearer", "fewer_soft"), "Candidate preference")
    ma, seen_a = local_average(a,a_mask,radius,.87)
    mb, seen_b = local_average(b,b_mask,radius,.87)
    common = region & a_mask & b_mask & seen_a & seen_b
    delta = np.abs(b-mb)-np.abs(a-ma)
    stronger = common & (delta>=departure)
    softer = common & (delta<=-departure)
    reached = stronger | softer
    groups, count = label(reached)
    rows = summaries(groups, delta, first.metadata.mm_per_pixel, 3, 70)
    candidates = []
    for row in rows:
        x0, y0, x1, y1 = row["bounds"]
        window = slice(y0, y1 + 1), slice(x0, x1 + 1)
        clear = int(stronger[window].sum())
        weak = int(softer[window].sum())
        changed_here = clear + weak
        softer_share = share(weak, changed_here)
        eligible = bool(changed_here > 0 and softer_share is not None and softer_share <= softer_cap)
        candidates.append(row | {
            "stronger_px": clear, "softer_px": weak,
            "softer_share": softer_share, "eligible": eligible,
        })
    qualified = [item for item in candidates if item["eligible"]]
    ordered = sorted(qualified, key=lambda item: (
        (-item["stronger_px"], item["softer_share"], -item["samples"], item["patch"])
        if preference == "clearer"
        else (item["softer_share"], -item["stronger_px"], -item["samples"], item["patch"])
    ))
    requested = params.get("selected_patch")
    chosen = None
    if requested is not None:
        wanted = integer(requested, "Selected candidate patch", 1, 10**9)
        chosen = next((item for item in candidates if item["patch"] == wanted), None)
        if chosen is None:
            raise InputError("The selected candidate patch is not among the reported change regions.")
        if not chosen["eligible"]:
            raise InputError("The selected candidate exceeds the allowed weaker-change share; choose a qualified candidate.")
    elif ordered:
        chosen = ordered[0]
    patch_mask = np.zeros(first.shape, dtype=bool)
    choice = None
    if chosen is not None:
        x0, y0, x1, y1 = chosen["bounds"]
        patch_mask[y0:y1 + 1, x0:x1 + 1] = True
        choice = {
            "patch": chosen["patch"], "bounds": chosen["bounds"],
            "softer_share": chosen["softer_share"],
            "stronger_px": chosen["stronger_px"], "softer_px": chosen["softer_px"],
            "preference": preference, "maximum_softer_share": rounded(softer_cap, 5),
            "grid": [first.shape[0], first.shape[1]],
        }
    return {
        "title": "Sanding repeat detail", "annotation": outline.tolist(),
        "statistics": {"paired_original_px": int(common.sum()), "stronger_px": int(stronger.sum()),
                       "softer_px": int(softer.sum()), "changed_fraction": share(reached.sum(),common.sum()),
                       "changed_regions": int(count), "qualified_candidates": len(qualified)},
        "changes": candidates, "candidate_order": [item["patch"] for item in ordered],
        "candidate_choice": choice,
        "legend": "Compares absolute original local contrast around each measured position after removing broad lighting. "
                  "A candidate qualifies only when its box keeps the weaker-change share at or under the chosen limit.",
    }, {"main": np.where(common, delta, np.nan), "support": common, "selection": reached,
        "uncertain": region&~common, "patch": patch_mask}
