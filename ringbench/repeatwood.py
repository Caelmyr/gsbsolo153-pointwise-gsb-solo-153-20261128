"""Original bark edges, hand-marked growth arcs and aligned repeat surface reads."""

import numpy as np
from scipy.ndimage import label

from .colour import local_average, luminance_from_frame
from .cover import share, summaries
from .rings import radial_read
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


EDGE_BASES = ("outermost-visible", "body-connected")


def edge_basis(value):
    if value is None:
        return "outermost-visible"
    if not isinstance(value, str) or value not in EDGE_BASES:
        raise InputError("Keep the outermost visible wood edge or follow the body-connected wood edge.")
    return value


def connected_wood(visible, region):
    """Measured bright wood inside the box, 4-connected back to its left measured-wood column."""
    joint = visible & region
    columns = np.flatnonzero(joint.any(axis=0))
    if not len(columns):
        return np.zeros_like(visible)
    # The drawn box carries the sample body along its left side; anything that cannot be
    # walked back to that column within the box is separate measured wood, not the body.
    seeds = np.zeros_like(visible)
    seeds[:, int(columns[0])] = joint[:, int(columns[0])]
    components, count = label(joint)
    joined = np.unique(components[seeds])
    joined = joined[joined > 0]
    return np.isin(components, joined) if count else seeds


def bark_margin(frame, params):
    outline, region = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    cutoff = value_range(params.get("minimum_wood_luminance", .19), "Minimum visible wood tone", .01, .85)
    minimum = integer(params.get("minimum_inward_pixels", 4), "Minimum material pixels inward of the edge", 2, 25)
    basis = edge_basis(params.get("edge_basis"))
    qualified = np.zeros(frame.shape, dtype=bool)
    scanned = native & region
    visible = native & (light >= cutoff)
    body = connected_wood(visible, region) if basis == "body-connected" else None
    rows = []
    for y in np.where(region.any(axis=1))[0]:
        if body is not None:
            columns = np.flatnonzero(body[y] & region[y])
        else:
            columns = np.flatnonzero(scanned[y] & (light[y] >= cutoff))
        if not len(columns):
            continue
        end = int(columns[-1])
        start = end-minimum+1
        if start<0 or end+1>=frame.shape[1] or not scanned[y,start:end+2].all():
            continue
        if body is not None and not body[y,start:end+1].all():
            continue
        if (light[y,start:end+1] < cutoff).any() or light[y,end+1] >= cutoff:
            continue
        qualified[y,end] = True
        rows.append({"original_row": int(y), "outer_wood_column": end, "next_original_luminance": rounded(light[y,end+1], 6)})
    statistics = {"requested_rows": int(region.any(axis=1).sum()), "qualified_edges": len(rows),
                  "median_margin_column": rounded(np.median([row["outer_wood_column"] for row in rows]), 4) if rows else None}
    if body is not None:
        statistics["body_connected_pixels"] = int(body.sum())
    return {
        "title": "Measured bark margin", "annotation": outline.tolist(), "edge_basis": basis,
        "statistics": statistics,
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
    ma, seen_a = local_average(a,a_mask,radius,.87)
    mb, seen_b = local_average(b,b_mask,radius,.87)
    common = region & a_mask & b_mask & seen_a & seen_b
    delta = np.abs(b-mb)-np.abs(a-ma)
    stronger = common & (delta>=departure)
    softer = common & (delta<=-departure)
    groups, count = label(stronger|softer)
    return {
        "title": "Sanding repeat detail", "annotation": outline.tolist(),
        "statistics": {"paired_original_px": int(common.sum()), "stronger_px": int(stronger.sum()),
                       "softer_px": int(softer.sum()), "changed_fraction": share((stronger|softer).sum(),common.sum()),
                       "changed_regions": int(count)},
        "changes": summaries(groups, delta, first.metadata.mm_per_pixel, 3, 70),
        "legend": "Compares absolute original local contrast around each measured position after removing broad lighting.",
    }, {"main": np.where(common, delta, np.nan), "support": common, "selection": stronger|softer, "uncertain": region&~common}
