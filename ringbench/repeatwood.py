"""Original bark edges, hand-marked growth arcs and aligned repeat surface reads."""

import numpy as np
from scipy.ndimage import label

from .colour import local_average, luminance_from_frame
from .cover import share, summaries
from .rings import radial_read
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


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
    nominal = params.get("nominal_radius_mm")
    tolerance = params.get("radius_tolerance_mm")
    if (nominal is None) != (tolerance is None):
        raise InputError("Enter both the nominal arc radius and its tolerance, or neither.")
    known = np.isfinite(trace.measured_plane)
    r = np.hypot(trace.path.pixels[:,0]-x0, trace.path.pixels[:,1]-y0)*frame.metadata.mm_per_pixel
    use = np.nonzero(known)[0]
    points = np.rint(trace.path.pixels[known]).astype(int)
    mask = np.zeros(frame.shape, dtype=bool)
    radius = np.full(frame.shape, np.nan)
    mask[points[:,1],points[:,0]] = True
    radius[points[:,1],points[:,0]] = r[known]
    planes = {"main": radius, "support": mask, "path": mask}
    statistics = {"observed_stations": int(known.sum()), "unmeasured_stations": int((~known).sum()),
                  "median_radius_mm": rounded(np.median(r[known]), 5) if use.size else None,
                  "radius_spread_mm": rounded(np.ptp(r[known]), 5) if use.size else None}
    if nominal is None:
        positions = [
            {"station": int(i), "radius_mm": rounded(r[i], 5), "distance_mm": rounded(trace.path.distances[i], 5)}
            for i in use
        ]
        return {
            "title": "Growth-arc radius check", "annotation": trace.marks.tolist(),
            "statistics": statistics,
            "radii": positions, "legend": "Measures the radial spread of a traced arc around the supplied pith reference.",
        }, planes
    nominal = value_range(nominal, "Nominal arc radius (mm)", .001, 5000)
    tolerance = value_range(tolerance, "Arc radius tolerance (mm)", 0, 500)
    positions = []
    outliers = []
    for i in range(len(r)):
        row = {"station": int(i), "distance_mm": rounded(trace.path.distances[i], 5)}
        if known[i]:
            departure = float(r[i])-nominal
            inside = abs(departure) <= tolerance
            row.update(measured=True, radius_mm=rounded(r[i], 5),
                       departure_mm=rounded(departure, 5), within_tolerance=bool(inside))
            if not inside:
                outliers.append({"station": int(i), "radius_mm": rounded(r[i], 5), "departure_mm": rounded(departure, 5)})
        else:
            row.update(measured=False, radius_mm=None, departure_mm=None, within_tolerance=None)
        positions.append(row)
    missing = int((~known).sum())
    confirmed = not missing and not outliers
    listed = ", ".join(str(row["station"]) for row in outliers[:12])
    if len(outliers) > 12:
        listed += ", …"
    if confirmed:
        reason = f"All {len(r)} stations are measured and within ±{tolerance:g} mm of the nominal {nominal:g} mm radius."
    elif missing and outliers:
        reason = (f"{missing} of {len(r)} stations lack measured original samples, and stations {listed} exceed "
                  f"±{tolerance:g} mm around the nominal {nominal:g} mm radius; the arc is not confirmed.")
    elif missing:
        reason = f"{missing} of {len(r)} stations lack measured original samples; the arc is not confirmed."
    else:
        reason = f"Stations {listed} fall outside ±{tolerance:g} mm of the nominal {nominal:g} mm radius; the arc is not confirmed."
    statistics.update(
        nominal_radius_mm=rounded(nominal, 5), radius_tolerance_mm=rounded(tolerance, 5),
        stations_beyond_tolerance=len(outliers),
        largest_abs_departure_mm=rounded(np.max(np.abs(r[known]-nominal)), 5) if use.size else None,
        arc_confirmed=confirmed,
    )
    return {
        "title": "Growth-arc radius check", "annotation": trace.marks.tolist(),
        "statistics": statistics,
        "decision": {"usable": confirmed, "reason": reason},
        "radii": positions, "out_of_tolerance": outliers,
        "legend": "Confirms the traced arc only when every station is measured on the original image and each station "
                  "radius meets the nominal value within tolerance; single-station departures are listed and never hidden by the median.",
    }, planes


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
