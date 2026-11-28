"""Optical ray, resin and split measurements for original wood photographs."""

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label, sobel

from .colour import local_average, luminance_from_frame, rgb_lab
from .cover import area_mm2, share, summaries
from .spatial import read_polygon
from .texture import tensor
from .values import InputError, integer, record_id, rounded, value_range


def radial_rays(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    x0 = value_range(params.get("pith_x", 0), "Pith reference column (px)", -5000, 5000)
    y0 = value_range(params.get("pith_y", frame.shape[0]/2), "Pith reference row (px)", -5000, 5000)
    tolerance = value_range(params.get("angular_tolerance", 24), "Maximum radial departure (degrees)", 1, 89)
    radius = value_range(params.get("radius", 4), "Ray neighbourhood (px)", 1, 25)
    contrast = value_range(params.get("minimum_coherence", .60), "Minimum visible orientation coherence", .01, 1)
    light, native = luminance_from_frame(frame)
    smooth, regular = local_average(light, native, 1.2, .85)
    track, coherence, enough, strength = tensor(sobel(smooth, axis=1)/8, sobel(smooth, axis=0)/8, native&regular, radius)
    yy, xx = np.indices(frame.shape)
    radial = (np.degrees(np.arctan2(yy-y0, xx-x0)))%180
    deviation = np.abs((track-radial+90)%180-90)
    original = native & enough & area & (np.hypot(yy-y0, xx-x0)>1)
    eligible = original & (coherence >= contrast) & (strength > .00005)
    coherent = eligible & (deviation <= tolerance)
    return {
        "title": "Wood-ray orientation", "annotation": outline.tolist(),
        "statistics": {"measured_pixels": int(original.sum()), "oriented_pixels": int(eligible.sum()),
                       "radial_pixels": int(coherent.sum()), "radial_fraction": share(coherent.sum(), eligible.sum()),
                       "median_radial_departure": rounded(np.median(deviation[eligible]), 4) if eligible.any() else None},
        "legend": "Visible local image orientations close to the radial pith reference; other aligned wood features can give a similar reading.",
    }, {"main": np.where(eligible, deviation, np.nan), "support": original, "ripple": coherent, "coherence": coherence}


def resin_marks(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    minimum = value_range(params.get("minimum_yellow_departure", 9), "Minimum local yellow departure (Lab)", 1, 60)
    brightness = value_range(params.get("minimum_lightness", 27), "Minimum apparent lightness (L*)", 2, 100)
    smallest = integer(params.get("minimum_pixels", 6), "Minimum original mark size", 2, 50000)
    lab = rgb_lab(frame.rgb)
    yellow = lab[...,2]
    base, supported = local_average(yellow, frame.valid, 7, .90)
    delta = yellow-base
    actual = supported & frame.valid & area
    segments, count = label(actual & (lab[...,0] >= brightness) & (delta >= minimum))
    sizes = np.bincount(segments.ravel(), minlength=count+1)
    large = (segments > 0) & (sizes[segments] >= smallest)
    marks = summaries(segments*large, delta, frame.metadata.mm_per_pixel, smallest, 70)
    return {
        "title": "Resin-colour candidates", "annotation": outline.tolist(),
        "statistics": {"checked_pixels": int(actual.sum()), "colour_mark_pixels": int(large.sum()),
                       "visible_marks": len(marks), "visible_mm2": rounded(area_mm2(large.sum(), frame.metadata.mm_per_pixel), 6)},
        "marks": marks, "legend": "Native yellow departures relative to surrounding grain. This is a colour observation.",
    }, {"main": np.where(actual, delta, np.nan), "support": actual, "selection": large, "uncertain": area&~actual}


def resolve_bark_edges(store, workspace_id, params, frame):
    """Resolve a saved Measured bark margin finding into per-row edge positions for this grid."""
    saved_link = params.get("bark_margin")
    if isinstance(saved_link, dict) and isinstance(saved_link.get("edges"), list):
        return params
    key = params.get("bark_margin_result")
    if not key:
        return params
    try:
        saved = store.find_result(record_id(key, "result"))
    except KeyError as exc:
        raise InputError("The chosen bark-margin finding no longer exists.") from exc
    if saved.workspace_id != workspace_id or saved.operation != "bark-margin":
        raise InputError("Choose a saved Measured bark margin finding from this survey.")
    store.verify_result_sources(saved)
    source = saved.report.get("captures") or []
    if not source:
        raise InputError("The saved bark-margin finding has no original capture in this survey.")
    handle = store.find_capture(source[0].get("id"), workspace_id)
    if (handle.height, handle.width) != frame.shape or handle.measurement.orientation != frame.metadata.orientation:
        raise InputError("Choose an original or repeat capture with the same grid, scale and orientation.")
    if abs(handle.measurement.mm_per_pixel / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Choose an original or repeat capture with the same grid, scale and orientation.")
    edges = []
    for row in saved.report.get("edges", []):
        try:
            y, column = int(row["original_row"]), int(row["outer_wood_column"])
        except (KeyError, TypeError, ValueError) as exc:
            raise InputError("The saved bark-margin finding has unreadable per-row edge positions.") from exc
        if 0 <= y < frame.shape[0] and 0 <= column < frame.shape[1]:
            edges.append([y, column])
    resolved = dict(params)
    resolved.pop("bark_margin_result")
    resolved["bark_margin"] = {
        "result": saved.id, "capture": {"id": handle.id, "name": source[0].get("name")},
        "edge_basis": saved.report.get("edge_basis") or saved.params.get("edge_basis"),
        "edges": sorted(edges), "polygon": saved.report.get("annotation"),
    }
    return resolved


def split_candidates(frame, params):
    margin_link = params.get("bark_margin")
    box = params.get("points")
    if box is None and isinstance(margin_link, dict) and isinstance(margin_link.get("polygon"), list):
        # Reuse the original frame box the saved bark margin was measured in.
        box = margin_link["polygon"]
    outline, area = read_polygon(box, frame.shape)
    upper = value_range(params.get("maximum_split_luminance", .095), "Maximum apparent split luminance", .001, .6)
    minimum = integer(params.get("minimum_pixels", 5), "Minimum split footprint pixels", 2, 10000)
    aspect = value_range(params.get("minimum_elongation", 2.0), "Minimum footprint elongation", 1, 30)
    light, native = luminance_from_frame(frame)
    known = area & native
    pieces, count = label(known & (light<=upper))
    sizes = np.bincount(pieces.ravel(), minlength=count+1)
    invalid_neighbour = binary_dilation(~known)
    edge_columns = {}
    if isinstance(margin_link, dict):
        for row, column in margin_link.get("edges") or []:
            edge_columns[int(row)] = int(column)
    chosen = np.zeros(frame.shape, dtype=bool)
    details = []
    for key, bounds in enumerate(find_objects(pieces), start=1):
        if bounds is None or sizes[key]<minimum:
            continue
        members = pieces[bounds]==key
        y,x = np.where(members)
        eigen = np.linalg.eigvalsh(np.cov(np.stack([x,y])))
        elongation = np.sqrt((eigen[1]+.1)/(eigen[0]+.1))
        if elongation<aspect:
            continue
        chosen[bounds] |= members
        detail = {"original_pixels": int(sizes[key]), "elongation": rounded(elongation, 4),
                  "at_unmeasured_border": bool((invalid_neighbour[bounds]&members).any()),
                  "box": [bounds[1].start,bounds[0].start,bounds[1].stop,bounds[0].stop]}
        if edge_columns:
            # The stored edge cell and the cell immediately outward must carry the same
            # measured dark footprint for this split to be recorded as open at the edge.
            hits = [
                row for row in sorted({int(row) for row in y})
                if row in edge_columns and edge_columns[row]+1 < frame.shape[1]
                and pieces[row, edge_columns[row]] == key and pieces[row, edge_columns[row]+1] == key
            ]
            detail["opens_at_edge"] = bool(hits)
            detail["edge_rows"] = hits
        details.append(detail)
    statistics = {"original_pixels": int(known.sum()), "shape_candidates": len(details),
                  "possible_split_pixels": int(chosen.sum()), "bounded_candidates": sum(not r["at_unmeasured_border"] for r in details)}
    report = {
        "title": "Dark split candidates", "annotation": outline.tolist(),
        "statistics": statistics,
        "splits": details[:100], "legend": "Elongated dark measured footprints only. Inspect alignment with the grain separately.",
    }
    if edge_columns:
        statistics["edge_linked_splits"] = sum(bool(row.get("opens_at_edge")) for row in details)
        statistics["edge_linked_rows"] = sum(len(row.get("edge_rows") or []) for row in details)
        report["edge_link"] = {
            "result": margin_link.get("result"), "capture": (margin_link.get("capture") or {}).get("name"),
            "edge_basis": margin_link.get("edge_basis"), "edges_compared": len(edge_columns),
        }
        report["legend"] += " Splits marked as open at the edge have measured dark in the saved edge cell and the next cell outward."
    return report, {"main": np.where(known, light, np.nan), "support": known, "selection": chosen, "uncertain": area&~known}
