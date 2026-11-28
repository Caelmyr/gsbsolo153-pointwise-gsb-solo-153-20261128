"""Optical ray, resin and split measurements for original wood photographs."""

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label, sobel

from .colour import local_average, luminance_from_frame, rgb_lab
from .cover import area_mm2, share, summaries
from .spatial import read_polygon
from .texture import tensor
from .values import integer, rounded, value_range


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


def split_candidates(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    upper = value_range(params.get("maximum_split_luminance", .095), "Maximum apparent split luminance", .001, .6)
    minimum = integer(params.get("minimum_pixels", 5), "Minimum split footprint pixels", 2, 10000)
    aspect = value_range(params.get("minimum_elongation", 2.0), "Minimum footprint elongation", 1, 30)
    light, native = luminance_from_frame(frame)
    known = area & native
    pieces, count = label(known & (light<=upper))
    sizes = np.bincount(pieces.ravel(), minlength=count+1)
    invalid_neighbour = binary_dilation(~known)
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
        details.append({"original_pixels": int(sizes[key]), "elongation": rounded(elongation, 4),
                        "at_unmeasured_border": bool((invalid_neighbour[bounds]&members).any()),
                        "box": [bounds[1].start,bounds[0].start,bounds[1].stop,bounds[0].stop]})
    return {
        "title": "Dark split candidates", "annotation": outline.tolist(),
        "statistics": {"original_pixels": int(known.sum()), "shape_candidates": len(details),
                       "possible_split_pixels": int(chosen.sum()), "bounded_candidates": sum(not r["at_unmeasured_border"] for r in details)},
        "splits": details[:100], "legend": "Elongated dark measured footprints only. Inspect alignment with the grain separately.",
    }, {"main": np.where(known, light, np.nan), "support": known, "selection": chosen, "uncertain": area&~known}
