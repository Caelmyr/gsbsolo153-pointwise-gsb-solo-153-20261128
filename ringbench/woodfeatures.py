"""Optical ray, resin and split measurements for original wood photographs."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, find_objects, label, sobel

from .colour import local_average, luminance_from_frame, rgb_lab
from .cover import area_mm2, share, summaries
from .spatial import read_polygon
from .texture import tensor
from .values import InputError, integer, member, point, rounded, sequence, value_range


PITH_OBJECTIVES = ("combined", "balanced")


@dataclass(frozen=True)
class OrientationField:
    """Visible local orientation evidence, independent of any pith reference."""

    tolerance: float
    contrast: float
    enough: np.ndarray
    native: np.ndarray
    coherence: np.ndarray
    strength: np.ndarray
    track: np.ndarray
    yy: np.ndarray
    xx: np.ndarray

    def reading(self, area, x0, y0):
        radial = (np.degrees(np.arctan2(self.yy-y0, self.xx-x0)))%180
        deviation = np.abs((self.track-radial+90)%180-90)
        original = self.native & self.enough & area & (np.hypot(self.yy-y0, self.xx-x0)>1)
        eligible = original & (self.coherence >= self.contrast) & (self.strength > .00005)
        return deviation, original, eligible, eligible & (deviation <= self.tolerance)


def orientation_field(frame, params):
    tolerance = value_range(params.get("angular_tolerance", 24), "Maximum radial departure (degrees)", 1, 89)
    radius = value_range(params.get("radius", 4), "Ray neighbourhood (px)", 1, 25)
    contrast = value_range(params.get("minimum_coherence", .60), "Minimum visible orientation coherence", .01, 1)
    light, native = luminance_from_frame(frame)
    smooth, regular = local_average(light, native, 1.2, .85)
    track, coherence, enough, strength = tensor(sobel(smooth, axis=1)/8, sobel(smooth, axis=0)/8, native&regular, radius)
    yy, xx = np.indices(frame.shape)
    return OrientationField(tolerance, contrast, enough, native, coherence, strength, track, yy, xx)


def radial_rays(frame, params):
    if params.get("pith_candidates") is not None:
        return compare_piths(frame, params)
    outline, area = read_polygon(params.get("points"), frame.shape)
    x0 = value_range(params.get("pith_x", 0), "Pith reference column (px)", -5000, 5000)
    y0 = value_range(params.get("pith_y", frame.shape[0]/2), "Pith reference row (px)", -5000, 5000)
    field = orientation_field(frame, params)
    deviation, original, eligible, coherent = field.reading(area, x0, y0)
    return {
        "title": "Wood-ray orientation", "annotation": outline.tolist(),
        "statistics": {"measured_pixels": int(original.sum()), "oriented_pixels": int(eligible.sum()),
                       "radial_pixels": int(coherent.sum()), "radial_fraction": share(coherent.sum(), eligible.sum()),
                       "median_radial_departure": rounded(np.median(deviation[eligible]), 4) if eligible.any() else None},
        "legend": "Visible local image orientations close to the radial pith reference; other aligned wood features can give a similar reading.",
    }, {"main": np.where(eligible, deviation, np.nan), "support": original, "ripple": coherent, "coherence": field.coherence}


def compare_piths(frame, params):
    outline, area = read_polygon(params.get("points"), frame.shape)
    marked = [point(item, "Pith candidate") for item in sequence(params.get("pith_candidates"), "Pith candidates", 2, 6)]
    if len({(round(x, 6), round(y, 6)) for x, y in marked}) != len(marked):
        raise InputError("Pith candidates must be distinct positions.")
    minimum = integer(params.get("minimum_half_radials", 1), "Minimum radial original pixels per rectangle half", 1, 100000000)
    objective = member(params.get("pith_objective", "combined"), PITH_OBJECTIVES, "Pith adoption objective")
    field = orientation_field(frame, params)
    rows = np.flatnonzero(area.any(axis=1))
    if not rows.size:
        raise InputError("The measurement area covers no original image rows.")
    middle = (int(rows[0])+int(rows[-1]))/2
    upper = field.yy <= middle
    entries = []
    for x0, y0 in marked:
        planes = field.reading(area, x0, y0)
        coherent = planes[3]
        entries.append({
            "position": [x0, y0], "planes": planes,
            "upper": int((coherent & upper).sum()), "lower": int((coherent & ~upper).sum()),
        })

    def score(entry):
        weaker = min(entry["upper"], entry["lower"])
        combined = entry["upper"]+entry["lower"]
        return (weaker, combined) if objective == "balanced" else (combined, weaker)

    qualified = [entry for entry in entries if entry["upper"] >= minimum and entry["lower"] >= minimum]
    adopted = max(qualified, key=score, default=None)
    shown = adopted if adopted is not None else max(entries, key=score)
    piths = [
        {
            "candidate": index, "position": [rounded(v, 3) for v in entry["position"]],
            "upper_radials": entry["upper"], "lower_radials": entry["lower"],
            "combined_radials": entry["upper"]+entry["lower"],
            "weaker_half_radials": min(entry["upper"], entry["lower"]),
            "qualifies": entry["upper"] >= minimum and entry["lower"] >= minimum,
            "adopted": entry is adopted,
        }
        for index, entry in enumerate(entries, start=1)
    ]
    if adopted is None:
        adopted_pith = None
        reason = f"No marked pith reaches {minimum} radial original pixels in both rectangle halves; no pith is adopted."
    else:
        position = [rounded(v, 3) for v in adopted["position"]]
        adopted_pith = {"position": position, "objective": objective, "grid": list(frame.shape)}
        reason = (f"Adopted pith ({position[0]}, {position[1]}) by the {objective} objective with "
                  f"{min(adopted['upper'], adopted['lower'])} radial original pixels in its weaker rectangle half.")
    deviation, original, eligible, coherent = shown["planes"]
    return {
        "title": "Wood-ray orientation", "annotation": outline.tolist(),
        "statistics": {"measured_pixels": int(original.sum()), "oriented_pixels": int(eligible.sum()),
                       "radial_pixels": int(coherent.sum()), "radial_fraction": share(coherent.sum(), eligible.sum()),
                       "median_radial_departure": rounded(np.median(deviation[eligible]), 4) if eligible.any() else None,
                       "half_split_row": rounded(middle, 3), "minimum_half_radials": minimum,
                       "qualified_candidates": len(qualified)},
        "piths": piths, "adopted_pith": adopted_pith,
        "decision": {"usable": adopted is not None, "reason": reason},
        "legend": "Radial original pixels of each marked pith, counted separately in the upper and lower halves of "
                  "the measured rectangle; other aligned wood features can give a similar reading.",
    }, {"main": np.where(eligible, deviation, np.nan), "support": original, "ripple": coherent, "coherence": field.coherence}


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
