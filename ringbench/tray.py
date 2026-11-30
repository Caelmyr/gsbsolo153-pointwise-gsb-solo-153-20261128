"""Plan reusable wooden tray compartments from the latewood pre-slot line.

The same radial transect that reads latewood dark bands supplies the tray's
ruler line: each bracketed dark band is one pre-slot. A stop bar inserted into
a pre-slot occupies the whole dark band, from the band start to the first
station that is light again. Two inserted bars bound one compartment and the
clear length between their inner edges is read directly from the transect
distance table.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .rings import measured_bands, radial_read
from .values import InputError, integer, rounded, value_range


LENGTH_TOLERANCE_MM = 1e-6
SLOT_TOLERANCE_STATIONS = 0


@dataclass(frozen=True)
class TrayReading:
    bands: list
    positions: np.ndarray
    station_count: int
    start_mm: np.ndarray
    end_mm: np.ndarray
    pitch_mm: float
    total_length_mm: float
    complete: bool
    gaps: list


def read_tray(frame, params, trace=None):
    if trace is None:
        trace = radial_read(frame, params)
    cutoff = value_range(params.get("maximum_band_luminance", .25), "Maximum latewood-band luminance", .008, .85)
    minimum = integer(params.get("minimum_band_stations", 2), "Minimum band station count", 1, 60)
    bands = measured_bands(trace, cutoff, minimum)
    positions = np.asarray([band["start_station"] for band in bands], dtype=int)
    distances = trace.path.distances
    start_mm = distances[positions]
    end_mm = distances[[band["first_station_after"] for band in bands]]
    plane = trace.measured_plane
    complete = bool(np.isfinite(plane).all())
    gaps = []
    if not complete:
        invalid = ~np.isfinite(plane)
        edges = np.flatnonzero(np.diff(np.r_[False, invalid, False]))
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            gaps.append({
                "first_unsupported_station": int(start),
                "first_supported_station": int(stop),
                "from_mm": rounded(float(distances[start]), 5),
                "to_mm": rounded(float(distances[min(stop, len(distances) - 1)]), 5),
            })
    return TrayReading(
        bands, positions, len(distances), start_mm, end_mm,
        float(distances[1] - distances[0]), float(distances[-1]), complete, gaps,
    )


def requested_lengths(params):
    lengths = []
    for label, key in (("First sample net length (mm)", "first_net_length_mm"),
                       ("Second sample net length (mm)", "second_net_length_mm")):
        lengths.append(value_range(params.get(key), label, .001, 1000))
    if abs(lengths[0] - lengths[1]) <= LENGTH_TOLERANCE_MM:
        raise InputError("Enter two distinct net lengths so each sample keeps its own compartment.")
    return lengths


def fits(available_mm, required_mm):
    return available_mm + LENGTH_TOLERANCE_MM >= required_mm


def compartment(reading, left, right):
    """Inner clear span between the right edge of one bar and the left edge of another."""
    return float(reading.start_mm[right] - reading.end_mm[left])


def free_segments(reading, installed):
    """Open slot-bottom stretches between installed bars, including the tray ends."""
    segments = []
    bounds = [-1, *sorted(installed), len(reading.bands)]
    for index in range(len(bounds) - 1):
        left_bar, right_bar = bounds[index], bounds[index + 1]
        start_mm = 0.0 if left_bar < 0 else float(reading.end_mm[left_bar])
        finish_mm = reading.total_length_mm if right_bar >= len(reading.bands) else float(reading.start_mm[right_bar])
        segments.append({
            "from_pre_slot": None if left_bar < 0 else int(reading.bands[left_bar]["start_station"]),
            "to_pre_slot": None if right_bar >= len(reading.bands) else int(reading.bands[right_bar]["start_station"]),
            "length_mm": rounded(finish_mm - start_mm, 5),
        })
    return segments


def leftover_segments(reading, installed, chosen):
    """Continuous empty stretches outside both compartments, end remnants included."""
    compartment_pairs = {(chosen[0], chosen[1]), (chosen[2], chosen[3])}
    segments = []
    bounds = [-1, *sorted(installed), len(reading.bands)]
    for index in range(len(bounds) - 1):
        left_bar, right_bar = bounds[index], bounds[index + 1]
        if (left_bar, right_bar) in compartment_pairs:
            continue
        start_mm = 0.0 if left_bar < 0 else float(reading.end_mm[left_bar])
        finish_mm = reading.total_length_mm if right_bar >= len(reading.bands) else float(reading.start_mm[right_bar])
        segments.append({
            "from_pre_slot": None if left_bar < 0 else int(reading.bands[left_bar]["start_station"]),
            "to_pre_slot": None if right_bar >= len(reading.bands) else int(reading.bands[right_bar]["start_station"]),
            "length_mm": rounded(finish_mm - start_mm, 5),
        })
    return segments


def _enrich(reading, indices, lengths):
    bars = sorted(indices)
    installed = set(bars)
    clear = {
        (left, right): compartment(reading, left, right)
        for left, right in combinations(bars, 2)
        if not any(left < middle < right for middle in installed)
    }
    placements = {}
    for length in lengths:
        placements[length] = [
            (left, right) for (left, right), span in clear.items() if fits(span, length)
        ]
    return bars, installed, clear, placements


def solve(reading, lengths):
    plans = []
    band_count = len(reading.bands)
    for count in (3, 4):
        if band_count < count:
            continue
        for indices in combinations(range(band_count), count):
            bars, installed, clear, placements = _enrich(reading, indices, lengths)
            if not all(placements[length] for length in lengths):
                continue
            # Two compartments must be disjoint; a shared middle bar is allowed.
            chosen = None
            for first_left, first_right in placements[lengths[0]]:
                for second_left, second_right in placements[lengths[1]]:
                    if first_right <= second_left or second_right <= first_left:
                        chosen = (first_left, first_right, second_left, second_right)
                        break
                if chosen is not None:
                    break
            if chosen is None:
                continue
            longest_free = max(
                segment["length_mm"] for segment in leftover_segments(reading, installed, chosen)
            )
            plans.append({
                "bars": bars, "chosen": chosen,
                "bar_count": count, "longest_free_segment_mm": longest_free,
            })
    if not plans:
        return []
    minimum_bars = min(plan["bar_count"] for plan in plans)
    plans = [plan for plan in plans if plan["bar_count"] == minimum_bars]
    longest = max(plan["longest_free_segment_mm"] for plan in plans)
    plans = [plan for plan in plans if abs(plan["longest_free_segment_mm"] - longest) <= LENGTH_TOLERANCE_MM]

    def ranking(plan):
        first_left, first_right, second_left, second_right = plan["chosen"]
        return (first_left, first_right, second_left, second_right, tuple(plan["bars"]))

    plans.sort(key=ranking)
    best = plans[0]
    alternatives = []
    for plan in plans[1:]:
        alternatives.append({
            "pre_slot_indices": [index + 1 for index in plan["bars"]],
            "bar_count": plan["bar_count"],
            "longest_free_segment_mm": plan["longest_free_segment_mm"],
        })
    best["alternatives"] = alternatives
    return [best]


def _slot_rows(reading):
    rows = []
    for index, band in enumerate(reading.bands):
        rows.append({
            "pre_slot": index + 1,
            "start_station": int(band["start_station"]),
            "first_light_station": int(band["first_station_after"]),
            "bar_inner_start_mm": rounded(float(reading.start_mm[index]), 5),
            "bar_inner_end_mm": rounded(float(reading.end_mm[index]), 5),
            "dark_width_mm": band["dark_width_mm"],
            "position": band["original_position"],
        })
    return rows


def _bar_rows(reading, bars):
    rows = []
    for band_index in bars:
        band = reading.bands[band_index]
        rows.append({
            "pre_slot": band_index + 1,
            "start_station": int(band["start_station"]),
            "first_light_station": int(band["first_station_after"]),
            "occupied_from_mm": rounded(float(reading.start_mm[band_index]), 5),
            "occupied_to_mm": rounded(float(reading.end_mm[band_index]), 5),
            "position": band["original_position"],
        })
    return rows


def _compartment_rows(reading, chosen, lengths):
    first_length, second_length = lengths
    a_left, a_right, b_left, b_right = chosen
    spans = {
        "first": (a_left, a_right, first_length),
        "second": (b_left, b_right, second_length),
    }
    rows = []
    for label, (left, right, required) in spans.items():
        clear_mm = compartment(reading, left, right)
        rows.append({
            "sample": label,
            "required_net_length_mm": rounded(required, 5),
            "left_bar_pre_slot": left + 1,
            "right_bar_pre_slot": right + 1,
            "clear_inner_length_mm": rounded(clear_mm, 5),
            "slack_mm": rounded(clear_mm - required, 5),
            "stations_occupied": [int(reading.bands[left]["first_station_after"]),
                                  int(reading.bands[right]["start_station"])],
        })
    return rows


def tray_compartments(frame, params):
    trace = radial_read(frame, params)
    reading = read_tray(frame, params, trace)
    lengths = requested_lengths(params)
    pending = not reading.complete or len(reading.bands) < 3
    marks = trace.marks.tolist()

    pre_slot_mask = np.zeros(frame.shape, dtype=bool)
    for band in reading.bands:
        x, y = np.rint(trace.path.pixels[band["start_station"]:band["first_station_after"]]).astype(int).T
        pre_slot_mask[y, x] = True
    path_mask = np.zeros(frame.shape, dtype=bool)
    valid_stations = np.isfinite(trace.measured_plane)
    x, y = np.rint(trace.path.pixels[valid_stations]).astype(int).T
    path_mask[y, x] = True
    main = np.where(path_mask, trace.luminance, np.nan)

    report = {
        "title": "Wooden tray compartment sheet",
        "annotation": marks,
        "unit": "mm",
        "pre_slots": _slot_rows(reading),
        "statistics": {
            "pre_slot_count": len(reading.bands),
            "ruler_stations": reading.station_count,
            "station_pitch_mm": rounded(reading.pitch_mm, 5),
            "ruler_length_mm": rounded(reading.total_length_mm, 5),
            "scan_complete": reading.complete,
        },
        "scan_gaps": reading.gaps,
        "legend": "Each pre-slot is a bracketed dark band on the ruler line; an inserted stop bar fills it completely.",
    }

    if pending:
        reason = "The ruler line has unsupported stations that could hide pre-slots." if not reading.complete \
            else "At least three pre-slots are needed to bound two compartments."
        report["decision"] = {"usable": False, "reason": reason + " Complete the scan before issuing a sheet."}
        report["compartments"] = []
        report["stop_bars"] = []
        report["statistics"].update({"stop_bar_count": 0, "longest_free_segment_mm": None,
                                     "first_net_length_mm": rounded(lengths[0], 5),
                                     "second_net_length_mm": rounded(lengths[1], 5)})
        return report, {"main": main, "support": path_mask, "pre_slots": pre_slot_mask,
                        "installed_bars": np.zeros(frame.shape, dtype=bool),
                        "compartments": np.zeros(frame.shape, dtype=bool)}

    plans = solve(reading, lengths)
    if not plans:
        report["decision"] = {"usable": False,
                              "reason": "No pair of bar-bounded compartments on the pre-slots fits both net lengths."}
        report["compartments"] = []
        report["stop_bars"] = []
        report["statistics"].update({"stop_bar_count": 0, "longest_free_segment_mm": None,
                                     "first_net_length_mm": rounded(lengths[0], 5),
                                     "second_net_length_mm": rounded(lengths[1], 5)})
        return report, {"main": main, "support": path_mask, "pre_slots": pre_slot_mask,
                        "installed_bars": np.zeros(frame.shape, dtype=bool),
                        "compartments": np.zeros(frame.shape, dtype=bool)}

    plan = plans[0]
    bars = plan["bars"]
    installed_set = set(bars)
    bar_mask = np.zeros(frame.shape, dtype=bool)
    for band_index in bars:
        band = reading.bands[band_index]
        x, y = np.rint(trace.path.pixels[band["start_station"]:band["first_station_after"]]).astype(int).T
        bar_mask[y, x] = True

    compartment_mask = np.zeros(frame.shape, dtype=bool)
    a_left, a_right, b_left, b_right = plan["chosen"]
    for left, right in ((a_left, a_right), (b_left, b_right)):
        start = reading.bands[left]["first_station_after"]
        stop = reading.bands[right]["start_station"]
        x, y = np.rint(trace.path.pixels[start:stop + 1]).astype(int).T
        compartment_mask[y, x] = True

    segments = leftover_segments(reading, installed_set, plan["chosen"])
    report.update({
        "decision": {"usable": True,
                     "reason": "Both samples fit simultaneously between installed stop bars on original pre-slots."},
        "stop_bars": _bar_rows(reading, bars),
        "compartments": _compartment_rows(reading, plan["chosen"], lengths),
        "free_segments": segments,
        "equivalent_sheets": plan["alternatives"],
        "statistics": report["statistics"] | {
            "stop_bar_count": plan["bar_count"],
            "longest_free_segment_mm": plan["longest_free_segment_mm"],
            "first_net_length_mm": rounded(lengths[0], 5),
            "second_net_length_mm": rounded(lengths[1], 5),
            "shared_middle_bar": plan["bar_count"] == 3,
        },
        "legend": "Insert the listed stop bars; each compartment's two inner edges equal the requested net length. "
                  "Tray ends stay open for piece removal and are never compartment walls.",
    })
    return report, {"main": main, "support": path_mask, "pre_slots": pre_slot_mask,
                    "installed_bars": bar_mask, "compartments": compartment_mask}


def _observed_band_index(reading, start_station):
    matches = [index for index, band in enumerate(reading.bands)
               if abs(band["start_station"] - start_station) <= SLOT_TOLERANCE_STATIONS]
    if not matches:
        raise InputError(f"Station {start_station} is not the dark start of an original pre-slot.")
    return matches[0]


def verify_installation(frame, params, observed_stations, adopted=None):
    reading = read_tray(frame, params)
    lengths = requested_lengths(params)
    if not reading.complete:
        return {"usable": False, "verified": False,
                "reason": "The ruler line has unsupported stations; rescan before accepting the installation."}
    try:
        observed = sorted({_observed_band_index(reading, int(station)) for station in observed_stations})
    except (TypeError, ValueError) as exc:
        raise InputError("List the dark-start station of each installed stop bar.") from exc
    observed_set = set(observed)

    result = {
        "usable": True,
        "verified": False,
        "observed_pre_slots": [index + 1 for index in observed],
        "observed_bar_count": len(observed),
    }

    # Every compartment must be bounded by two installed bars with no bar between them.
    adjacency = [
        (left, right) for left, right in combinations(observed, 2)
        if not any(left < middle < right for middle in observed_set)
    ]
    spans = {(left, right): compartment(reading, left, right) for left, right in adjacency}
    available = {
        length: [pair for pair, span in spans.items() if fits(span, length)]
        for length in lengths
    }
    if not all(available[length] for length in lengths):
        blocked = _blocked_samples(reading, observed, lengths, spans)
        result["reason"] = "At least one sample has no clear bar-to-bar compartment of its net length."
        result["blocked_samples"] = blocked
        return result

    chosen = None
    first_options, second_options = available[lengths[0]], available[lengths[1]]
    for first_pair in first_options:
        for second_pair in second_options:
            if first_pair[1] <= second_pair[0] or second_pair[1] <= first_pair[0]:
                chosen = (first_pair, second_pair)
                break
        if chosen is not None:
            break
    if chosen is None:
        result["reason"] = "The two fitting compartments overlap; the samples cannot be placed at the same time."
        result["blocked_samples"] = _blocked_samples(reading, observed, lengths, spans)
        return result

    longest_free = max(
        segment["length_mm"]
        for segment in leftover_segments(reading, observed_set, (chosen[0][0], chosen[0][1],
                                                                 chosen[1][0], chosen[1][1]))
    )
    result.update({
        "compartments": [
            {"sample": "first", "left_bar_pre_slot": pair[0] + 1, "right_bar_pre_slot": pair[1] + 1,
             "clear_inner_length_mm": rounded(spans[pair], 5)}
            for pair in chosen
        ],
        "longest_free_segment_mm": longest_free,
    })
    if adopted is not None:
        bar_limit = adopted.get("stop_bar_count")
        leftover_floor = adopted.get("longest_free_segment_mm")
        result["adopted_stop_bar_count"] = bar_limit
        result["adopted_longest_free_segment_mm"] = leftover_floor
        if bar_limit is not None and len(observed) > bar_limit:
            result["reason"] = (f"The installation uses {len(observed)} stop bars, more than the adopted "
                                f"sheet's {bar_limit}.")
            return result
        if leftover_floor is not None and longest_free + LENGTH_TOLERANCE_MM < leftover_floor:
            result["reason"] = (f"The longest continuous leftover is {longest_free:g} mm, shorter than the "
                                f"adopted sheet's {leftover_floor:g} mm.")
            return result
    result.update({
        "verified": True,
        "reason": "Installed bars bound two simultaneous compartments with the requested net lengths.",
    })
    return result


def _blocked_samples(reading, observed, lengths, spans):
    notes = []
    for label, required in zip(("first", "second"), lengths, strict=True):
        candidates = [
            {"left_bar_pre_slot": left + 1, "right_bar_pre_slot": right + 1,
             "clear_inner_length_mm": rounded(span, 5)}
            for (left, right), span in spans.items() if fits(span, required)
        ]
        if candidates:
            continue
        blockers = []
        for left, right in spans:
            span = spans[(left, right)]
            if span < required:
                blockers.append({"left_bar_pre_slot": left + 1, "right_bar_pre_slot": right + 1,
                                 "clear_inner_length_mm": rounded(span, 5),
                                 "short_by_mm": rounded(required - span, 5)})
        notes.append({"sample": label, "required_net_length_mm": rounded(required, 5),
                      "reason": "No uninterrupted bar-to-bar span reaches this net length.",
                      "undersized_spans": blockers})
    return notes
