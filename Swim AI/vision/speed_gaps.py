"""Linear interpolation of short, bounded gaps in forward waist speed."""

from bisect import bisect_left
from math import isfinite
from statistics import median

NEAR_ERROR_S = 0.15
MAX_GAP_S = 0.20
LOW_FRACTION = 0.10


def fill_waist_speeds(run):
    """Process a fresh or freshly loaded waist run, without changing any hip coordinates."""
    if run["settings"].get("target") != "waist" or "speed_cleanup" in run:
        return run
    rows = run["samples"]
    times = [r["seconds"] for r in rows]
    raw = [r["speed_px_s"] for r in rows]
    finite = [v for v in raw if v is not None and isfinite(v)]
    if not finite:
        raise ValueError("No waist speed samples are available to interpolate.")
    limit = LOW_FRACTION * median(finite)
    # Freeze the original errors so a flagged low cannot invalidate its neighbours.
    errors = [
        t
        for t, v, row in zip(times, raw, rows, strict=True)
        if v is None
        or not isfinite(v)
        or v < 0
        or row.get("pose_rejection")
        or row.get("speed_gap")
        or row.get("point_source") == "interpolated"
    ]
    anchors = []
    for i, (t, v, row) in enumerate(zip(times, raw, rows, strict=True)):
        row["raw_speed_px_s"] = v if v is not None and isfinite(v) else None
        reason = None
        if row["raw_speed_px_s"] is None:
            reason = row.get("speed_gap") or "missing speed"
        elif v < 0:
            reason = "negative speed"
        elif v < limit:
            j = bisect_left(errors, t - NEAR_ERROR_S - 1e-8)
            if j < len(errors) and errors[j] <= t + NEAR_ERROR_S + 1e-8:
                reason = "low speed near tracking error"
        if reason:
            row.update(speed_px_s=None, speed_source="missing", speed_gap=reason)
        else:
            row["speed_source"] = "tracked"
            anchors.append(i)

    if len(anchors) < 2:
        raise ValueError(
            "Too few reliable forward speeds to interpolate. Try another interval."
        )
    filled = 0
    for left, right in zip(anchors, anchors[1:]):
        if right == left + 1:
            continue
        span = times[right] - times[left]
        # Width of the missing samples, excluding half a sample at each anchor.
        gap = span - 0.5 * (
            times[left + 1] - times[left] + times[right] - times[right - 1]
        )
        if span <= 0 or gap >= MAX_GAP_S - 1e-8:
            continue
        for i in range(left + 1, right):
            fraction = (times[i] - times[left]) / span
            value = raw[left] + fraction * (raw[right] - raw[left])
            rows[i].update(speed_px_s=round(value, 4), speed_source="linear")
            filled += 1

    run["usable"] = len(anchors) + filled
    run["speed_cleanup"] = {
        "method": "linear",
        "tracked": len(anchors),
        "filled": filled,
        "unfilled": len(rows) - run["usable"],
        "low_cutoff_px_s": round(limit, 5),
        "near_error_s": NEAR_ERROR_S,
        "max_gap_s": MAX_GAP_S,
    }
    if len(anchors) != len(rows):
        # The previous relative percentages used the uncorrected trajectory.
        avg = (
            sum(r["speed_px_s"] for r in rows) / len(rows)
            if run["usable"] == len(rows)
            else None
        )
        for row in rows:
            row["relative_percent"] = (
                round(row["speed_px_s"] * 100 / avg, 4) if avg else None
            )
    return run
