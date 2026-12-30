"""Compute facts in Python. Each tool is bound to one video by FastAPI."""

from math import isfinite
from statistics import mean, pstdev

from langchain.tools import tool


def make_tools(clip, run, folder=None):
    rows = run["samples"] if run else []
    valid = [
        s
        for s in rows
        if isinstance(s.get("speed_px_s"), (float, int)) and isfinite(s["speed_px_s"])
    ]
    missing = "No usable speed measurements. Motion analysis has no result. Try a different interval in chat."

    cleanup = (run or {}).get("speed_cleanup")
    quality = (
        f"Includes {cleanup['filled']} linearly interpolated speeds. "
        if cleanup
        else ""
    )

    @tool
    def clip_info() -> str:
        """Read this video's dimensions, frame rate, length and camera label."""
        return (
            f"{clip['width']} x {clip['height']} pixels, {clip['fps']} fps, "
            f"{clip['duration']} seconds. Recording setup: {clip['mode']}."
        )

    @tool
    def tracking_quality() -> str:
        """Check coverage, reliability limits, image resolution and tracking interval."""
        if not rows:
            return missing
        return (
            f"{len(valid)}/{len(rows)} usable speed samples in {rows[0]['seconds']:.2f}–{rows[-1]['seconds']:.2f} s. "
            f"Camera setting: {run['settings']['camera']}. Method: {run.get('method', 'optical flow')}. "
            f"Working image: {run['width']} x {run['height']}. "
            f"{quality}Coverage does not measure accuracy. Check the tracking dots for drift."
        )

    @tool
    def speed_summary() -> str:
        """Find lowest and highest signed projected image speeds, timestamps and variation."""
        if not valid:
            return missing

        def describe(row):
            pct = row.get("relative_percent")
            rel = (
                f" ({pct:.1f}% of interval mean)"
                if pct is not None and len(valid) == len(rows)
                else ""
            )
            return f"{row['speed_px_s']:.2f} px/s{rel} at {row['seconds']:.2f} s"

        speeds = [r["speed_px_s"] for r in valid]
        return (
            (
                "Waist estimate from the hip midpoint. "
                if run["settings"].get("target") == "waist"
                else ""
            )
            + f"Lowest {describe(min(valid, key=lambda r: r['speed_px_s']))}. "
            f"Highest {describe(max(valid, key=lambda r: r['speed_px_s']))}. "
            f"Sample mean {mean(speeds):.2f} px/s. Standard deviation {pstdev(speeds):.2f} px/s. "
            f"{len(valid)}/{len(rows)} samples usable. Gaps excluded. "
            f"{quality}Signed motion in the image only. Physical swimming speed and force are unknown."
        )

    tools = [clip_info, tracking_quality, speed_summary]
    if folder is not None:
        from .pose import latest, overview, simulation, frame_report, repair_report

        obj = latest(folder)
        if obj:

            @tool
            def pose_summary() -> str:
                """Get 3D knee and elbow angle statistics and tracking warnings."""
                return overview(obj)

            @tool
            def pose_at_frame(frame: int = 0) -> str:
                """Read estimated left/right knee and elbow flexion in degrees at a zero-based video frame."""
                return frame_report(folder, obj, clip["fps"], frame)

            @tool
            def simulation_summary() -> str:
                """Read 3D cycle timing, SWUM simulated velocity and net fluid force."""
                return simulation(obj)

            tools.extend([pose_summary, pose_at_frame, simulation_summary])
            if "repairs" in obj.get("pose3d", {}):

                @tool
                def joint_repairs(frame: int = -1, joint: str = "") -> str:
                    """Look up outliers, interpolation and unsupported joints. Use -1 for clip counts, or a zero-based frame. Optional joint e.g. left knee."""
                    return repair_report(folder, obj, frame, joint)

                tools.append(joint_repairs)
    return tools
