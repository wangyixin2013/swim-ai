"""Read the latest run for this clip only, without giving the LLM filesystem access."""

import json
import re
from math import isfinite


def latest(folder):
    journal = folder / "conversation.json"
    if not journal.exists():
        return None
    messages = json.loads(journal.read_text(encoding="utf-8"))
    for message in reversed(messages):
        if message.get("target") == "swum" or message.get("kind") == "swum":
            obj = message.get("swum") or {}
            if obj.get("pipeline") not in (
                "swimxyz-3d-v1",
                "swimxyz-ik-v2",
                "direct-ik-v3",
            ):
                return None
            return obj
    return None


def overview(obj):
    if not obj or "pose3d" not in obj:
        return "No 3D results available. Click Analyze 3D."
    a = obj["pose3d"]
    text = f"ViTPose → SwimXYZ lifter → SMPL. {a['review']}/{a['frames']} frames flagged for review, including {a['flips']} sudden torso flips. Estimated 3D flexion, 0° straight. "
    if "repairs" in a:
        text = text.replace("lifter → SMPL", "lifter → IK → SMPL").replace(
            "sudden torso flips", "raw lifter flips"
        )
    if obj.get("pipeline") == "direct-ik-v3":
        text = text.replace("IK → SMPL", "constrained IK")
    for name, s in a["joints"].items():
        text += f"{name.replace('_', ' ')} median {s['median']:.1f}°, peak {s['peak']:.1f}° at frame {s['frame']} ({s['count']} usable). "
    return text + "Flagged or low-visibility samples excluded. Depth is uncertain."


def simulation(obj):
    if not obj or "fit" not in obj:
        return "No fitted 3D cycle. " + (
            (obj or {}).get("warning") or "Click Analyze 3D."
        )
    f = obj["fit"]
    text = f"Selected {f['start']:.3f}–{f['end']:.3f} s, {f['period']:.3f} s per cycle ({60 / f['period']:.1f} cycles/min, {f['period_method']}). {f['review_count']} frames flagged. "
    if not obj.get("result"):
        return text + "No completed SWUM simulation. " + obj.get("warning", "")
    r = obj["result"]
    return (
        text
        + f"Experimental SWUM final cycle. Mean simulated forward velocity {r['mean']:.3f} m/s, range {min(r['velocity']):.3f} to {max(r['velocity']):.3f} m/s. Simulated net forward fluid force {min(r['net_force']):.1f} to {max(r['net_force']):.1f} N. Net force includes drag. No measured speed or thrust. "
        + f["assumptions"]
        + " "
        + r.get("caution", "")
    )


def frame_report(folder, obj, fps, frame):
    if not obj or "pose3d" not in obj:
        return "No 3D results available. Click Analyze 3D."
    if not isinstance(frame, int) or not 0 <= frame < obj["frames"]:
        return f"Use frame 0 through {obj['frames'] - 1}."
    key = obj["key"]
    if not re.fullmatch("[a-f0-9]{32}", key):
        return "Invalid pose run."
    path = folder / ("swum-" + key) / "pose3d.json"
    if not path.is_file():
        return "Pose data missing. Click Analyze 3D."
    view = json.loads(path.read_text(encoding="utf-8"))
    angles = view["angles"][frame]
    values = [
        f"{name} {a:.1f}°"
        + ("" if ok else " (estimated from incomplete or repaired inputs)")
        for name, a, ok in zip(
            ("left knee", "right knee", "left elbow", "right elbow"),
            angles,
            view["visible"][frame],
            strict=True,
        )
    ]
    note = (
        " Flagged for review. The pose may be wrong." if view["review"][frame] else ""
    )
    return (
        f"Frame {frame} at {frame / fps:.3f} s. Estimated 3D flexion (0° straight) — "
        + ", ".join(values)
        + f". Knee difference {abs(angles[0] - angles[1]):.1f}°."
        + note
    )


def repair_report(folder, obj, frame=-1, joint=""):
    summary = (obj or {}).get("pose3d", {}).get("repairs")
    if not summary:
        return "No joint repair log for this run. Click Analyze 3D."
    if frame == -1:
        if joint:
            name = joint.lower().strip().replace(" ", "_")
            counts = summary["by_joint"].get(name)
            if not counts:
                return "Specify a single joint, for example left knee."
            a, b, c = counts
            return f"{joint} across the clip. {a} suspect 2D samples, {b} linear fills including low scores, {c} unsupported."
        return (
            f"All 17 joints. {summary['outliers']} likely 2D outliers. {summary['interpolated']} interpolated 2D samples including low scores. {summary['unsupported']} unsupported. "
            f"Depth priors interpolated for {summary['depth_interpolated']} samples and omitted for {summary['depth_missing']}. IK uses assumed lengths."
        )
    if not 0 <= frame < obj["frames"]:
        return f"Use frame 0 through {obj['frames'] - 1}."
    key = obj["key"]
    if not re.fullmatch("[a-f0-9]{32}", key):
        return "Invalid run."
    path = folder / ("swum-" + key) / "repairs.json"
    if not path.is_file():
        return "Repair log unavailable."
    data = json.loads(path.read_text(encoding="utf-8"))

    def names(field):
        return (
            ", ".join(data["names"][j].replace("_", " ") for j in data[field][frame])
            or "none"
        )

    issue = " The raw lifter flipped or collapsed." if data["collapse"][frame] else ""
    return (
        f"Frame {frame}. Suspect 2D detections — {names('outliers')}. Linear fills — {names('interpolated')}. Unsupported — {names('unsupported')}."
        f"{issue} Depth priors interpolated for {len(data['depth_interpolated'][frame])}/17 joints. No usable depth prior for {names('depth_missing')}."
    )


def direct(question, folder, fps):
    match = re.search(r"\bframe\s*#?\s*(\d{1,9})\b", question, re.I)
    at = re.search(
        r"\bat\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", question, re.I
    )
    if re.search(
        r"\b(?:repair(?:ed|s)?|interpolat(?:e|ed|ion)|outliers?|removed|flagged|cleaned|rejected)\b",
        question,
        re.I,
    ) and not re.search(r"\b(?:speed|gaps?|velocity)\b", question, re.I):
        joint = re.search(
            r"\b(?:nose|(?:left|right)[ _](?:knee|elbow|shoulder|hip|ankle|wrist|eye|ear))\b",
            question,
            re.I,
        )
        when = (
            int(match[1])
            if match
            else round(float(at[1]) * fps)
            if at and isfinite(float(at[1]) * fps)
            else -1
        )
        return "joint_repairs", repair_report(
            folder, latest(folder), when, joint[0] if joint else ""
        )
    pose = re.search(r"\b(?:knees?|elbows?|flexion|angles?|pose|3d)\b", question, re.I)
    if (match and (pose or question.lower().startswith("frame"))) or (at and pose):
        frame = (
            int(match[1])
            if match
            else round(float(at[1]) * fps)
            if isfinite(float(at[1]) * fps)
            else -1
        )
        return "pose_at_frame", frame_report(folder, latest(folder), fps, frame)
    if re.fullmatch(
        r"(?:what(?:'s| is) (?:my |the )?)?(?:stroke rate|cycle time|simulation summary|swum summary|simulated speed)[?!. ]*",
        question,
        re.I,
    ):
        return "simulation_summary", simulation(latest(folder))
    if re.fullmatch(
        r"(?:3D pose summary|knee angles|3D tracking quality)[?!. ]*", question, re.I
    ):
        return "pose_summary", overview(latest(folder))
    return None
