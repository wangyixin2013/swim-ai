"""Per-clip history and automatic tracking. One worker keeps CPU use bounded."""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import HTTPException
from fastapi.responses import FileResponse
from physics import swum
from agent.pose import direct

from vision.automatic import scan
from vision.speed_gaps import fill_waist_speeds

from .chat import Ask

log = logging.getLogger("swimai.conversations")
PAIR = re.compile(
    r"(?<![\d.\-])(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\s*(?:to|through|until|and|[-–—])\s*(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?(?![\d.])",
    re.IGNORECASE,
)
AT = re.compile(r"\bat\s+(\d+(?:\.\d+)?)\s*(?:s(?:ec(?:ond)?s?)?)?\b", re.IGNORECASE)


def load(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    tmp.replace(path)


def target_request(text, current):
    """Resolve explicit tracker requests before invoking the language model."""
    if re.search(r"\b(?:don't|do not|stop|never|without)\b", text, re.IGNORECASE):
        return None
    if re.search(r"\b(?:waist|hips?|pelvis|vitpose)\b", text, re.IGNORECASE):
        target = "waist"
    elif re.search(r"\bcontrast\b", text, re.IGNORECASE):
        target = "contrast"
    else:
        return None
    command = re.search(
        r"\b(?:re-?)?(?:track|analy[sz]e|run|scan|switch|use|try|measure|calculate)\b",
        text,
        re.IGNORECASE,
    )
    if command or (
        current != target
        and re.search(
            r"\b(?:speed|fast|velocity|motion|tracking)\b", text, re.IGNORECASE
        )
    ):
        return target
    return None


def last_result(messages):
    return next(
        (m for m in reversed(messages) if m.get("kind") in ("analysis", "notice")),
        {},
    )


def at_time(run, time):
    rows = run["samples"] if run else []
    if not rows or not rows[0]["seconds"] <= time <= run["settings"]["end"]:
        return "That time is outside my latest results. Ask me to analyze an interval containing it."
    row = min(rows, key=lambda s: abs(s["seconds"] - time))
    if row["speed_px_s"] is None:
        return "Tracking was unavailable at that point. I left a gap."
    if row.get("speed_source") == "linear":
        return f"At {row['seconds']:.2f} s, the interpolated waist speed was {row['speed_px_s']:.2f} px/s."
    point = (
        "hip midpoint" if run["settings"].get("target") == "waist" else "contrast point"
    )
    return f"At {row['seconds']:.2f} s, the estimated {point} speed was {row['speed_px_s']:.2f} px/s."


def report(run):
    valid = [r for r in run["samples"] if r["speed_px_s"] is not None]
    low = min(valid, key=lambda s: s["speed_px_s"])
    high = max(valid, key=lambda s: s["speed_px_s"])
    mode = run["settings"]["camera"]
    note = {
        "screen": "I could not verify camera movement. This shows screen motion only.",
        "moving": "I estimated camera movement from background features.",
        "fixed": "I treated the camera as stationary.",
    }[mode]
    waist = run["settings"].get("target") == "waist"
    label = (
        "Waist speed (estimated from the midpoint of both hips)"
        if waist
        else "The contrast point's speed"
    )
    detail = ""
    if waist and "pose_device" in run:
        detail = (
            f"ViTPose ({run['pose_device']}) processed {run['pose_calls']} frames. "
            f"{run['pose_detections']} hip positions passed the checks. "
            f"Frames interpolated after sudden jumps: {run.get('interpolated_frames', 0)}. "
            f"{run['usable']} frames had usable speed estimates. "
        )
    if info := run.get("speed_cleanup"):
        detail += (
            f"Linear interpolation filled {info['filled']} missing speed samples. "
            f"{info['unfilled']} remain missing. "
        )
    return (
        f"{detail}{label} ranged from {low['speed_px_s']:.1f} px/s at {low['seconds']:.2f} s "
        f"to {high['speed_px_s']:.1f} px/s at {high['seconds']:.2f} s. {note} "
        "Check that the marker stays on the swimmer."
    )


def request_range(text, duration):
    pair = PAIR.search(text)
    if pair and re.search(
        r"\b(?:analy[sz]e|scan|check|track|rerun|from|between|during|show|speed|seconds?)\b|\d\s*s\b",
        text,
        re.IGNORECASE,
    ):
        return tuple(float(s) for s in pair.groups())
    relative = re.search(r"\b(first|last)\s+(\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE)
    if relative:
        n = float(relative[2])
        return (0, n) if relative[1].lower() == "first" else (duration - n, duration)
    if re.fullmatch(
        r"(?i)(?:please )?(?:re-?)?(?:analy[sz]e|scan|track|run)(?: the)?(?: whole| full)?(?: video| clip)?(?: again)?[.!? ]*",
        text.strip(),
    ):
        return (0, duration)


def install_conversations(app, require, directory, ask):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swim")
    mutex = RLock()
    pending = {}
    chatting = set()

    @contextmanager
    def safe_delete(key):
        with mutex:
            if key in pending or key in chatting:
                raise HTTPException(
                    409,
                    "Wait for the current analysis or reply before deleting this clip.",
                )
            yield

    def history(folder):
        return load(folder / "conversation.json", [])

    def append(folder, *messages):
        write(folder / "conversation.json", history(folder) + list(messages))

    def run_swum(key, clip, folder, start, end):
        def progress(n):
            with mutex:
                pending[key] = {"state": "running", "progress": n, "target": "swum"}

        try:
            progress(0)
            source = folder / ("source" + Path(clip["name"]).suffix.lower())
            obj = swum.run(folder, source, clip, start, end, progress)
            msg = f"{obj['frames']} frames · ViTPose {obj['device']}. "
            if obj["cached"]:
                msg += "Reused saved joints. "
            if pose := obj.get("pose3d"):
                cleaned = pose["repairs"]
                msg += f"3D direct IK. Flagged {cleaned['outliers']} suspect 2D detections. Interpolated {cleaned['interpolated']} joint samples including low-confidence gaps. {cleaned['unsupported']} remain unsupported. Review {pose['review']}/{pose['frames']} frames. "
            if "fit" in obj:
                fit = obj["fit"]
                msg += f"Selected {fit['start']:.2f}–{fit['end']:.2f} s. {60 / fit['period']:.1f} cycles/min. "
            if "result" in obj:
                msg += f"Simulated mean forward speed in the final cycle was {obj['result']['mean']:.2f} m/s. "
            msg += obj.get("result", {}).get("caution", "")
            msg += obj.get("warning", "")
            entry = {
                "role": "assistant",
                "kind": "swum",
                "swum": obj,
                "text": msg.strip(),
            }
        except ValueError as exc:
            entry = {"role": "assistant", "text": str(exc)}
        except Exception:
            log.exception("SWUM job failed")
            entry = {
                "role": "assistant",
                "text": "SWUM analysis failed. Check the SwimAI terminal for details.",
            }
        entry["target"] = "swum"
        with mutex:
            try:
                append(folder, entry)
            finally:
                pending.pop(key, None)

    @app.get("/api/videos/{key}/swum/{job_id}/{filename}")
    def swum_file(key: str, job_id: str, filename: str):
        folder = directory / require(key)["id"]
        if not re.fullmatch("[0-9a-f]{32}", job_id) or filename not in (
            "project.zip",
            "pose3d.json",
            "joints3d.csv",
            "angles3d.csv",
            "repairs.csv",
            "raw_lifter.csv",
            "cycles.csv",
            "rotation_check.csv",
            "smpl.csv",
            "smpl_euler.txt",
            "pose17.csv",
            "skeleton.json",
        ):
            raise HTTPException(404, "No such file.")
        if not any(m.get("swum", {}).get("key") == job_id for m in history(folder)):
            raise HTTPException(404, "No such project.")
        path = folder / ("swum-" + job_id) / filename
        if not path.is_file():
            raise HTTPException(404, "File unavailable.")
        if filename in ("skeleton.json", "pose3d.json"):
            return FileResponse(path, media_type="application/json")
        return FileResponse(path, filename="swum-" + job_id[:8] + "-" + filename)

    def run_job(key, clip, folder, start, end, target, question):
        def progress(n):
            with mutex:
                pending[key] = {"progress": n, "state": "running", "target": target}

        try:
            progress(0)
            source = folder / ("source" + Path(clip["name"]).suffix.lower())
            run = scan(source, clip, start, end, progress, target)
            name = uuid4().hex
            write(folder / (name + ".json"), run)
            summary = report(run)
            at = AT.search(question or "")
            if at and re.search(r"speed|fast|velocity", question, re.IGNORECASE):
                summary += " " + at_time(run, float(at[1]))
            entry = {
                "role": "assistant",
                "kind": "analysis",
                "run": name,
                "text": summary,
            }
        except ValueError as exc:
            entry = {"role": "assistant", "kind": "notice", "text": str(exc)}
        except Exception:
            log.exception("Analysis failed")
            entry = {
                "role": "assistant",
                "kind": "notice",
                "text": "I couldn't process this recording. You can still ask about its details or retry a shorter interval.",
            }
        entry["target"] = target
        with mutex:
            try:
                append(folder, entry)
            finally:
                pending.pop(key, None)

    def start_job(key, clip, folder, start, end, question=None, target="contrast"):
        if not 0 <= start < end <= clip["duration"] + 0.0001:
            raise HTTPException(
                422,
                f"Use a start and end between 0 and {clip['duration']:.2f} seconds.",
            )
        if question:
            append(folder, {"role": "user", "text": question})
        pending[key] = {"state": "queued", "progress": 0, "target": target}
        pool.submit(run_job, key, clip, folder, start, end, target, question)

    def view(key, folder):
        return {
            "messages": history(folder),
            "job": pending.get(key),
            "replying": key in chatting,
        }

    @app.get("/api/videos/{key}/thread")
    def thread(key: str):
        with mutex:
            folder = directory / require(key)["id"]
            return view(key, folder)

    @app.post("/api/videos/{key}/open")
    def open_chat(key: str, again: bool = False, motion: bool = False):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if (
                key not in pending
                and key not in chatting
                and (again or not history(folder))
            ):
                if motion:
                    start_job(
                        key,
                        clip,
                        folder,
                        0,
                        clip["duration"],
                        target=last_result(history(folder)).get("target", "contrast"),
                    )
                else:
                    pending[key] = {"state": "queued", "progress": 0, "target": "swum"}
                    pool.submit(run_swum, key, clip, folder, 0, clip["duration"])
            return view(key, folder)

    @app.get("/api/videos/{key}/runs/{run_id}")
    def playback(key: str, run_id: str):
        folder = directory / require(key)["id"]
        if not any(item.get("run") == run_id for item in history(folder)):
            raise HTTPException(404, "No such analysis.")
        data = load(folder / (run_id + ".json"))
        if not data:
            raise HTTPException(404, "Result unavailable.")
        return data

    @app.post("/api/videos/{key}/message")
    def message(key: str, body: Ask):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if key in pending or key in chatting:
                raise HTTPException(409, "Please wait for the current reply.")
            text = body.question
            messages = history(folder)
            fact = direct(text, folder, clip["fps"])
            if fact:
                name, answer = fact
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "text": answer,
                        "source": "3D analysis",
                        "evidence": [{"name": name, "result": answer}],
                    },
                )
                return view(key, folder)
            command = re.match(
                r"^(?:please )?(?:(?:run|analy[sz]e|rerun) (?:swum|3d|breaststroke)\b|swum(?: breaststroke)?(?:$| from )|(?:re-?)?analy[sz]e\b(?!.*\b(?:waist|hips?|contrast|motion|speed|vitpose)\b))",
                text,
                re.I,
            )
            if command and not re.search(
                r"\b(?:don't|do not|never|without)\b", text, re.I
            ):
                interval = request_range(text, clip["duration"]) or (
                    0,
                    clip["duration"],
                )
                start, end = interval
                if not 0 <= start < end <= clip["duration"] + 0.0001:
                    raise HTTPException(422, "Choose an interval inside this video.")
                append(folder, {"role": "user", "text": text})
                pending[key] = {"state": "queued", "progress": 0, "target": "swum"}
                pool.submit(run_swum, key, clip, folder, start, end)
                return view(key, folder)
            latest = last_result(messages)
            if re.fullmatch(
                r"interpolate(?: (?:waist )?speed(?:s)?| gaps)?[.!]?",
                text.strip(),
                re.IGNORECASE,
            ):
                previous = next(
                    (
                        m
                        for m in reversed(messages)
                        if m.get("target") == "waist" and m.get("run")
                    ),
                    None,
                )
                if not previous:
                    raise HTTPException(
                        422, "Use Track waist first. No saved waist analysis was found."
                    )
                run = load(folder / (previous["run"] + ".json"))
                if not run:
                    raise HTTPException(404, "The saved waist analysis is missing.")
                if "speed_cleanup" in run:
                    raise HTTPException(
                        422,
                        "The latest waist analysis already includes linear interpolation.",
                    )
                try:
                    fill_waist_speeds(run)
                except ValueError as exc:
                    raise HTTPException(422, str(exc)) from exc
                name = uuid4().hex
                write(folder / (name + ".json"), run)
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "kind": "analysis",
                        "target": "waist",
                        "run": name,
                        "text": "Updated the last saved waist analysis without rerunning ViTPose. "
                        + report(run),
                    },
                )
                return view(key, folder)
            current = latest.get("target", "contrast")
            requested = target_request(text, current if latest.get("run") else None)
            interval = request_range(text, clip["duration"])
            if interval or requested:
                interval = interval or (0, clip["duration"])
                start_job(
                    key,
                    clip,
                    folder,
                    *interval,
                    question=text,
                    target=requested or current,
                )
                return view(key, folder)
            chatting.add(key)
        try:
            run = (
                load(folder / (latest["run"] + ".json"))
                if latest and latest.get("run")
                else None
            )
            at = AT.search(text)
            evidence = []
            if (
                at
                and not re.search(r"swum|simulat|3d", text, re.I)
                and re.search(
                    r"speed|fast|slow|velocity|moving|motion", text, re.IGNORECASE
                )
            ):
                reply = at_time(run, float(at[1]))
                source = "measurements"
            else:
                previous = [
                    {"role": m["role"], "content": m["text"][:350]}
                    for m in messages[-6:]
                ]
                if previous and previous[0]["role"] == "assistant":
                    previous.insert(
                        0,
                        {
                            "role": "user",
                            "content": "Review the analysis of this clip.",
                        },
                    )
                try:
                    result = ask(key, body, previous, run)
                except HTTPException as exc:
                    if exc.status_code != 503:
                        raise
                    try:
                        from agent.agent import check_tools
                        from agent.tools import make_tools
                    except ImportError:
                        result = {
                            "source": "tools",
                            "answer": str(exc.detail),
                            "evidence": [],
                        }
                    else:
                        values = check_tools(make_tools(clip, run, folder))
                        result = {
                            "source": "tools",
                            "answer": str(exc.detail)
                            + " Direct results are available below.",
                            "evidence": values,
                        }
                reply = result["answer"]
                evidence = result["evidence"]
                source = result["source"]
            with mutex:
                append(
                    folder,
                    {"role": "user", "text": text},
                    {
                        "role": "assistant",
                        "text": reply,
                        "evidence": evidence,
                        "source": source,
                    },
                )
        finally:
            with mutex:
                chatting.discard(key)
        with mutex:
            return view(key, folder)

    return safe_delete
