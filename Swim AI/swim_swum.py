r"""SwimAI 0.9 | SWUM breaststroke pilot for the 0.7 or 0.8 web app.
Stop SwimAI. Save this Python file next to start.bat. Run python swim_swum.py,
then .\start.bat. Open a short single-swimmer side view and choose SWUM · Breaststroke.
The first installation needs about 15 MB from the official www.swum.org website.
For offline installation place swumsuit8_4_0.zip and breast3.zip beside start.bat.
The Windows solver runs only when explicitly requested in a clip's chat.
No changes to PyTorch, your saved videos, your chats or your Python environment.
Read physics/SWUM.md for assumptions and limitations. Backups are in .swum-backup-*.
"""
from pathlib import Path
from base64 import b64decode
from hashlib import sha256
from tempfile import TemporaryDirectory, mkdtemp
import shutil
import sys
import zlib


import io
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile


def assets(root):
    packages = {
        "swumsuit8_4_0.zip":("Swumsuit/Engine/", ["SWUM_ENGINE_WINDOWS.EXE"]),
        "breast3.zip":("breast/", ["body_geometry.dat","joint_motion.dat","analysis_settings.dat"]),
    }
    expected = {'SWUM_ENGINE_WINDOWS.EXE': '5dbf969aa2f5bf0e3611f76ccc4faa3da437807c7e98a0e68f8cf7dc57ff8429', 'joint_motion.dat': 'cff5291a4a6469f23b0e87bbbe0610c599c77e3633649861e136872097f04449', 'analysis_settings.dat': 'e3a822149ea12b19c038992b9c1ae23f98076e6b377a31fb7dfd05484915dcb8', 'body_geometry.dat': '4526c4bb9405f6c936280e20c164c6fde214cac62066afa7003dc9ba46cb3d53'}
    folder=root/"models"/"swum-8.4"
    if folder.resolve()!=folder:
        raise ValueError("Unexpected models directory.")
    additions={}
    for archive,(prefix,names) in packages.items():
        missing=[]
        for name in names:
            dest=folder/name
            if dest.is_symlink() or (dest.exists() and digest(dest.read_bytes())!=expected[name]):
                raise ValueError("Unrecognized SWUM file. Nothing replaced: "+str(dest))
            if not dest.exists():
                missing.append(name)
        if not missing:
            continue
        local=root/archive
        if local.is_file():
            data=local.read_bytes()
        else:
            url="https://www.swum.org/swumsuit/"+archive
            print("Downloading",url,flush=True)
            try:
                with urlopen(Request(url,headers={"User-Agent":"SwimAI/0.9"}),timeout=60) as src:
                    data=src.read(24*1024*1024)
            except OSError as error:
                raise ValueError(f"Download failed. Save {url} beside start.bat and retry. {error}") from error
        with ZipFile(io.BytesIO(data)) as z:
            for name in missing:
                member=z.getinfo(prefix+name)
                if member.file_size>4*1024*1024:
                    raise ValueError("Unexpected file size for "+name)
                raw=z.read(member)
                if digest(raw)!=expected[name]:
                    raise ValueError("SWUM release mismatch for "+name+". Nothing installed.")
                additions[(folder/name).relative_to(root).as_posix()]=(None,raw)
    return additions


def project():
    for root in (Path(__file__).resolve().parent, Path.cwd()):
        if all((root / name).is_file() for name in
               ("start.bat", "backend/main.py", "frontend/src/main.tsx",
                "vision/strokelab/tracking.py", "database/store.py")):
            return root.resolve()
    raise ValueError("Put this script beside the original start.bat, then try again.")


def digest(data):
    return sha256(data).hexdigest()


def update():
    root = project()
    print("Project:", root)
    if not (root / "backend" / "chat.py").is_file():
        raise ValueError("Use the Swim AI app folder with the working LangChain integration.")
    if not (root / "backend" / "conversations.py").is_file():
        raise ValueError("This update requires the SwimAI video chat version.")
    if not (root / "vision" / "waist.py").is_file():
        raise ValueError("This update requires the SwimAI per-frame waist tracker with jump repair.")
    changes = {}
    for name, item in PATCH.items():
        path = root / name
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError("Unexpected path: " + name)
        old = path.read_bytes() if path.is_file() else None
        if old is not None:
            if digest(old) == item["new"] or digest(old.replace(b"\r\n",b"\n"))==item["new"]:
                continue
            if digest(old.replace(b"\r\n", b"\n")) not in item["old"]:
                raise ValueError("Local changes detected in " + name + ". No files changed.")
        if "source" in item:
            new = item["source"].encode("utf-8")
        else:
            new = zlib.decompress(b64decode(item["asset"]))
        if digest(new) != item["new"]:
            raise ValueError("Incompatible app files. No files changed: " + name)
        changes[name] = (old, new)

    changes.update(assets(root))
    if not changes:
        print("SWUM integration is already installed. Run .\\start.bat")
        return
    with TemporaryDirectory(prefix=".swum-stage-", dir=root) as tmp:
        stage = Path(tmp)
        backup = Path(mkdtemp(prefix=".swum-backup-", dir=root))
        print("Backup:", backup)
        for name, (old, new) in changes.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(new)
            if old is not None:
                saved = backup / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / name, saved)
        (backup / "added.txt").write_text("\n".join(n for n,(old,_) in changes.items() if old is None), encoding="utf-8")
        applied = []
        try:
            for name, (old, new) in changes.items():
                path = root / name
                if (path.read_bytes() if path.exists() else None) != old:
                    raise ValueError("File changed during setup: " + name)
                path.parent.mkdir(parents=True, exist_ok=True)
                (stage / name).replace(path)
                applied.append(name)
                if path.read_bytes() != new:
                    raise OSError("Could not verify " + name)
        except BaseException:
            for name in reversed(applied):
                path = root / name
                if changes[name][0] is None:
                    path.unlink(missing_ok=True)
                else:
                    shutil.copy2(backup / name, path)
            raise
    print("SWUM integration installed. Run .\\start.bat and open a saved clip.")


PATCH = {}
PATCH['backend/conversations.py'] = {
    'old': ['56cd82502fb2042b3ad855b7acd0233bb4efcfcfde67f8c65bfe8eb73a3cde2e', '7f98ae5b375e4758aa39818abd87afd7671d889aa54f59edfd61e59b589eb426'],
    'new': '65e535a8457d04d6055c2ae3b5d463118a79c77d5d7d42b4bdf0aae3d782814a',
    'source': r'''"""Per-clip history and automatic tracking. One worker keeps CPU use bounded."""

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
            if "fit" in obj:
                fit = obj["fit"]
                joints = " and ".join(a["joint"] for a in fit["adapted"])
                msg += f"Selected {fit['start']:.2f}–{fit['end']:.2f} s. Adjusted {joints} flexion and cycle duration. "
            if "result" in obj:
                msg += f"Simulated mean forward speed in the final cycle was {obj['result']['mean']:.2f} m/s. "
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
            "pose17.csv",
            "skeleton.json",
        ):
            raise HTTPException(404, "No such file.")
        if not any(m.get("swum", {}).get("key") == job_id for m in history(folder)):
            raise HTTPException(404, "No such project.")
        path = folder / ("swum-" + job_id) / filename
        if not path.is_file():
            raise HTTPException(404, "File unavailable.")
        if filename == "skeleton.json":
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
    def open_chat(key: str, again: bool = False):
        with mutex:
            clip = require(key)
            folder = directory / clip["id"]
            if (
                key not in pending
                and key not in chatting
                and (again or not history(folder))
            ):
                start_job(
                    key,
                    clip,
                    folder,
                    0,
                    clip["duration"],
                    target=last_result(history(folder)).get("target", "contrast"),
                )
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
            if re.match(r"^(?:run |analy[sz]e )?swum\b", text, re.IGNORECASE):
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
            if at and re.search(
                r"speed|fast|slow|velocity|moving|motion", text, re.IGNORECASE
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
                        values = check_tools(make_tools(clip, run))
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
''',
}
PATCH['vision/waist.py'] = {
    'old': ['7ccf1b2e2f03f6823e529d82fc35c6b1c5c8a76402d00377b68d4eddaeb1f058'],
    'new': '24fc84f6c1922e056f60671d674c838add537571bd8a79c7ddfa1944ab5a80b5',
    'source': r'''"""One swimmer per shot. One independent SwimXYZ ViTPose-L prediction per decoded frame."""

import json
import logging
import os
import subprocess
import sys
from contextlib import redirect_stdout, suppress
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIGEST = "d0439a65a0d994381795b4a356793c35432d1d3afb1eb825487531f76bc470ab"


def model_path():
    override = os.getenv("SWIMAI_VITPOSE")
    candidates = (
        [Path(override)]
        if override
        else [
            ROOT / "models" / "swim.onnx",
            ROOT.parent / "vit_test" / "swim.onnx",
            ROOT / "vit_test" / "swim.onnx",
            ROOT / "swim.onnx",
        ]
    )
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError(
        "Waist tracking needs swim.onnx. Run python swim_jump_fix.py in the app folder and restart SwimAI."
    )


@lru_cache(maxsize=1)
def session(path, require_cuda=False):
    if require_cuda:
        # Reuse CUDA libraries from an existing GPU environment, if installed.
        with suppress(ImportError, OSError):
            import torch  # noqa: F401
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError(
            "ONNX Runtime is missing. Run python swim_jump_fix.py and restart SwimAI."
        ) from exc
    providers = ["CPUExecutionProvider"]
    if (
        "CUDAExecutionProvider" in ort.get_available_providers()
        and os.getenv("SWIMAI_POSE_DEVICE", "auto").lower() != "cpu"
    ):
        if hasattr(ort, "preload_dlls"):
            with suppress(Exception):
                ort.preload_dlls()
        providers.insert(0, "CUDAExecutionProvider")
    if require_cuda and len(providers) == 1:
        raise ValueError("CUDA provider unavailable.")
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != DIGEST:
        raise ValueError(
            "The selected swim.onnx does not match the SwimXYZ ViTPose-L model."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    try:
        net = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        if require_cuda and "CUDAExecutionProvider" not in net.get_providers():
            raise ValueError("CUDA provider failed to start.")
        return net
    except Exception as exc:
        raise ValueError(
            "ViTPose failed to load. Check available memory and the ONNX Runtime installation."
        ) from exc


def detect(image, net):
    h, w = image.shape[:2]
    scale = min(192 / w, 256 / h)
    offset = np.array([96 - w * scale / 2, 128 - h * scale / 2])
    mat = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
    crop = cv2.warpAffine(image, mat, (192, 256))
    rgb = crop[:, :, ::-1].astype(np.float32) / 255
    norm = (rgb - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    tensor = norm.transpose(2, 0, 1)[None].astype(np.float32)
    heat = net.run(None, {net.get_inputs()[0].name: tensor})[0][0]
    pts = []
    for i in range(17):
        a = heat[i]
        y, x = np.unravel_index(a.argmax(), a.shape)
        xy = np.float64([x, y])
        if 0 < x < a.shape[1] - 1 and 0 < y < a.shape[0] - 1:
            xy += 0.25 * np.sign([a[y, x + 1] - a[y, x - 1], a[y + 1, x] - a[y - 1, x]])
        pts.append([*((4 * xy - offset) / scale), a[y, x]])
    return np.array(pts)


def midpoint(pts, w, h):
    """Both hips and at least one shoulder must support a plausible torso."""
    hips = pts[:2, :2]
    shoulders = pts[2:][pts[2:, 2] >= 0.30, :2]
    if not np.isfinite(pts).all() or min(pts[:2, 2]) < 0.40 or not len(shoulders):
        return None
    if (hips < 0).any() or (hips >= [w, h]).any():
        return None
    center = hips.mean(axis=0)
    length = np.linalg.norm(shoulders.mean(axis=0) - center)
    if (
        not 0.035 * max(w, h) <= length <= 0.60 * max(w, h)
        or np.linalg.norm(hips[0] - hips[1]) > 1.2 * length
    ):
        return None
    return center, float(length)


def gpu_python():
    if os.getenv("SWIMAI_POSE_DEVICE", "auto").lower() == "cpu":
        return None
    override = os.getenv("SWIMAI_GPU_PYTHON")
    if override:
        return Path(override)
    choice = ROOT / ".venv" / "swimai-gpu-python.txt"
    if choice.is_file():
        exe = Path(choice.read_text(encoding="utf-8").strip())
        if exe.is_absolute() and exe.is_file():
            return exe
    # The earlier SwimAI three-model test created this environment on Windows.
    for base in (ROOT.parent, ROOT):
        exe = base / "vit_test" / ".gpuenv" / "Scripts" / "python.exe"
        if exe.is_file():
            return exe
    return None


class GPUWorker:
    """Keep the existing GPU runtime isolated from the FastAPI environment."""

    def __init__(self, python, path):
        self.proc = subprocess.Popen(
            [str(python), "-I", str(Path(__file__).resolve()), str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            if self.proc.stdout.readline().strip() != b"CUDA":
                raise OSError("Could not initialize CUDA")
        except BaseException:
            self.close()
            raise

    def pose(self, image):
        pipe = self.proc.stdin
        h, w = image.shape[:2]
        pipe.write(f"{h} {w}\n".encode("ascii"))
        pipe.write(image.tobytes())
        pipe.flush()
        pts = np.array(json.loads(self.proc.stdout.readline()), dtype=np.float64)
        if pts.shape != (17, 3):
            raise ValueError("Unexpected GPU result")
        return pts

    def close(self):
        with suppress(OSError):
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()


def serve(path):
    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        net = session(path, True)
        output.write(b"CUDA\n")
        output.flush()
        source = sys.stdin.buffer
        while header := source.readline():
            h, w = map(int, header.split())
            frame = np.frombuffer(source.read(h * w * 3), dtype=np.uint8).reshape(
                h, w, 3
            )
            pts = detect(frame, net)
            output.write(json.dumps(pts.tolist()).encode("ascii") + b"\n")
            output.flush()


class HipTracker:
    def __init__(self):
        self.calls = 0
        self.detections = 0
        self.worker = None
        self.net = None
        self.provider = "CPU"
        self.samples = []

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def predict(self, image):
        if self.calls == 0:
            python = gpu_python()
            if python:
                try:
                    self.worker = GPUWorker(python, model_path())
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning(
                        "ViTPose GPU worker unavailable. Using the app runtime."
                    )
        if self.worker is not None:
            try:
                pts = self.worker.pose(image)
                self.provider = "CUDA"
                return pts
            except (OSError, ValueError):
                self.close()
                logging.getLogger(__name__).warning(
                    "GPU worker failed. Retrying this frame in the app runtime."
                )
        if self.net is None:
            self.net = session(model_path())
            local = (
                "CUDA" if "CUDAExecutionProvider" in self.net.get_providers() else "CPU"
            )
            self.provider = (
                local if not self.calls or self.provider == local else "CUDA then CPU"
            )
        return detect(image, self.net)

    def update(self, image):
        pts = self.predict(image)
        if len(pts) == 17:
            pts = pts[[11, 12, 5, 6]]
        self.calls += 1
        h, w = image.shape[:2]
        info = {"point_source": None}
        self.samples.append(info)
        for name, pt in zip(
            ("left_hip", "right_hip", "left_shoulder", "right_shoulder"),
            pts,
            strict=True,
        ):
            info[name + "_score"] = (
                round(float(pt[2]), 5) if np.isfinite(pt[2]) else None
            )
        result = midpoint(pts, w, h)
        if result is None:
            if not np.isfinite(pts).all():
                info["pose_rejection"] = "invalid output"
            elif min(pts[:2, 2]) < 0.4:
                info["pose_rejection"] = "hip score"
            elif max(pts[2:, 2]) < 0.3:
                info["pose_rejection"] = "shoulder scores"
            else:
                info["pose_rejection"] = "geometry"
            return None
        self.detections += 1
        info["point_source"] = "pose"
        return result[0]


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
''',
}
PATCH['physics/__init__.py'] = {
    'old': [],
    'new': 'ada4b0f1a57cc48424eb9681e1d4e8770ede13e2ded66a7c0461d9303f94fc6f',
    'source': r'''"""SwimAI simulation adapters."""
''',
}
PATCH['physics/swum.py'] = {
    'old': [],
    'new': 'f8eed8a38201368d3c660d90ac5c10df80f284dbbc9736f5ecb56fe97f074a4f',
    'source': r'''"""SWUM 8.4.0 breaststroke pilot. Adapt the pinned example, never the original files."""

from pathlib import Path
import csv
import hashlib
import json
import os
import re
import subprocess
import zipfile
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / "models" / "swum-8.4"
ENGINE = "SWUM_ENGINE_WINDOWS.EXE"
HASHES = {
    ENGINE: "5dbf969aa2f5bf0e3611f76ccc4faa3da437807c7e98a0e68f8cf7dc57ff8429",
    "joint_motion.dat": "cff5291a4a6469f23b0e87bbbe0610c599c77e3633649861e136872097f04449",
    "analysis_settings.dat": "e3a822149ea12b19c038992b9c1ae23f98076e6b377a31fb7dfd05484915dcb8",
    "body_geometry.dat": "4526c4bb9405f6c936280e20c164c6fde214cac62066afa7003dc9ba46cb3d53",
}
NAMES = "nose left_eye right_eye left_ear right_ear left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist left_hip right_hip left_knee right_knee left_ankle right_ankle".split()


def asset(name):
    p = ASSETS / name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(
            f"Missing or unexpected {name}. Run python swim_swum.py in the app folder."
        )
    return p


def extract(path, clip, folder, progress):
    """COCO order, original image pixels, including raw low-score detections."""
    import cv2
    from vision.waist import HipTracker

    cache = folder / "pose17-v1.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            return f["poses"], str(f["provider"])
    cap = cv2.VideoCapture(str(path))
    tracker = HipTracker()
    poses = []
    try:
        for i in range(clip["frames"]):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if (w, h) != (clip["width"], clip["height"]):
                raise ValueError(
                    "Resolution changed in this shot. Use one continuous view."
                )
            scale = min(1, 720 / max(w, h))
            small = cv2.resize(
                frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            pts = tracker.predict(small)
            tracker.calls += 1
            pts[:, :2] *= [w / small.shape[1], h / small.shape[0]]
            poses.append(pts.astype(np.float32))
            if i % 3 == 0:
                progress(int(78 * (i + 1) / clip["frames"]))
    finally:
        cap.release()
        tracker.close()
    if len(poses) < 2 or len(poses) < clip["frames"] - 1:
        raise ValueError(
            "Could not decode all frames. Export one continuous MP4 and try again."
        )
    poses = np.array(poses)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, poses=poses, provider=tracker.provider)
    tmp.replace(cache)
    return poses, tracker.provider


def flexion(poses, ids, w, h):
    # A 2-D projection can underestimate or exaggerate flexion. Use it as a cue.
    p = poses[:, ids, :]
    xy = p[:, :, :2]
    u = xy[:, 1] - xy[:, 0]
    v = xy[:, 2] - xy[:, 1]
    score = p[:, :, 2].min(axis=1)
    valid = (
        np.isfinite(p).all(axis=(1, 2))
        & (score >= 0.30)
        & (xy >= 0).all(axis=(1, 2))
        & (xy < [w, h]).all(axis=(1, 2))
        & (
            np.minimum(np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1))
            > 0.014 * max(w, h)
        )
    )
    angle = np.rad2deg(
        np.arctan2(abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), (u * v).sum(axis=1))
    )
    return np.where(valid, angle, 0), np.where(valid, score**2, 0)


def cue(poses, ids, w, h, rate):
    a, s = flexion(poses, ids, w, h)
    b, t = flexion(poses, [i + 1 for i in ids], w, h)
    # Both sides inform a single symmetric motion. Never treat occlusions as zero flexion.
    weight = s + t
    x = (a * s + b * t) / np.maximum(weight, 1e-7)
    radius = min(max(1, round(rate * 0.055)), (len(x) - 1) // 2)
    kernel = np.ones(2 * radius + 1)
    den = np.convolve(weight, kernel, "same")
    smoothed = np.convolve(x * weight, kernel, "same") / np.maximum(den, 1e-7)
    return smoothed, weight > 0


def template():
    lines = asset("joint_motion.dat").read_text("ascii").split()
    n = int(lines[0])
    shape = np.array(lines[1:-2], dtype=float).reshape(-1, n + 2)
    if shape.shape != (72, 20) or lines[-2:] != ["0", "0"]:
        raise ValueError("Unexpected SWUM sample format.")
    return shape[:, :2].astype(int), shape[:, 2:].copy()


def best_window(cues, base, rate, start, end):
    # Search one glide-to-glide window at a time, without splitting the full video.
    n = base.shape[1]
    refs = np.array([base[16], -base[45]])
    refs = (refs - refs.mean(axis=1, keepdims=True)) / refs.std(axis=1, keepdims=True)
    left = int(np.ceil(start * rate - 1e-6))
    stop = min(len(cues[0][0]), round(end * rate))
    best = None
    for length in range(
        max(12, round(0.85 * rate)),
        min(stop - left, round(3.6 * rate)) + 1,
        max(1, round(rate / 30)),
    ):
        starts = np.arange(left, stop - length + 1, max(1, round(rate / 30)))
        if not len(starts):
            continue
        idx = starts[:, None] + np.rint(np.arange(n) * length / n).astype(int)
        idx = np.minimum(idx, starts[:, None] + length - 1)
        totals = np.zeros(len(starts))
        for (x, m), ref in zip(cues, refs, strict=True):
            z = x[idx]
            ok = m[idx]
            count = ok.sum(axis=1)
            center = (z * ok).sum(axis=1) / np.maximum(count, 1)
            delta = (z - center[:, None]) * ok
            rr = (ref - ((ok * ref).sum(axis=1) / np.maximum(count, 1))[:, None]) * ok
            corr = (delta * rr).sum(axis=1) / np.maximum(
                1e-8, np.linalg.norm(delta, axis=1) * np.linalg.norm(rr, axis=1)
            )
            support = (count >= 9) & (np.linalg.norm(delta, axis=1) > 30)
            totals += np.where(support, np.maximum(0, corr) * count / n, 0)
        k = int(totals.argmax())
        if best is None or totals[k] > best[0]:
            best = (float(totals[k]), int(starts[k]), length, idx[k])
    if best is None or best[0] < 0.38:
        raise ValueError(
            "No convincing breaststroke cycle. Inspect the skeleton and try a clearer side view with a complete kick and pull."
        )
    return best[1:]


def fit(poses, clip, start, end):
    rate = clip["fps"]
    axes, base = template()
    cues = [
        cue(poses, ids, clip["width"], clip["height"], rate)
        for ids in ([11, 13, 15], [5, 7, 9])
    ]
    first, length, idx = best_window(cues, base, rate, start, end)
    angle = base.copy()
    adapted = []
    # Preserve the example's rotation order. The shank/foot and forearm/hand
    # each contain the same flexion block. Apply identical edits to both sides.
    for label, blocks, sign, (x, valid) in zip(
        ("knee", "elbow"),
        ((16, 22, 30, 36), (45, 51, 61, 67)),
        (1, -1),
        cues,
        strict=True,
    ):
        ref = sign * base[blocks[0]]
        mask = valid[idx]
        v = x[idx]
        active = mask & (ref > 20)
        if mask.sum() < 10 or active.sum() < 3 or np.ptp(v[mask]) < 25:
            continue
        corr = np.corrcoef(ref[mask], v[mask])[0, 1]
        if not np.isfinite(corr) or corr < 0.40:
            continue
        # Regularize toward the 3-D template, limiting each adjustment to 15 degrees.
        diff = np.where(mask, np.clip((v - ref) * 0.35, -15, 15), 0)
        diff = (np.roll(diff, 1) + 2 * diff + np.roll(diff, -1)) * 0.25
        diff *= np.clip((ref - 10) / 25, 0, 1)
        diff[~mask] = 0
        if abs(diff).max() < 0.1:
            continue
        for block in blocks:
            angle[block] = base[block] + sign * diff
        adapted.append(
            {
                "joint": label,
                "support": int(mask.sum()),
                "max_change_deg": round(float(abs(diff).max()), 2),
            }
        )
    if not adapted:
        raise ValueError(
            "Too little visible flexion to change the sample motion. Try a clearer breaststroke cycle."
        )
    return (
        axes,
        angle,
        {
            "start": first / rate,
            "end": (first + length) / rate,
            "period": length / rate,
            "adapted": adapted,
            "keyframes": idx.tolist(),
            "assumptions": "SWUM 8.4 breaststroke template, 1.705 m, 64.9 kg. Symmetric, limited 2D flexion corrections. All other rotations and geometry come from the sample.",
        },
    )


def project(out, axes, values, info):
    lines = [str(values.shape[1])]
    for pair, seq in zip(axes, values, strict=True):
        lines.append(f"{pair[0]} {pair[1]}")
        lines.extend(f"{x:.7f}" for x in seq)
    lines.append("0 0")
    (out / "joint_motion.dat").write_text("\n".join(lines) + "\n", encoding="ascii")
    (out / "body_geometry.dat").write_bytes(asset("body_geometry.dat").read_bytes())
    settings = asset("analysis_settings.dat").read_text("ascii")
    settings, n = re.subn(
        r"(?m)^cycle=\n[^\n]+", f"cycle=\n {info['period']:.9f}", settings
    )
    if n != 1:
        raise ValueError("Unexpected analysis settings.")
    (out / "analysis_settings.dat").write_text(settings, encoding="ascii")
    (out / "fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out / "Output_data").mkdir()


def read_series(path):
    # Swumsuit stores dimensionless series. Header lines 6 and 7 are multipliers.
    lines = path.read_text("ascii").replace("D+", "E+").replace("D-", "E-").splitlines()
    multiplier = float(lines[6].strip("# "))
    values = np.array(
        [[float(x) for x in row.split()[:2]] for row in lines[9:] if row.strip()]
    )
    if len(values) < 2 or not np.isfinite(values).all() or not np.isfinite(multiplier):
        raise ValueError("SWUM did not produce a finite time series.")
    return values[:, 0], values[:, 1] * multiplier


def results(out):
    time, v = read_series(out / "velocity_x.dat")
    ft, force = read_series(out / "force_x_000whole_body.dat")
    # The supplied swimmer faces negative world X. Select the last complete cycle.
    if abs(time[-1] - 10) > 0.001 or ft[-1] < 9.95:
        raise ValueError("Simulation ended early.")
    vs = (time > 9.00001) & (time <= 10.00001)
    fs = (ft >= 8.99999) & (ft < 9.99999)
    if vs.sum() != 72 or fs.sum() != 72:
        raise ValueError("Incomplete final cycle.")
    velocity = -v[vs]
    return {
        "mean": round(float(velocity.mean()), 4),
        "velocity": velocity.round(5).tolist(),
        "net_force": (-force[fs]).round(4).tolist(),
        "velocity_phase": (time[vs] - 9).round(6).tolist(),
        "force_phase": (ft[fs] - 9).round(6).tolist(),
    }


def simulate(out):
    if os.name != "nt":
        raise ValueError(
            "The bundled integration uses the Windows SWUM engine. The project is ready to open in Swumsuit."
        )
    with (out / "engine.log").open("wb") as log:
        proc = subprocess.run(
            [str(asset(ENGINE).resolve())],
            cwd=out,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    if proc.returncode or not (out / "end_flag.dat").exists():
        raise ValueError(
            "SWUM did not finish. Check engine.log inside the project ZIP."
        )
    return results(out / "Output_data")


def run(folder, source, clip, start, end, progress):
    cache = folder / "pose17-v1.npz"
    cached = cache.exists()
    poses, device = extract(source, clip, folder, progress)
    progress(79)
    obj = {"device": device, "cached": cached, "frames": len(poses), "names": NAMES}
    # Each run is isolated so a failed solve can never display another run's numbers.
    from uuid import uuid4

    key = uuid4().hex
    out = folder / ("swum-" + key)
    out.mkdir()
    obj["key"] = key
    with (out / "pose17.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["frame", "seconds"]
            + [name + "_" + s for name in NAMES for s in ("x_px", "y_px", "score")]
        )
        for i, row in enumerate(poses):
            writer.writerow([i, round(i / clip["fps"], 6), *row.flatten().tolist()])
    normalized = poses.astype(np.float64)
    normalized[:, :, :2] /= [clip["width"], clip["height"]]
    normalized[~np.isfinite(normalized).all(axis=2)] = 0
    (out / "skeleton.json").write_text(
        json.dumps(
            normalized.round(5).tolist(), allow_nan=False, separators=(",", ":")
        ),
        encoding="utf-8",
    )
    try:
        axes, values, info = fit(poses, clip, start, end)
        project(out, axes, values, info)
        obj["fit"] = info
        progress(85)
        obj["result"] = simulate(out)
    except (ValueError, OSError, subprocess.TimeoutExpired, IndexError) as exc:
        obj["warning"] = (
            str(exc)
            if isinstance(exc, ValueError)
            else "The Windows solver failed or timed out. Check the local log and project files."
        )
    progress(98)
    with zipfile.ZipFile(out / "project.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for file in out.rglob("*"):
            if file.is_file() and file.name != "project.zip":
                z.write(file, file.relative_to(out))
    return obj
''',
}
PATCH['physics/SWUM.md'] = {
    'old': [],
    'new': '778b60c0d41dfcc79ebd442907e89c5c37f7177c15d4ee38bdada83a337f97ff',
    'source': r'''# First breaststroke trial

After installation, stop and restart SwimAI with start.bat, refresh the browser and open a short side view of one swimmer doing breaststroke. Use the **SWUM · Breaststroke** button or type **Run SWUM** in the clip's chat. Give it at least one full glide-to-glide stroke, ideally two or three. A command such as **Run SWUM from 2 to 7 seconds** restricts the cycle search. The first pass reads the entire clip. Further attempts on this clip reuse the 17-joint cache. The existing Analyze again button continues to control the regular tracking run.

The full pose CSV uses original image pixels measured from the upper left, with x increasing rightward and y downward. Raw COCO heatmap scores are uncalibrated. Video overlay points with scores below 0.30 are hidden. The ZIP contains the skeleton, CSV, and, if fitting succeeded, the three SWUM input files and fit.json. The latter records the selected frame numbers and angle changes. A completed solve adds the native output files. Inspect the skeleton and simulation assumptions before interpreting a result.

## What the simulation represents

This is a template-based simulation, not a personal force measurement. It assumes one breaststroker performing a symmetric motion in still water. The SWUM 8.4.0 example supplies the geometry (1.705 m and 64.9 kg), starting conditions, hand and foot orientations, torso, out-of-plane rotations and hydrodynamic settings. The swimmer in the example travels along negative world X.

The converter fits one representative 0.85–3.6 s cycle to the example's 18 phase samples. It compares smoothed, score-weighted 2D knee and elbow flexion with the sample. Coverage and correlation are heuristic checks. For supported joints it adjusts the example's flexion sequence by a smoothed fraction of the projected angle difference, capped at 15 degrees. Matching entries in both limbs and their distal segments change together. The template defines the rest of the movement. Weak matches produce a warning instead of a simulation based only on the sample.

SWUM repeats that cycle ten times. The charts show the final cycle of simulated forward centre-of-mass velocity and net fluid force along the forward axis. Net fluid force combines several contributions and is different from propulsive force alone. The software applies the unit multipliers in each output file's header. The separate waist chart measures image motion in pixels per second. Neither curve validates the other.

## Local files and troubleshooting

The updater fetches the official Windows engine and example inputs into models/swum-8.4 and verifies the file hashes. It never uploads footage. Software and examples are available from https://www.swum.org/swumsuit/ . To use downloaded archives instead, place swumsuit8_4_0.zip and breast3.zip next to start.bat and run the updater again. The original Swumsuit archive contains the source code and license information.

If the solver fails, inspect engine.log in the ZIP. The project can also be opened from an extracted folder with the official Swumsuit application. If pose extraction fails, check the SwimAI terminal. You can force CPU by setting $env:SWIMAI_POSE_DEVICE="cpu" before starting the server. Removing a clip also removes its cached joint positions and simulation runs.
''',
}
PATCH['tests/test_swum.py'] = {
    'old': [],
    'new': '9c59444d2d5ea46ef3ff4986f764f2de74819812c60e38aef79c60433d4227cb',
    'source': r'''"""Small synthetic tests. No video, trained model or native executable is run."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from fastapi import FastAPI
from physics import swum
from backend.conversations import install_conversations

CLIP = {
    "id": "a" * 32,
    "name": "pool.mp4",
    "fps": 30,
    "width": 640,
    "height": 360,
    "frames": 180,
    "duration": 6.0,
    "mode": "fixed",
}


def sample():
    _, a = swum.template()
    poses = np.zeros((180, 17, 3))
    phase = (np.arange(180) % 60) * 18 / 60
    for start, ref in [(11, a[16]), (5, -a[45])]:
        angle = np.deg2rad(0.85 * np.interp(phase, np.arange(18), ref, period=18))
        for i in [start, start + 1]:
            poses[:, i] = [160, 140, 0.9]
            poses[:, i + 2] = [260, 140, 0.9]
            poses[:, i + 4, 0] = 260 + 100 * np.cos(angle)
            poses[:, i + 4, 1] = 140 + 100 * np.sin(angle)
            poses[:, i + 4, 2] = 0.9
    return poses


class Integration(TestCase):
    def test_project(self):
        axes, a, fit = swum.fit(sample(), CLIP, 0, 6)
        self.assertEqual(len(fit["adapted"]), 2)
        self.assertLess(abs(fit["period"] - 2), 0.4)
        self.assertEqual(a.shape, (72, 18))
        self.assertTrue(np.allclose(a[16], a[36]))
        self.assertTrue(np.allclose(a[45], a[67]))
        with TemporaryDirectory() as tmp:
            swum.project(Path(tmp), axes, a, fit)
            data = (Path(tmp) / "joint_motion.dat").read_text().split()
            self.assertEqual(len(data), 1443)
            self.assertEqual(data[-2:], ["0", "0"])
            self.assertIn(
                f"{fit['period']:.9f}",
                (Path(tmp) / "analysis_settings.dat").read_text(),
            )

    def test_no_template_only_result(self):
        with self.assertRaises(ValueError):
            swum.fit(np.zeros((180, 17, 3)), CLIP, 0, 6)

    def test_api(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / CLIP["id"]
            folder.mkdir()
            np.savez(folder / "pose17-v1.npz", poses=sample(), provider="test")
            app = FastAPI()
            install_conversations(app, lambda key: CLIP, base, None)
            url = "/api/videos/" + CLIP["id"]
            with (
                TestClient(app) as client,
                patch.object(swum, "simulate", return_value={"mean": 1.0}),
            ):
                res = client.post(
                    url + "/message", json={"question": "Run SWUM breaststroke"}
                )
                self.assertEqual(res.status_code, 200)
                for _ in range(150):
                    state = client.get(url + "/thread").json()
                    if not state["job"]:
                        break
                    sleep(0.02)
                obj = state["messages"][-1]["swum"]
                self.assertTrue(obj["cached"])
                self.assertEqual(obj["result"]["mean"], 1)
                path = url + "/swum/" + obj["key"] + "/"
                self.assertEqual(client.get(path + "project.zip").content[:2], b"PK")
                self.assertEqual(len(client.get(path + "skeleton.json").json()[0]), 17)
                self.assertEqual(
                    len(client.get(path + "pose17.csv").text.splitlines()), 181
                )
                self.assertEqual(client.get(path + "engine.log").status_code, 404)

    def test_output_scaling(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "velocity_x.dat"
            path.write_text(
                "# header\n" * 5 + "# 2.0\n# 0.75\n# s\n# m/s\n 0 2\n 1 4\n"
            )
            np.testing.assert_allclose(swum.read_series(path)[1], [1.5, 3.0])

    def test_all_heatmaps_and_original_waist_order(self):
        from types import SimpleNamespace
        from vision.waist import detect, HipTracker

        heat = np.zeros((1, 17, 64, 48), np.float32)
        for joint in range(17):
            heat[0, joint, 27, 12 + joint] = 0.8
        net = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="pixels")],
            run=lambda *args: [heat],
        )
        image = np.zeros((256, 192, 3), np.uint8)
        pts = detect(image, net)
        self.assertEqual(pts.shape, (17, 3))
        np.testing.assert_allclose(pts[:, 0], np.arange(12, 29) * 4)
        with patch.object(HipTracker, "predict", return_value=pts):
            np.testing.assert_allclose(HipTracker().update(image), [94, 108])
''',
}
PATCH['frontend/src/SwumPanel.tsx'] = {
    'old': [],
    'new': 'a7cd2f84733e03dad9a26f0616e86d795b59e89219c6f12863befc7c23fdb6f8',
    'source': r'''import { useEffect, useState, useRef } from "react";
import { api } from "./api";
import type { Clip } from "./main";
type Point = [number, number, number];
export type SwumData = {
  key: string;
  frames: number;
  fit?: { start: number; end: number; period: number; assumptions: string };
  result?: {
    mean: number;
    velocity: number[];
    net_force: number[];
    velocity_phase: number[];
    force_phase: number[];
  };
};
const links = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
function Chart({
  values,
  phase,
  label,
  unit,
  color,
}: {
  values: number[];
  phase: number[];
  label: string;
  unit: string;
  color: string;
}) {
  const low = Math.min(0, ...values),
    high = Math.max(0, ...values);
  const y = (v: number) => 80 - (72 * (v - low)) / (high - low || 1);
  return (
    <div style={{ marginTop: 12 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 13,
          gap: 8,
        }}
      >
        <strong>{label}</strong>
        <span>
          {Math.min(...values).toFixed(2)} to {Math.max(...values).toFixed(2)}{" "}
          {unit}
        </span>
      </div>
      <svg
        viewBox="0 0 600 88"
        style={{ width: "100%", display: "block" }}
        aria-label={label}
        role="img"
      >
        <path d={"M0 " + y(0) + " H600"} stroke="#b3c9d9" />
        <polyline
          points={values
            .map((v, i) => [phase[i] * 600, y(v)].join(","))
            .join(" ")}
          fill="none"
          stroke={color}
          strokeWidth="2.4"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
    </div>
  );
}
export function SwumPanel({ clip, data }: { clip: Clip; data: SwumData }) {
  const route = "videos/" + clip.id + "/swum/" + data.key + "/";
  const [frames, setFrames] = useState<Point[][]>([]),
    [time, setTime] = useState(0),
    [error, setError] = useState("");
  const player = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    let active = true;
    api<Point[][]>(route + "skeleton.json")
      .then((r) => {
        if (active) setFrames(r);
      })
      .catch(() => {
        if (active) setError("Skeleton unavailable. Check the CSV.");
      });
    return () => {
      active = false;
    };
  }, [route]);
  useEffect(() => {
    let id = 0;
    const el = player.current;
    if (!el) return;
    function tick() {
      if (el && !el.paused) {
        setTime(el.currentTime);
        id = requestAnimationFrame(tick);
      }
    }
    el.addEventListener("play", tick);
    return () => {
      el.removeEventListener("play", tick);
      cancelAnimationFrame(id);
    };
  }, []);
  const i = Math.min(data.frames - 1, Math.round(time * clip.fps)),
    p = frames[i] || [];
  const ok = (j: number) =>
    p[j] &&
    p[j][2] >= 0.3 &&
    p[j][0] >= 0 &&
    p[j][0] <= 1 &&
    p[j][1] >= 0 &&
    p[j][1] <= 1;
  const { fit, result } = data;
  return (
    <div
      style={{
        padding: "10px",
        border: "1px solid #d8e6ef",
        borderRadius: 16,
        marginTop: 10,
      }}
    >
      <div
        style={{
          position: "relative",
          margin: "auto",
          width: "100%",
          maxWidth: (clip.width / clip.height) * 410,
        }}
      >
        <video
          ref={player}
          controls
          muted
          playsInline
          preload="metadata"
          style={{
            width: "100%",
            display: "block",
            borderRadius: 10,
            aspectRatio: clip.width / clip.height,
          }}
          src={"/api/videos/" + clip.id + "/media"}
          onLoadedMetadata={(e) => {
            e.currentTarget.currentTime = fit?.start || 0;
          }}
          onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
          onSeeked={(e) => setTime(e.currentTarget.currentTime)}
        />
        <svg
          viewBox="0 0 1000 1000"
          preserveAspectRatio="none"
          style={{
            pointerEvents: "none",
            position: "absolute",
            inset: 0,
            width: "100%",
            height: "100%",
          }}
        >
          {links.map(
            ([a, b]) =>
              ok(a) &&
              ok(b) && (
                <line
                  key={a + "-" + b}
                  x1={p[a][0] * 1000}
                  y1={p[a][1] * 1000}
                  x2={p[b][0] * 1000}
                  y2={p[b][1] * 1000}
                  vectorEffect="non-scaling-stroke"
                  strokeWidth="2.6"
                  stroke={a % 2 ? "#42ffce" : "#ffe17e"}
                />
              ),
          )}
          {p.map(
            (v, j) =>
              ok(j) && (
                <ellipse
                  key={j}
                  cx={v[0] * 1000}
                  cy={v[1] * 1000}
                  rx="5"
                  ry={(5 * clip.width) / clip.height}
                  stroke="#132d42"
                  strokeWidth="1.3"
                  vectorEffect="non-scaling-stroke"
                  fill="white"
                />
              ),
          )}
        </svg>
      </div>
      <div
        style={{
          fontSize: 13,
          display: "flex",
          flexWrap: "wrap",
          gap: 12,
          paddingTop: 10,
          alignItems: "center",
        }}
      >
        <span>{error || "Frame " + (i + 1) + " / " + data.frames}</span>
        {fit && (
          <button
            style={{ color: "#15569c" }}
            onClick={() => {
              if (player.current) player.current.currentTime = fit.start;
            }}
          >
            Go to fitted cycle
          </button>
        )}
        <a href={"/api/" + route + "pose17.csv"} download>
          17 joints CSV
        </a>
        <a href={"/api/" + route + "project.zip"} download>
          {fit ? "SWUM project" : "Pose files"} ZIP
        </a>
      </div>
      {result && (
        <>
          <Chart
            values={result.velocity}
            phase={result.velocity_phase}
            unit="m/s"
            color="#078980"
            label="Simulated forward velocity"
          />
          <Chart
            values={result.net_force}
            phase={result.force_phase}
            unit="N"
            color="#276bc6"
            label="Simulated net fluid force · forward axis"
          />
          <div style={{ fontSize: 12, color: "#49617b" }}>
            Final simulated cycle · 0–100% · {fit?.period.toFixed(2)} s
          </div>
        </>
      )}
      {fit && (
        <p style={{ fontSize: 13, color: "#445c75", marginBottom: 2 }}>
          {fit.assumptions} Simulation estimates only.
        </p>
      )}
    </div>
  );
}
''',
}
PATCH['frontend/src/Thread.tsx'] = {
    'old': ['21a26cc71ff95328889e840ceae840c6d66a9d31aa0e3353a5d653b52733cd9d'],
    'new': '8f99ad95820ef9258871935037fe1478b34ded964b096a26e2e5066309ca6a36',
    'source': r'''import { useEffect, useState, useRef } from "react";
import {
  ArrowLeft,
  ArrowUp,
  RefreshCw,
  Waves,
  LoaderCircle,
  ChevronDown,
} from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
import { SwumPanel, type SwumData } from "./SwumPanel";
import { Replay } from "./Replay";
type Message = {
  role: "user" | "assistant";
  kind?: string;
  text: string;
  run?: string;
  target?: string;
  swum?: SwumData;
  source?: string;
  evidence?: { name: string; result: string }[];
};
type State = {
  job: null | { state: string; progress: number; target?: string };
  replying: boolean;
  messages: Message[];
};

export function Thread({ clip }: { clip: Clip }) {
  const path = "videos/" + clip.id;
  const [state, setState] = useState<State | null>(null),
    [question, setQuestion] = useState(""),
    [error, setError] = useState(""),
    [pending, setPending] = useState(""),
    [retry, setRetry] = useState(0);

  const job = state?.job;
  const busy = !!job || !!pending || !!state?.replying || !state;
  const messages = state?.messages || [];
  const latest = messages.map((m) => !!m.run).lastIndexOf(true);
  const hipMode =
    [...messages]
      .reverse()
      .find((m) => m.kind === "analysis" || m.kind === "notice")?.target ===
    "waist";
  const showEnd = useRef(false);
  useEffect(() => {
    let active = true;
    async function open() {
      try {
        const res = await api<State>(path + "/open", { method: "POST" });
        if (active) {
          setState(res);
          if (res.messages.length > 1) showEnd.current = true;
        }
      } catch (e) {
        if (active) setError((e as Error).message);
      }
    }
    open();
    return () => {
      active = false;
    };
  }, [path, retry]);
  useEffect(() => {
    if (!job && !state?.replying) return;
    let active = true;
    const id = window.setTimeout(async () => {
      try {
        const res = await api<State>(path + "/thread");
        if (active) setState(res);
      } catch (e) {
        if (active)
          setError("Connection interrupted. Reconnect to see the result.");
      }
    }, 650);
    return () => {
      active = false;
      window.clearTimeout(id);
    };
  }, [state, retry]);
  useEffect(() => {
    if (showEnd.current || messages.length > 1 || pending)
      window.scrollTo(0, document.documentElement.scrollHeight);
  }, [messages.length, pending, !!job]);
  async function send(text: string, again = false) {
    if (busy || (!again && !text.trim())) return;
    setError("");
    setPending(again ? "rerun" : text.trim());
    setQuestion("");
    try {
      const res = await api<State>(
        path + (again ? "/open?again=true" : "/message"),
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: again ? undefined : JSON.stringify({ question: text.trim() }),
        },
      );
      setState(res);
    } catch (e) {
      setError((e as Error).message);
      if (!again) setQuestion(text);
    } finally {
      setPending("");
    }
  }
  return (
    <div className="thread">
      <header>
        <nav>
          <a className="back" href="#">
            <ArrowLeft size={18} />
            Library
          </a>
          <div className="clipTitle">
            {clip.name}
            <small>
              {clip.duration.toFixed(2)} s · {clip.fps.toFixed(2)} fps
            </small>
          </div>
          <button
            className="again"
            disabled={busy}
            onClick={() => send("", true)}
          >
            <RefreshCw size={15} />
            Analyze again
          </button>
        </nav>
      </header>
      <main className="transcript">
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div className="bubble" key={i}>
              {m.text}
            </div>
          ) : (
            <div className="assistant" key={i}>
              <div className="assistantLabel">
                <span>
                  <Waves size={17} />
                </span>
                SwimAI{" "}
                <small>
                  {m.swum
                    ? "SWUM · Breaststroke"
                    : m.run
                      ? m.target === "waist"
                        ? "Waist · ViTPose"
                        : "Motion · Contrast"
                      : m.source === "tools"
                        ? "Tool output"
                        : m.source === "measurements"
                          ? "Tracking data"
                          : m.source || ""}
                </small>
              </div>
              {m.run &&
                (i === latest ? (
                  <Replay run={m.run} clip={clip} />
                ) : (
                  <details>
                    <summary>
                      Previous analysis <ChevronDown size={14} />
                    </summary>
                    <Previous run={m.run} clip={clip} />
                  </details>
                ))}
              {m.kind === "notice" && (
                <video
                  className="raw"
                  controls
                  playsInline
                  preload="metadata"
                  poster={"/api/" + path + "/preview"}
                  src={"/api/" + path + "/media"}
                />
              )}
              {m.swum && <SwumPanel data={m.swum} clip={clip} />}
              <p>{m.text}</p>
              {!!m.evidence?.length && (
                <details open={m.source === "tools"}>
                  <summary>Tools used · {m.evidence.length}</summary>
                  {m.evidence.map((e, j) => (
                    <div className="fact" key={j}>
                      <b>{e.name}</b> {e.result}
                    </div>
                  ))}
                </details>
              )}
            </div>
          ),
        )}
        {pending && pending !== "rerun" && (
          <div className="bubble">{pending}</div>
        )}
        {busy && !error && (
          <div role="status" className="working">
            <LoaderCircle className="spin" size={18} />
            {job
              ? job.state === "queued"
                ? "Queued for analysis…"
                : (job.target === "swum"
                    ? job.progress >= 85
                      ? "Running SWUM · "
                      : job.progress >= 79
                        ? "Fitting stroke · "
                        : "Tracking 17 joints · "
                    : job.target === "waist"
                      ? "Tracking hips with ViTPose · "
                      : "Tracking motion · ") +
                  job.progress +
                  "%"
              : pending === "rerun"
                ? "Starting analysis…"
                : !state
                  ? "Opening chat…"
                  : "Working on your question…"}
          </div>
        )}
        {error && (
          <p role="alert">
            {error}{" "}
            {(!state || job || state.replying) && (
              <button
                onClick={() => {
                  setError("");
                  setRetry((v) => v + 1);
                }}
              >
                Reconnect
              </button>
            )}
          </p>
        )}
      </main>
      <div className="dock">
        <div className="composer">
          {!busy && messages.length > 0 && (
            <div className="ideas">
              <button onClick={() => send("Run SWUM breaststroke")}>
                SWUM · Breaststroke
              </button>
              {clip.mode !== "flume" && (
                <button
                  onClick={() =>
                    send(hipMode ? "Track contrast" : "Track waist")
                  }
                >
                  {hipMode ? "Track contrast" : "Track waist"}
                </button>
              )}
              {[
                "When was I slowest?",
                "How reliable is the tracking?",
                "Analyze the first " +
                  Math.min(3, Math.floor(clip.duration) || clip.duration) +
                  " seconds",
              ].map((q) => (
                <button key={q} onClick={() => send(q)}>
                  {q}
                </button>
              ))}
            </div>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              send(question);
            }}
          >
            <input
              aria-label="Message SwimAI"
              maxLength={600}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask about this video or try “Analyze 2 to 5 seconds”"
            />
            <button aria-label="Send" disabled={busy || !question.trim()}>
              <ArrowUp size={20} />
            </button>
          </form>
          <small>
            Chat saved with this clip · Estimates are in image pixels per second
          </small>
        </div>
      </div>
    </div>
  );
}
function Previous(props: { run: string; clip: Clip }) {
  const ref = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(false);
  useEffect(() => {
    const d = ref.current!.closest("details")!;
    const update = () => setVisible(d.open);
    d.addEventListener("toggle", update);
    return () => d.removeEventListener("toggle", update);
  }, []);
  return <div ref={ref}>{visible && <Replay {...props} />}</div>;
}
''',
}
PATCH['frontend/dist/index.html'] = {
    'old': ['d59a30ebe07ca017ece289adba8e28ee74f26a1097aad95e9f94557b772d4122', 'f223b225d15f49cd57f060853eb6f76ca00e22fece88ec6c4f1fe7874738faba'],
    'new': '825716ef94de5cb593a8fad040b3ae4bcc795c7d5929c9bec1a582fd182b4d9f',
    'source': r'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width,initial-scale=1" />
    <title>SwimAI • Video library</title>
    <script type="module" crossorigin src="/assets/index-BKR8zq90.js"></script>
    <link rel="stylesheet" crossorigin href="/assets/index-hu65rL3c.css">
  </head>
  <body style="margin: 0">
    <div id="root"></div>
  </body>
</html>
''',
}
PATCH['frontend/dist/assets/index-BKR8zq90.js'] = {
    'old': [],
    'new': '4674cb596b29aa46779a879ab3a414929788a11c5b05ba214864be6887077c3a',
    'asset': '''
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
kPbSbRrA==
''',
}
PATCH['agent/tools.py'] = {
    'old': ['38973d3a819782c5530807be23f3ffbd0f67a75efbc58c5ad0a17ee92e4fdd91', '56651e51b4283d251dabee9f11c67c14a0cc1745300e0a7d85cd2f5fa124bfa0'],
    'new': '56651e51b4283d251dabee9f11c67c14a0cc1745300e0a7d85cd2f5fa124bfa0',
    'source': r'''"""Compute facts in Python. Each tool is bound to one video by FastAPI."""

from math import isfinite
from statistics import mean, pstdev

from langchain.tools import tool


def make_tools(clip, run):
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

    return [clip_info, tracking_quality, speed_summary]
''',
}
PATCH['frontend/src/Replay.tsx'] = {
    'old': ['d65306d1645866a27836687324f5a79a88c7a8a32d4e1d59756c53b7e73ef348', 'ee28d4c0a38d4b4b0d75b4b4117dc34f3622dcf584df0e82636c7da14b6c3696'],
    'new': 'd65306d1645866a27836687324f5a79a88c7a8a32d4e1d59756c53b7e73ef348',
    'source': r'''import { useEffect, useRef, useState, useMemo } from "react";
import { Download, Play, Pause } from "lucide-react";
import { api } from "./api";
import type { Clip } from "./main";
type Sample = {
  frame_index?: number;
  left_hip_score?: number;
  right_hip_score?: number;
  left_shoulder_score?: number;
  right_shoulder_score?: number;
  pose_rejection?: string;
  speed_gap?: string;
  raw_speed_px_s?: number | null;
  speed_source?: "tracked" | "linear" | "missing";
  seconds: number;
  speed_px_s: number | null;
  point: [number, number] | null;
  relative_percent: number | null;
};
type Run = {
  settings: { start: number; end: number; camera: string; target?: string };
  samples: Sample[];
  usable: number;
  width: number;
  height: number;
};
function Summary({ data, clip }: { data: Run; clip: Clip }) {
  const base = "/api/videos/" + clip.id;
  const { start, end } = data.settings;
  const rows = data.samples;
  const [t, setTime] = useState(start),
    [playing, setPlaying] = useState(false),
    [fallback, setFallback] = useState(false);
  const player = useRef<HTMLVideoElement>(null);
  const n = Math.max(
    0,
    Math.min(
      rows.length - 1,
      Math.round(
        ((t - rows[0].seconds) /
          (rows[rows.length - 1].seconds - rows[0].seconds)) *
          (rows.length - 1),
      ),
    ),
  );
  const current = rows[n];
  useEffect(() => {
    if (!playing) return;
    let id = 0,
      prev = performance.now(),
      time = t;
    function tick(now: number) {
      const el = player.current;
      if (fallback) time += (now - prev) / 1000;
      else if (el) time = el.currentTime;
      prev = now;
      if (time >= end) {
        el?.pause();
        setTime(end);
        setPlaying(false);
        return;
      }
      setTime(time);
      id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, fallback]);
  function seek(time: number) {
    const value = Math.max(start, Math.min(end, time));
    setTime(value);
    if (player.current) player.current.currentTime = value;
    if (fallback) setPlaying(false);
  }
  function toggle() {
    if (t >= end - 0.025) seek(start);
    if (fallback) {
      setPlaying(!playing);
      return;
    }
    const el = player.current;
    if (!el) return;
    if (playing) el.pause();
    else el.play().catch(() => setFallback(true));
  }
  const x = (time: number) => (700 * (time - start)) / (end - start);
  const { path, y } = useMemo(() => {
    const vals = rows.flatMap((r) =>
      r.speed_px_s == null ? [] : [r.speed_px_s],
    );
    const low = Math.min(...vals, 0),
      high = Math.max(...vals, 1);

    const y = (v: number) => 70 - (62 * (v - low)) / (high - low);
    const path = rows
      .map((r, i) =>
        r.speed_px_s === null
          ? ""
          : (rows[i - 1]?.speed_px_s == null ? "M" : "L") +
            x(r.seconds).toFixed(1) +
            " " +
            y(r.speed_px_s).toFixed(1),
      )
      .join(" ");
    return { path, y };
  }, [rows, start, end]);
  function download() {
    const extra = rows[0].frame_index !== undefined;
    const audit = rows[0].speed_source !== undefined;
    const header =
      "seconds,speed_px_s,relative_percent" +
      (extra
        ? ",frame_index,hip_x_fraction,hip_y_fraction,left_hip_score,right_hip_score,left_shoulder_score,right_shoulder_score,pose_rejection,speed_gap"
        : "") +
      (audit ? ",raw_speed_px_s,speed_source" : "");
    const csv =
      header +
      "\n" +
      rows
        .map((r) =>
          [
            r.seconds,
            r.speed_px_s,
            r.relative_percent,
            ...(extra
              ? [
                  r.frame_index,
                  r.point?.[0],
                  r.point?.[1],
                  r.left_hip_score,
                  r.right_hip_score,
                  r.left_shoulder_score,
                  r.right_shoulder_score,
                  r.pose_rejection,
                  r.speed_gap,
                ]
              : []),
            ...(audit ? [r.raw_speed_px_s, r.speed_source] : []),
          ].join(","),
        )
        .join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    a.download =
      (data.settings.target === "waist" ? "waist-" : "motion-") +
      clip.id.slice(0, 8) +
      "-" +
      start +
      ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <div className="replay">
      <div className="movie" onClick={toggle}>
        <div
          className="picture"
          style={{
            aspectRatio: clip.width + "/" + clip.height,
            width: "min(100%, " + (39 * clip.width) / clip.height + "vh)",
          }}
        >
          {fallback ? (
            <img
              alt="Tracked frame"
              src={base + "/frame?seconds=" + current.seconds}
            />
          ) : (
            <video
              playsInline
              muted
              ref={player}
              preload="auto"
              src={base + "/media"}
              onLoadedMetadata={(e) => {
                e.currentTarget.currentTime = start;
              }}
              onPlay={() => setPlaying(true)}
              onPause={() => setPlaying(false)}
              onEnded={() => {
                setTime(end);
                setPlaying(false);
              }}
              onError={() => setFallback(true)}
            />
          )}
          {current.point && (
            <span
              className="reticle"
              style={{
                left: current.point[0] * 100 + "%",
                top: current.point[1] * 100 + "%",
              }}
            />
          )}
        </div>
        <div className="reading">
          {current.speed_px_s === null
            ? "Tracking gap"
            : current.speed_px_s.toFixed(1) +
              " px/s" +
              (current.speed_source === "linear" ? " · Interpolated" : "")}
        </div>
      </div>
      <div className="transport">
        <button onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
          {playing ? (
            <Pause size={17} />
          ) : (
            <Play fill="currentColor" size={17} />
          )}
        </button>
        <span>{t.toFixed(2)} s</span>
        <input
          aria-label="Seek video"
          type="range"
          min={start}
          max={end}
          step={0.01}
          value={t}
          onChange={(e) => seek(+e.target.value)}
        />
        <span>{end.toFixed(2)} s</span>
      </div>
      <div className="graph">
        <div className="statline">
          <b>
            {data.settings.target === "waist"
              ? "Waist speed"
              : "Projected speed"}
          </b>
          <span>
            {data.usable}/{rows.length} samples · {data.width} × {data.height}{" "}
            px
          </span>
          <button aria-label="Download CSV" onClick={download}>
            <Download size={15} /> CSV
          </button>
        </div>
        <svg
          viewBox="0 0 700 80"
          preserveAspectRatio="none"
          role="img"
          aria-label="Signed speed over time"
          onClick={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            seek(
              start + ((end - start) * (e.clientX - rect.left)) / rect.width,
            );
          }}
        >
          {[8, 39, 70].map((a) => (
            <path
              key={a}
              d={"M0 " + a + "h700"}
              stroke="#dfebf3"
              strokeDasharray="4 4"
            />
          ))}
          <path d={"M0 " + y(0) + "h700"} stroke="#acc4d5" />
          <path
            d={path}
            stroke="#038d94"
            strokeWidth="2.5"
            vectorEffect="non-scaling-stroke"
            fill="none"
          />
          <path d={"M" + x(t) + " 0v80"} stroke="#1762cb" strokeWidth="2" />
          {current.speed_px_s !== null && (
            <circle cx={x(t)} cy={y(current.speed_px_s)} r={4} fill="#1762cb" />
          )}
        </svg>
        <div className="axis">
          <span>{start.toFixed(2)} s</span>
          <span>Image motion · px/s</span>
          <span>{end.toFixed(2)} s</span>
        </div>
      </div>
    </div>
  );
}
export function Replay({ clip, run }: { clip: Clip; run: string }) {
  const [data, setData] = useState<Run | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    api<Run>("videos/" + clip.id + "/runs/" + run)
      .then(setData)
      .catch((e) => setError(e.message));
  }, [clip.id, run]);
  return data ? (
    <Summary data={data} clip={clip} />
  ) : (
    <p>{error || "Loading analysis…"}</p>
  );
}
''',
}
PATCH['tests/test_speed_gaps.py'] = {
    'old': ['eb1aea41dc80a5b4772aae81f17b7b94141535654725a8ffb0f3d3f6f81c6bf3'],
    'new': 'eb1aea41dc80a5b4772aae81f17b7b94141535654725a8ffb0f3d3f6f81c6bf3',
    'source': r'''from unittest import TestCase
from vision.speed_gaps import fill_waist_speeds


def waist(values, dt=0.05):
    rows = [{"seconds": i * dt, "speed_px_s": v} for i, v in enumerate(values)]
    return {"settings": {"target": "waist"}, "samples": rows}


class SpeedGapTests(TestCase):
    def test_interpolate_internal_only(self):
        run = waist([None, -2, 100, -4, None, 160, 100, None])
        fill_waist_speeds(run)
        rows = run["samples"]
        self.assertEqual(
            [s["speed_px_s"] for s in rows], [None, None, 100, 120, 140, 160, 100, None]
        )
        self.assertEqual(rows[3]["raw_speed_px_s"], -4)
        self.assertEqual(rows[4]["speed_source"], "linear")
        self.assertEqual(run["speed_cleanup"]["filled"], 2)
        self.assertEqual(run["usable"], 5)

    def test_proximity_does_not_cascade(self):
        run = waist([100] * 5 + [None, 100, 100, 9, 8, 100, 100, 100, 100])
        fill_waist_speeds(run)
        self.assertEqual(run["samples"][8]["speed_source"], "linear")
        self.assertEqual(run["samples"][9]["speed_px_s"], 8)

    def test_long_gap_and_exact_cutoff(self):
        run = waist([100] * 5 + [None] * 4 + [10, 100, 100, 100])
        fill_waist_speeds(run)
        self.assertEqual(run["speed_cleanup"]["filled"], 0)
        self.assertEqual(run["samples"][9]["speed_px_s"], 10)

    def test_repeat_and_other_modes(self):
        run = waist([100, None, 140])
        fill_waist_speeds(run)
        fill_waist_speeds(run)
        self.assertIsNone(run["samples"][1]["raw_speed_px_s"])
        self.assertEqual(run["samples"][1]["speed_px_s"], 120)
        run = waist([100, None, 140])
        run["settings"]["target"] = "contrast"
        fill_waist_speeds(run)
        self.assertIsNone(run["samples"][1]["speed_px_s"])
''',
}
PATCH['tests/test_waist.py'] = {
    'old': ['257b13c45b826dfccd40d6d1dc39dd5c30dd28466ab3cf0aae13d9bb06e42d2b', 'bccecd10d622cd93129477eb83d322efca2584a13c467f6ef25329d0ab6f70a7'],
    'new': 'bccecd10d622cd93129477eb83d322efca2584a13c467f6ef25329d0ab6f70a7',
    'source': r'''from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend.conversations import target_request
from backend.main import create_app
from tests import test_conversations
from tests.test_velocity import fixture
from vision.automatic import interpolate_hip_jumps, scan
from vision.waist import HipTracker, midpoint


class WaistTests(TestCase):
    def test_position(self):
        pts = np.array(
            [
                [120.0, 80.0, 0.7],
                [140.0, 80.0, 0.9],
                [140.0, 30.0, 0.7],
                [125.0, 30.0, 0.8],
            ]
        )
        np.testing.assert_allclose(midpoint(pts, 200, 150)[0], [130, 80])
        pts[1, 2] = 0.1
        self.assertIsNone(midpoint(pts, 200, 150))
        pts[1] = [-10, 80, 0.9]
        self.assertIsNone(midpoint(pts, 200, 150))

    @staticmethod
    def pose(k):
        x = 115 + 2 * k
        return np.array(
            [
                [x - 8, 77, 0.83],
                [x + 8, 77, 0.91],
                [x + 72, 62, 0.89],
                [x + 75, 65, 0.78],
            ]
        )

    def test_jump_corrected_before_velocity(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            predictions = [self.pose(k) for k in range(60)]
            predictions[24][:, 0] += 180
            with patch.object(HipTracker, "predict", side_effect=predictions):
                data = scan(
                    src,
                    {"fps": 30, "frames": 60, "mode": "fixed"},
                    0,
                    2,
                    target="waist",
                )
            self.assertEqual(data["interpolated_frames"], 1)
            row = data["samples"][24]
            self.assertEqual(row["point_source"], "interpolated")
            self.assertAlmostEqual(row["point"][0], 163 / 640, places=4)
            self.assertAlmostEqual(row["raw_point"][0], 343 / 640, places=4)
            self.assertAlmostEqual(row["speed_px_s"], 60, places=2)

    def test_out_and_back_only(self):
        for count in (1, 2, 3):
            times = np.arange(9, dtype=float) / 30
            expected = np.column_stack((300 + 120 * times, 80 + 30 * times))
            original = expected.copy()
            original[3 : 3 + count] += [150, -50]
            corrected, mask = interpolate_hip_jumps(original, times, 65.52)
            np.testing.assert_allclose(corrected, expected)
            self.assertEqual(mask.sum(), count)
        for x in (
            [0, 3, 102, 105, 108],
            [0, 3, 102, np.nan, 8],
            [0, 120, 120, 120, 120, 0],
        ):
            xy = np.column_stack((x, np.zeros(len(x))))
            corrected, mask = interpolate_hip_jumps(xy, np.arange(len(x)), 65.52)
            self.assertFalse(mask.any())
            np.testing.assert_allclose(corrected, xy, equal_nan=True)

    def test_full_rate_and_rejection(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            predictions = [self.pose(k) for k in range(60)]
            predictions[16][0, 2] = 0.22
            with (
                patch.object(HipTracker, "predict", side_effect=predictions) as predict,
                patch("vision.automatic.camera_step") as camera,
                patch("cv2.calcOpticalFlowPyrLK") as flow,
            ):
                data = scan(
                    src,
                    {"fps": 30, "frames": 60, "mode": "fixed"},
                    0,
                    2,
                    target="waist",
                )
            self.assertEqual(predict.call_count, 60)
            self.assertEqual(data["pose_calls"], 60)
            camera.assert_not_called()
            flow.assert_not_called()
            self.assertEqual(data["pose_detections"], 59)
            rows = data["samples"]
            self.assertEqual([r["frame_index"] for r in rows], list(range(60)))
            self.assertIsNone(rows[16]["point"])
            self.assertEqual(rows[16]["pose_rejection"], "hip score")
            self.assertEqual(rows[16]["left_hip_score"], 0.22)
            self.assertIsNone(rows[16]["raw_speed_px_s"])
            self.assertEqual(rows[16]["speed_source"], "linear")
            self.assertAlmostEqual(rows[16]["speed_px_s"], 60, delta=0.1)
            self.assertEqual(rows[17]["speed_gap"], "previous pose rejected")
            self.assertEqual(rows[-1]["point_source"], "pose")

    def test_bounded_interval(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            with patch.object(
                HipTracker, "predict", side_effect=[self.pose(k) for k in range(15, 46)]
            ) as predict:
                data = scan(
                    src,
                    {"fps": 60, "frames": 60, "mode": "fixed"},
                    0.25,
                    0.75,
                    target="waist",
                )
            # SwimAI includes both endpoints when a sample falls exactly on them.
            self.assertEqual(predict.call_count, 31)
            self.assertEqual(data["samples"][0]["frame_index"], 15)
            self.assertEqual(data["samples"][-1]["frame_index"], 45)

    def test_worker_fallback_retries_same_frame(self):
        subject = HipTracker()
        with (
            patch("vision.waist.model_path", return_value="swim.onnx"),
            patch("vision.waist.gpu_python", return_value="python"),
            patch("vision.waist.GPUWorker") as worker,
            patch("vision.waist.session") as session,
            patch("vision.waist.detect", return_value=self.pose(1)) as detect,
        ):
            session.return_value.get_providers.return_value = ["CPUExecutionProvider"]
            worker.return_value.pose.side_effect = [self.pose(0), BrokenPipeError()]
            img = np.zeros((300, 640, 3), np.uint8)
            self.assertEqual(subject.update(img)[0], 115)
            with self.assertLogs("vision.waist", level="WARNING"):
                self.assertEqual(subject.update(img)[0], 117)
            self.assertEqual(subject.calls, 2)
            worker.return_value.close.assert_called_once()
            detect.assert_called_once()
            self.assertEqual(subject.provider, "CUDA then CPU")

    def test_commands(self):
        self.assertEqual(
            target_request("can you analyze but track the speed of waist", "contrast"),
            "waist",
        )
        self.assertEqual(
            target_request("track my hips from 1 to 3", "contrast"), "waist"
        )
        self.assertEqual(target_request("Track contrast", "waist"), "contrast")
        self.assertIsNone(target_request("what was my hip speed at 1 second?", "waist"))
        self.assertIsNone(target_request("don't track hips", "contrast"))

    def test_panning_with_pose(self):
        with TemporaryDirectory() as folder:
            src = Path(folder) / "move.avi"
            fixture(src, True)
            with patch.object(
                HipTracker, "predict", side_effect=[self.pose(k) for k in range(60)]
            ):
                data = scan(
                    src,
                    {"fps": 15, "frames": 60, "mode": "unknown"},
                    0,
                    4,
                    target="waist",
                )
            self.assertEqual(data["settings"]["camera"], "moving")
            self.assertEqual(data["pose_calls"], 60)
            self.assertEqual({"pose"}, {r["point_source"] for r in data["samples"]})
            valid = [
                s["speed_px_s"] for s in data["samples"] if s["speed_px_s"] is not None
            ]
            self.assertGreater(len(valid), 52)
            self.assertAlmostEqual(np.mean(valid), 60, delta=1)

    def test_failed_pose_does_not_relabel_head(self):
        case = test_conversations.ConversationTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        with TestClient(create_app(case.root)) as client:
            url = case.upload(client)
            client.post(url + "/open")
            original = case.wait(client, url)[0]
            with patch.object(HipTracker, "predict", return_value=np.zeros((4, 3))):
                client.post(url + "/message", json={"question": "Track waist"})
                last = case.wait(client, url)[-1]
                self.assertEqual(last["kind"], "notice")
                self.assertIn("lost the hips", last["text"])
            self.assertEqual(
                client.get(url + "/runs/" + original["run"]).status_code, 200
            )
            with patch(
                "backend.conversations.scan", side_effect=ValueError("test")
            ) as fn:
                client.post(
                    url + "/message", json={"question": "Analyze from 1 to 3 seconds"}
                )
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "waist")
                client.post(url + "/message", json={"question": "Track contrast"})
                case.wait(client, url)
                self.assertEqual(fn.call_args.args[-1], "contrast")
''',
}
PATCH['vision/automatic.py'] = {
    'old': ['617f5c26a1334def32b1b79aa058fc01a8871d0d37e98891e5c104d5c6f5ddbe', '829292601ccfc8cc3e4ce5d2f0f527c04ba9a96c7f2a8a7344366fba48d1b02f'],
    'new': '617f5c26a1334def32b1b79aa058fc01a8871d0d37e98891e5c104d5c6f5ddbe',
    'source': r'''"""Automatic image motion for a short, single-swimmer shot. Optional per-frame ViTPose waist mode."""

from pathlib import Path

import cv2
import numpy as np

from .speed_gaps import fill_waist_speeds
from .strokelab.motion import from_steps


def subject(gray, last):
    """Look for a compact patch of contrast, favouring continuity near the last match."""
    h, w = gray.shape
    r = max(5, round(0.036 * max(h, w)))
    field = cv2.blur(gray, (5, 5)).astype(np.float32)
    # Horizontal and vertical markings should not win over a compact feature.
    wide = cv2.blur(field, (4 * r + 1, 4 * r + 1))
    dark = np.maximum(0, wide - field - 12)
    # Flat regions beside a straight edge can look dark when averaged.
    # Reject them and allow local texture on a lighter suit or cap.
    contrast = cv2.absdiff(gray, cv2.blur(gray, (7, 7))).astype(np.float32)
    texture = cv2.blur(contrast, (9, 9))
    dark *= np.minimum(1, texture / 5)
    dark += np.minimum(36, texture) * 0.6
    dark[gray < 10] = 0
    dark[np.mean(dark > 17, axis=1) > 0.32] = 0
    dark[np.mean(texture > 14, axis=1) > 0.6] = 0
    dark[:, np.mean(dark > 17, axis=0) > 0.42] = 0
    score = cv2.blur(dark, (r + 1, r + 1))
    if last is None:
        yy, xx = np.ogrid[:h, :w]
        score *= np.exp(-4 * ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2))
        score[: int(0.1 * h)] = 0
        score[int(0.85 * h) :] = 0
    else:
        xx, yy = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32), sparse=True
        )
        score *= np.maximum(
            0, 1 - ((xx - last[0]) ** 2 + (yy - last[1]) ** 2) / (2.4 * r) ** 2
        )
    _, peak, _, (x, y) = cv2.minMaxLoc(score)
    if peak < 4.5:
        return None
    a, b = max(0, x - r), max(0, y - r)
    patch = dark[b : y + r + 1, a : x + r + 1]
    m = cv2.moments(patch)
    if not m["m00"]:
        return None
    return np.array([a + m["m10"] / m["m00"], b + m["m01"] / m["m00"]])


def background(gray):
    """Prefer a textured horizontal lane divider. Otherwise sample the outer scene."""
    h, w = gray.shape
    gradients = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    scores = (gradients > 75).mean(axis=1)
    scores = np.convolve(scores, np.ones(5) / 5, mode="same")
    scores[: max(4, int(0.06 * h))] = 0
    scores[int(0.4 * h) :] = 0
    y = int(np.argmax(scores))
    mask = np.zeros_like(gray)
    if scores[y] > 0.32:
        d = max(10, h // 22)
        mask[max(0, y - d) : y + d, :] = 255
    else:
        mask[: h // 4, :] = 255
        mask[3 * h // 4 :, :] = 255
        mask[:, : w // 10] = 255
        mask[:, 9 * w // 10 :] = 255
    return mask


def camera_step(prev, gray, mask):
    p = cv2.goodFeaturesToTrack(prev, 100, 0.012, 6, mask=mask)
    if p is None or len(p) < 8:
        return [np.nan, np.nan]
    p = p[:, 0]
    q, ok, e = cv2.calcOpticalFlowPyrLK(
        prev, gray, p, None, winSize=(21, 21), maxLevel=3
    )
    good = (ok.ravel() > 0) & (e.ravel() < 24)
    delta = (q - p)[good]
    if len(delta) < 7:
        return [np.nan, np.nan]
    agree = np.linalg.norm(delta[:, None] - delta[None, :], axis=2) < 2.7
    keep = agree[np.argmax(agree.sum(axis=1))]
    if keep.sum() < max(6, 0.50 * len(delta)):
        return [np.nan, np.nan]
    span = np.ptp(p[good][keep], axis=0)
    if max(span / gray.shape[::-1]) < 0.25:
        return [np.nan, np.nan]
    return np.median(delta[keep], axis=0)


def interpolate_hip_jumps(points, times, threshold):
    """Replace short out-and-back spikes. Never use a repaired point as an anchor."""
    corrected = points.copy()
    replaced = np.zeros(len(points), dtype=bool)
    good = np.isfinite(points).all(axis=1)
    jumps = np.linalg.norm(np.diff(points, axis=0), axis=1) > threshold
    skip_until = 0
    for left in np.flatnonzero(jumps):
        if left < skip_until:
            continue
        # Require a jump away and a jump back to a nearby, valid detection.
        # The first returning frame is the right endpoint, not part of the spike.
        for right in range(left + 2, min(left + 5, len(points))):
            if not good[right]:
                break
            if np.linalg.norm(points[right] - points[left]) > 0.75 * threshold:
                continue
            if not jumps[right - 1]:
                break
            inside = slice(left + 1, right)
            fraction = (times[inside] - times[left]) / (times[right] - times[left])
            line = points[left] + fraction[:, None] * (points[right] - points[left])
            if np.any(np.linalg.norm(points[inside] - line, axis=1) < 0.75 * threshold):
                break
            corrected[inside] = line
            replaced[inside] = True
            skip_until = right
            break
    return corrected, replaced


def scan(path: Path, clip, start, end, progress=lambda _: None, target="contrast"):
    if clip["mode"] == "flume":
        raise ValueError(
            "This clip is tagged as an infinite pool. Video alone cannot tell me the current speed. I can still answer questions about the recording."
        )
    if target not in ("contrast", "waist"):
        raise ValueError("Unknown motion target.")
    waist = None
    if target == "waist":
        from .waist import HipTracker

        waist = HipTracker()
    rate = clip["fps"]
    first = int(np.ceil(start * rate - 1e-6))
    stop = min(int(clip["frames"]), int(np.ceil(end * rate + 1e-6)))
    step = 1 if waist else max(1, round(rate / 15), int(np.ceil((stop - first) / 3600)))
    cap = cv2.VideoCapture(str(path))
    prev = mask = last = None
    misses = 0
    ts = []
    points = []
    offsets = []
    try:
        if not cap.isOpened() or (
            first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        ):
            raise ValueError("Could not open this part of the video.")
        for index in range(first, stop):
            if not cap.grab():
                break
            if (index - first) % step:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            scale = min(1, 720 / max(frame.shape[:2]))
            small = cv2.resize(
                frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            if min(w, h) < 48:
                raise ValueError("This frame is too small to track.")
            if prev is not None and gray.shape != prev.shape:
                raise ValueError("The video changes resolution during the shot.")
            if mask is None or len(ts) % 45 == 0:
                mask = background(gray)
            offsets.append(
                [0.0, 0.0]
                if prev is None or clip["mode"] == "fixed"
                else camera_step(prev, gray, mask)
            )
            if waist:
                p = waist.update(small)
            else:
                p = subject(gray, last)
            if p is not None:
                last = p
                misses = 0
            else:
                misses += 1
                if misses >= 4:
                    last = None
            points.append(p if p is not None else [np.nan, np.nan])
            ts.append(index / rate)
            prev = gray
            if len(ts) % 5 == 1:
                progress(int(95 * (index - first) / max(1, stop - first)))
    finally:
        cap.release()
        if waist:
            waist.close()
    if len(ts) < 6:
        raise ValueError("I need at least six readable frames in this interval.")
    times = np.array(ts)
    points = np.array(points)
    jump_limit = max(w, h) * 0.091
    if waist:
        raw_points = points
        points, repaired = interpolate_hip_jumps(raw_points, times, jump_limit)
        for k in np.flatnonzero(repaired):
            waist.samples[k].update(
                point_source="interpolated",
                pose_rejection="position jump (interpolated)",
                raw_point=(raw_points[k] / [w, h]).round(5).tolist(),
            )
    body = np.vstack([[0.0, 0.0], np.diff(points, axis=0)])
    body[np.linalg.norm(body, axis=1) > jump_limit] = np.nan
    if waist and (waist.detections < 2 or np.isfinite(body[1:, 0]).mean() < 0.35):
        raise ValueError(
            "ViTPose lost the hips too often. Try a shorter side view with one swimmer and the waist visible."
        )
    if np.isfinite(body[1:, 0]).mean() < 0.35:
        raise ValueError(
            "I lost the swimmer too often to estimate speed. I can try a shorter interval in this chat."
        )
    camera = np.array(offsets)
    known = np.isfinite(camera[:, 0])
    observed = known[1:].mean()
    mode = "screen"
    if clip["mode"] == "fixed":
        mode = "fixed"
    elif observed >= 0.45:
        # The original threshold assumed about 15 samples per second.
        cutoff = 0.85 * 15 * step / rate if waist else 0.85
        if np.median(np.linalg.norm(camera[known], axis=1)) > cutoff:
            mode = "moving"
        elif clip["mode"] != "moving":
            mode = "fixed"
    if mode != "moving":
        camera[:] = 0
    data = from_steps(
        times, body, np.isfinite(body[:, 0]).astype(int), camera, known.astype(int), 0.6
    )
    good = int(np.isfinite(data["speed_px_s"]).sum())
    if good < max(3, len(ts) * 0.12):
        raise ValueError(
            "I couldn't establish sustained travel. A stationary swimmer, a camera following the swimmer or a change of view can cause this. I can try a shorter interval."
        )
    rows = []
    for i, t in enumerate(times):

        def num(field, i=i):
            v = data[field][i]
            return round(float(v), 4) if np.isfinite(v) else None

        rows.append(
            {
                "seconds": round(t, 5),
                "speed_px_s": num("speed_px_s"),
                "relative_percent": num("relative_percent")
                if good == len(ts)
                else None,
                "point": (points[i] / [w, h]).round(5).tolist()
                if np.isfinite(points[i]).all()
                else None,
            }
        )
        if waist:
            rows[-1].update(waist.samples[i], frame_index=first + i)
            if not np.isfinite(data["speed_px_s"][i]):
                if not np.isfinite(points[i]).all():
                    reason = "pose rejected"
                elif i > 0 and not np.isfinite(points[i - 1]).all():
                    reason = "previous pose rejected"
                elif not np.isfinite(body[i]).all():
                    reason = "position jump"
                elif mode == "moving" and not known[i]:
                    reason = "camera motion"
                else:
                    reason = "insufficient contiguous samples"
                rows[-1]["speed_gap"] = reason
    run = dict(
        settings={"start": start, "end": end, "camera": mode, "target": target},
        width=w,
        height=h,
        method="ViTPose-L hip midpoint on every frame with short jump interpolation"
        if waist
        else "automatic contrast tracking",
        **(
            {
                "pose_detections": waist.detections - int(repaired.sum()),
                "interpolated_frames": int(repaired.sum()),
                "pose_calls": waist.calls,
                "pose_device": waist.provider,
            }
            if waist
            else {}
        ),
        usable=good,
        samples=rows,
    )
    return fill_waist_speeds(run) if waist else run
''',
}
PATCH['vision/speed_gaps.py'] = {
    'old': ['3e92b6d0ed16a15bcb6a1938b0bde8d337528ead0a7abe625775dab6a18300ca'],
    'new': '3e92b6d0ed16a15bcb6a1938b0bde8d337528ead0a7abe625775dab6a18300ca',
    'source': r'''"""Linear interpolation of short, bounded gaps in forward waist speed."""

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
''',
}
if __name__ == "__main__":
    try:
        update()
    except (OSError, ValueError, BadZipFile, KeyError) as exc:
        sys.exit("Update stopped. " + str(exc))
