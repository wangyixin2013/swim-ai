# SwimAI · Local video workspace

Import several videos at once. Open a clip to start automatic analysis in its own chat. The first result includes a video with a tracking marker, a synchronized speed plot and CSV export. The result plays in the page. No separate rendered video is created.

## Windows quick start

1. In VS Code, open the folder containing `start.bat`.
2. Run `.\start.bat` from the integrated PowerShell terminal. Python 3.11 or 3.12 is recommended. The launcher creates a project-only virtual environment, installs the web dependencies on the first run and opens the app. An internet connection is needed for initial package installation.
3. Open [the local app](http://127.0.0.1:8000) if a tab does not appear. Drop in one or more videos. Click **Analyze** on a row to start. Try a short H.264 MP4 first.
4. Stop the server with Ctrl+C. Run the launcher again to reopen your library. If port 8000 is busy, set `$env:SWIMAI_PORT="8010"` first.

The built React page is included. The launcher leaves your existing Python, PyTorch, model files and previous experiments alone. Select `.venv\Scripts\python.exe` as your VS Code interpreter if using F5.

## Architecture and status

| Directory | Responsibility | Status |
| --- | --- | --- |
| frontend | React and TypeScript UI | Working, built app in dist |
| backend | FastAPI REST routes and upload validation | Working |
| database | SQLAlchemy metadata, SQLite default | Working locally. Optional Postgres configuration below |
| vision | OpenCV previews and automatic motion tracking | Connected |
| vision/strokelab | Previous velocity experiments | CLI experiments and shared motion calculations |
| tests | API, persistence and numerical checks | Run with unittest |
| physics | Force and drag estimates | Design notes only |
| rag | Research retrieval | Design notes only |
| agent | Local LangChain tools and Qwen3 through Ollama | Connected through Ask SwimAI |

## How the video chat works

Opening a new clip starts a background OpenCV pass. Reopening the same clip restores the conversation. Analyze again reruns the entire clip. Selecting earlier results expands their replays. The replay displays projected speed and can seek from the graph.

- Ask “Analyze 2 to 5 seconds” or “Analyze the last 3 seconds” for a fresh run. Use seconds, including decimals. Each run stays in the conversation.
- Ask “What was my speed at 2.5 seconds?” for the nearest available sample in the latest interval.
- Other questions go to the local Qwen3 agent with the last six messages for context. The agent can request computed measurements. It cannot see frames. Direct timestamps and interval commands work without a model.
- The local worker processes one clip at a time. Keep this single-user app running until jobs finish. Interrupted jobs can be repeated with Analyze again.

The tracker follows a compact contrast feature and estimates camera translation from background texture. It works best for a continuous shot of one swimmer. It does not recognize identity, automatically distinguish a flume or separate simultaneous views. A cap, lane line or splash can be mistaken for the swimmer. Check the marker. Working images are resized to at most 720 pixels on the longer edge. The app samples around 15 times per second, up to 3,600 samples. Very long clips may have too few samples per second for the smoothing window. Only image motion is estimated. Gaps are left blank.

## Storage and REST API

SwimAI stores metadata in `data/library.db` and one folder per clip under `data/`. Each clip folder contains conversation.json and individual run JSON files. Old manual results in velocity.json are preserved. Back up the whole folder together. Override its location with `SWIMAI_DATA`. Delete removes the saved copy, chat, measurements and metadata. It leaves the input file intact. This is a single-user localhost app without authentication. Use trusted videos and keep it local.

[Interactive API docs](http://127.0.0.1:8000/docs) are available while running. The docs interface may load assets from a CDN. The app uses bundled assets.

| Method | Route | Behavior |
| --- | --- | --- |
| POST | /api/videos/{id}/open | Open or resume the conversation. Use ?again=true to rerun |
| GET | /api/videos/{id}/thread | Saved messages and job progress |
| POST | /api/videos/{id}/message | Send a question or time range |
| GET | /api/videos/{id}/runs/{run_id} | Get a specific replay |
| GET | /api/health | Storage backend and readiness |
| POST | /api/videos | Multipart file and optional mode (fixed, moving, flume or unknown) |
| GET | /api/videos | Saved videos in reverse chronological order |
| GET | /api/videos/{id} | Clip metadata |
| GET | /api/videos/{id}/preview | JPEG preview |
| GET | /api/videos/{id}/media | Original file, including browser range requests |
| DELETE | /api/videos/{id} | Remove saved copy |
| GET | /api/videos/{id}/tools | Read clip details, tracking coverage and measured speed summaries without a model |
| POST | /api/videos/{id}/ask | Ask the local Qwen3 model a question using the selected clip's tools |

File limit is 250 MiB. Metadata comes from the decoder and duration is estimated from frame count and reported FPS. Variable-frame-rate recordings can differ. No transcoding is performed. Browser codec support varies.

## Ask SwimAI with local Ollama

Use the composer under the analysis to ask about the selected video. Expand **Tools used** to inspect the evidence.

The integration uses `langchain` and `langchain-ollama` in this project's existing `.venv`. Install its dependencies with `.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt`. Install [Ollama for Windows](https://ollama.com/download/windows), run `ollama pull qwen3:4b` once, and keep Ollama running when asking questions. The app connects to `http://127.0.0.1:11434`; no API key is required. See [agent details](agent/README.md).

Only the question, recent chat context and computed tool results go to the local model. Speed is signed projected point motion in pixels per second over the saved analysis interval. Missing samples are excluded; these measurements do not establish physical swimming speed, forces or technique. A response labeled **Tool output** is a direct measurement fallback, not a model answer.

## Developer setup

After the launcher has created the environment, use these commands from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000
```

For live frontend edits, run the following commands in a second terminal with Node 22.12+ installed.

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

The dev server forwards API calls to port 8000. Run `npm.cmd run build` in frontend to update the bundled app. The Windows launcher runs the built version.

To access the earlier experiments from the root, run `python -m vision.strokelab --help` in an interpreter with the original dependencies. See [experiment instructions](vision/EXPERIMENTS.md). The calibrated baseline still requires your original video and saved CoTracker results. No videos, weights or private results are bundled.

## Optional PostgreSQL and pgvector

SQLite is sufficient for the video library. The following PowerShell example starts only the database in Docker and uses a local Python server. Install the development requirements first. Use a fresh random password and keep it for future starts with the same volume. The init script runs on first volume creation. Changing databases does not migrate existing records.

```powershell
$env:SWIMAI_DB_PASSWORD = [guid]::NewGuid().ToString("N")
docker compose up -d --wait
$env:SWIMAI_DATABASE_URL = "postgresql+psycopg://swimai:$($env:SWIMAI_DB_PASSWORD)@127.0.0.1:5433/swimai"
.\.venv\Scripts\python.exe start.py
```

To return to SQLite, stop the server, run `Remove-Item Env:SWIMAI_DATABASE_URL` in that terminal and restart. The vector extension is reserved for future retrieval.

## Optional waist tracking

Open one swimmer's video, wait for the first contrast analysis and select **Track waist**. You can also ask "Track my hips from 1 to 4 seconds". Follow-up intervals and **Analyze again** reuse the last target. **Track contrast** switches back. The chat keeps previous replays. The tracker runs in Python even when Ollama is offline.

Run `python swim_jump_fix.py` next to start.bat with the app stopped. It installs ONNX Runtime into .venv if needed, and reuses a compatible ONNX CUDA runtime if available. CPU inference is the fallback. The chat report identifies the runtime used. Supported model weights are the SwimXYZ ViTPose-L FP16 ONNX file from [Nobut1](https://huggingface.co/Nobut1/nobut-swimmer-pose). The updater checks models/swim.onnx and the adjacent vit_test folder before downloading weights. Set SWIMAI_VITPOSE to an absolute path to use another copy of those weights.

Waist speed estimates the projected motion of the hip midpoint. ViTPose runs once on every decoded frame of the selected interval. Only the camera estimate uses optical flow in waist mode. Download the replay CSV for zero-based frame indices, raw hip and shoulder scores, and gap reasons. The scores are heatmap peaks, not calibrated probabilities. The existing background translation estimate and 0.6 second smoothing window apply to both trackers. Values are in working-image pixels per second. The method assumes one visible swimmer and can drift during splashes, occlusion or camera zoom. Inspect the marker before interpreting peaks. A gap means a sample was withheld. The fraction of usable samples does not establish accuracy.


### Running the per-frame version

Reopen a saved clip and type `Track waist` for a new run. Old runs stay unchanged. The contrast tracker still samples at about 15 Hz. A short interval such as `Track my hips from 0 to 3 seconds` is a useful first test.

The optional GPU worker runs in an existing Python environment with OpenCV, NumPy, ONNX Runtime GPU and compatible CUDA libraries. The updater checks its own interpreter, and the app also checks the previous vit_test/.gpuenv installation on Windows. Set SWIMAI_GPU_PYTHON to a specific Python executable to override the selection. Set SWIMAI_POSE_DEVICE to cpu to disable GPU use. Restart SwimAI after changing environment variables. No PyTorch installation is performed.


### Short hip tracking jumps

Run the updater once, restart the app, open a clip, and type `Track waist` to produce a fresh analysis. The updater includes the earlier per-frame tracker. Your saved replays are unchanged.

If the detected hips suddenly jump away for one to three frames and jump back close to the original position, the tracker estimates the intervening positions by linear interpolation in time. It does this before calculating speed. Both jumps must exceed 9.1% of the longer working image dimension, about 66 pixels at 720 px. The two anchors must be within 75% of that threshold. Missing detections, persistent shifts, and camera tracking gaps are left alone. The CSV marks corrected rows in `pose_rejection` as `position jump (interpolated)`. Model scores still refer to the original predictions. The run JSON retains the original coordinates in `raw_point` for corrected samples.

### Linear interpolation of forward waist speed

Install with `python swim_interpolate.py` beside start.bat while the server is stopped, then restart. Type **Interpolate speed** in a clip's chat to create a new replay from its latest saved waist analysis. The original stays in the thread. Future **Track waist** runs apply this automatically. Contrast mode is unchanged.

For continuous forward swimming, negative speed is invalid. Values below 10% of the median of the original finite speeds in the analyzed interval are invalid only within 0.15 seconds of a gap, negative speed, rejected pose or corrected hip jump. Newly flagged lows do not propagate the rule. Linear interpolation uses the nearest valid speed on either side, weighted by timestamps. Only internal gaps shorter than 0.20 seconds are filled. The CSV keeps the original raw_speed_px_s, the resulting speed_px_s, speed_source (tracked, linear or missing) and speed_gap (the reason for the original gap). Interpolation does not invent hip positions.
