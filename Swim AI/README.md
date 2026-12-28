# SwimAI · Local video workspace

The first working slice of a swimming analysis app. Import footage, tag its camera setup, inspect video metadata, play compatible clips, search the saved library and remove local copies. No model keys are needed.

## Windows quick start

1. Extract this ZIP to a new folder. In VS Code, open the folder containing `start.bat`.
2. Run `.\start.bat` from the integrated PowerShell terminal. Python 3.11 or 3.12 is recommended. The launcher creates a project-only virtual environment, installs the web dependencies on the first run and opens the app. An internet connection is needed for initial package installation.
3. Open [the local app](http://127.0.0.1:8000) if a tab does not appear. Choose a video, pick a recording setup and click **Save to library**. Try a short H.264 MP4 first.
4. Stop the server with Ctrl+C. Run the launcher again to reopen your library. If port 8000 is busy, set `$env:SWIMAI_PORT="8010"` first.

The built React page is included. The launcher leaves your existing Python, PyTorch, model files and previous experiments alone. Select `.venv\Scripts\python.exe` as your VS Code interpreter if using F5.

## Architecture and status

| Directory | Responsibility | Status |
| --- | --- | --- |
| frontend | React and TypeScript UI | Working, built app in dist |
| backend | FastAPI REST routes and upload validation | Working |
| database | SQLAlchemy metadata, SQLite default | Working locally. Optional Postgres configuration below |
| vision | OpenCV metadata and preview generation | Connected |
| vision/strokelab | Previous velocity experiments | Standalone CLI, separate from the web app |
| tests | API, persistence and numerical checks | Run with unittest |
| physics | Force and drag estimates | Design notes only |
| rag | Research retrieval | Design notes only |
| agent | Local LangChain tools and Qwen3 through Ollama | Connected through Ask SwimAI |

The recording label belongs to one video. The app currently stores it for future analysis. It does not calculate speed from the label. Upload separate files for independent camera views. No automatic split-screen processing is wired in.

**Next development step** — add an analysis resource keyed to a video ID, a worker and a results page. Each job should store the camera model, selections, tracking quality and units. Explicitly handle moving cameras, stationary pool views and infinite pools. Do not reuse camera motion across different recordings.

## Storage and REST API

SwimAI stores metadata in `data/library.db` and one folder per clip under `data/`. Back up the whole folder together. Override its location with `SWIMAI_DATA`. Delete removes the saved copy and its metadata. It leaves the input file intact. This is a single-user localhost app without authentication. Use trusted videos and keep it local.

[Interactive API docs](http://127.0.0.1:8000/docs) are available while running. The docs interface may load assets from a CDN. The app uses bundled assets.

| Method | Route | Behavior |
| --- | --- | --- |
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

Open a saved clip and select **Ask SwimAI**. **Test tools** reads the clip metadata and latest saved Motion analysis without calling a model. Ask a question to let Qwen3 select these tools and explain their results. Expand **Tools used** to inspect the evidence.

The integration uses `langchain` and `langchain-ollama` in this project's existing `.venv`. Install its dependencies with `.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt`. Install [Ollama for Windows](https://ollama.com/download/windows), run `ollama pull qwen3:4b` once, and keep Ollama running when asking questions. The app connects to `http://127.0.0.1:11434`; no API key is required. See [agent details](agent/README.md).

Only the question and computed tool results go to the local model. Speed is signed projected waist motion in pixels per second over the saved analysis interval. Missing samples are excluded; these measurements do not establish physical swimming speed, forces or technique. Each question is independent. A response labeled **Tool output** is a direct measurement fallback, not a model answer.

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
