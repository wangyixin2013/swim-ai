# Swim AI

A local swimming video analysis project with a FastAPI backend, React interface, OpenCV motion measurements, and a LangChain agent powered by Qwen3 through Ollama.

## Project folders

| Folder | Contents |
| --- | --- |
| [Swim AI](Swim%20AI/README.md) | Main desktop web app: video library, motion analysis, and Ask SwimAI |
| [speed_test](speed_test/README.md) | Earlier optical-flow and neural-tracking velocity experiments |
| [vit_test](vit_test/README.md) | Standalone ViTPose, MediaPipe, and YOLO pose comparison experiments |

The experiment folders are independent programs. Their models and Python environments are separate from the main app.

## Run the main app on Windows

Install Python 3.11 or 3.12, then run these commands from the repository root:

```powershell
cd 'Swim AI'
.\start.bat
```

The launcher creates a project virtual environment and serves the included built interface at http://127.0.0.1:8000. Initial package installation requires an internet connection. Upload your own recording to create a local library.

For Ask SwimAI, install [Ollama](https://ollama.com/download/windows) and use the app's Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r agent/requirements.txt
ollama pull qwen3:4b
```

Keep Ollama running when asking questions. See the [agent setup and compatibility notes](Swim%20AI/agent/README.md), including the prompt-renderer setting needed with Ollama 0.40.26. The agent uses LangChain tools to read clip metadata and computed measurements; no paid API key is needed.

## Tests

From the main app folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -r agent/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -v
```

The 21 automated tests include a simulated Ollama endpoint for the LangChain workflow. Real Qwen inference has also been checked locally for greetings, frame-rate questions, and velocity questions through the API and browser.

## Data and measurement limits

Recordings, SQLite libraries, generated results, downloaded model weights, virtual environments, and local installer backups are excluded from Git. They remain on the computer where they were created. The experiment READMEs describe how to install dependencies and obtain model weights; private example footage and its outputs are not distributed.

Velocity is signed projected waist motion in image pixels per second over the analyzed interval. Tracking coverage does not establish accuracy, and these measurements do not determine physical swimming speed, force, or swimming technique. Model weights and third-party code retain their upstream terms; see the experiment documentation and the frontend's third-party notices.

Historical update scripts are included with the main app for reference. The current source already contains their updates; use `start.bat` to launch the app.
