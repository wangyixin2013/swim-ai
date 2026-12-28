# Swim pose tester

## Start on Windows

1. Use 64-bit Python 3.12 with the Python launcher (py). Extract the ZIP to a writable local folder.
2. Put one or more clips in input, or drag video files onto a launcher. Start with 5–10 seconds of one swimmer.
3. Double-click Run_Windows.bat for CPU or Run_NVIDIA.bat for a compatible NVIDIA GPU with a CUDA 12.8 capable driver. The NVIDIA option uses a separate environment for ViTPose and YOLO. MediaPipe runs on CPU. Check the terminal for the actual providers. If GPU setup fails, use the CPU launcher.
4. Open output, then the newest dated folder. Each clip has comparison.mp4, three silent annotated MP4s and three CSVs. The comparison order is ViTPose, MediaPipe, YOLO from top to bottom or left to right.

First use installs dependencies and downloads about 710 MiB of weights. Allow several GB for dependencies, especially on GPU. To reuse previous weights, copy swim.onnx, swim.pt and full.task next to run.py. Each file is verified before loading. Video processing stays local.

## Options

From PowerShell in this folder, after setup, use the following examples. Replace .venv with .gpuenv for NVIDIA.

    .\.venv\Scripts\python.exe run.py --model vit --fps 5
    .\.venv\Scripts\python.exe run.py --model mp "C:\Videos\swim.mov"
    .\.venv\Scripts\python.exe run.py --model yolo --fps 0
    .\.venv\Scripts\python.exe run.py --crop 100 120 900 400 "C:\Videos\lane.mp4"

The default runs all models on all supported files in input. --fps sets an approximate sampling rate (default 12.5, 0 uses every frame). --crop takes the left edge, top edge, width and height in original pixels. Choose a fixed rectangle that contains the swimmer throughout. Coordinates are mapped back to the original frame. Use a tight crop if the swimmer is small or there are multiple lanes. No automatic identity tracking is included.

On Linux with Python 3.12, use python3.12 -m venv .venv followed by .venv/bin/python -m pip install -r requirements.txt and .venv/bin/python run.py.

## Interpreting results

The CSV includes zero-based frame number, approximate time in seconds, source dimensions, joint name, x and y in pixels from the top left, and model score. Missing poses have blank coordinates. ViTPose returns 17 heatmap peaks, even on empty frames. MediaPipe reports visibility for a 17-point subset. YOLO selects one swimmer above 0.25 detection confidence and reports seven single-side landmarks. Scores differ by model and cannot be compared directly. Eyes and ears are in the CSV but omitted in the overlay.

Review the overlays before using joint positions. Hidden joints, reflections and splashes can produce convincing errors. These videos have no manual reference labels, so the program does not grade accuracy or stroke efficiency. Timing uses the reported average FPS. Variable-rate phone footage may drift. If a codec fails, convert to constant-rate H.264 MP4.

## Model sources

- https://huggingface.co/Nobut1/nobut-swimmer-pose (ViTPose-L SwimXYZ, FP16)
- https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker (Pose Full)
- https://huggingface.co/KadyT/Swimmer (YOLO11)
