# StrokeLab

Estimate how a swimmer's apparent forward speed changes during a stroke. A reproducible reference run lives alongside an experimental tracker for new clips.

## First run on Windows

Extract the archive into a new folder named `SwimAI` inside `Swim AI`. Open the folder containing start.bat in VS Code. Select your existing Python interpreter and run these commands in its terminal.

```powershell
python -m vision.strokelab baseline
python -m unittest discover -s tests -v
```

The baseline reads the original video and saved CoTracker steps from the previous project one level up. No model downloads or point selection are needed. It creates a new folder under `results` each time. Expect 118/118 source intervals and 60 samples each for hip and cap. Open `row_replay.mp4` and `row_velocity.csv`.

If you moved your files, specify both paths. Use the original CoTracker CSV, which has columns named body_dx and body_dy.

```powershell
python -m vision.strokelab baseline --video "..\vit_test\input\Screen Recording 2026-12-25 054134.mp4" --csv "..\results\20261226_024421_428497\cotracker\velocity.csv"
```

The reference video must match the original file exactly. You can also place the original file with its original name and the matching `velocity.csv` in `input`. These take precedence over the parent folder. Neither file is bundled. If packages are missing, the basic dependencies are in `requirements.txt`. Use Python 3.10+ and `python -m pip install -r requirements.txt` only if needed. The basic dependencies exclude PyTorch.

## Try another video

Place a short clip in `input`. Choose one of these commands depending on your footage.

```powershell
python -m vision.strokelab analyze "input\swim.mp4" --fixed
python -m vision.strokelab analyze "input\swim.mp4"
python -m vision.strokelab analyze "input\swim.mp4" --method both
```

- Use `--fixed` only for a stationary camera. The default tracker uses OpenCV Lucas–Kanade flow.
- For a panning camera, select a broad band of textured, stationary scenery. Different features may enter and leave the band. Avoid reflections, swimmers, ropes, text and repetitive tile patterns. The current estimator assumes translation and may fail with zoom, rotation, parallax or moving water.
- Drag each requested box and press Enter. Select the waist tightly. With AI enabled, first select the whole swimmer for SAM 2.1 segmentation. CoTracker3 then tracks the waist. `--method both` compares OpenCV and AI. `--method ai` runs AI alone.
- AI mode uses your existing torch, torchvision, ultralytics and einops environment. It checks the local models directory and the previous project's models directory. Missing model files and CoTracker source are downloaded on demand and checked against the hashes in tracking.py. Review upstream model licenses before redistribution.
- Reuse selections with `--boxes "results\RUN\boxes.json"` for the same video, start time and resolution. Run `python -m vision.strokelab analyze --help` for timing options. A new clip starts at 0 s and defaults to four seconds at approximately 15 samples/s, up to 120 samples.
- Review `initial_points.png` and the method's `tracking.mp4` for drift. Missing background matches can prevent tracking. Incomplete tracks leave gaps and suppress normalized speed. The command returns exit code 2 when tracking yields no usable samples.

## How to read the results

The reference experiment uses the repeating tile pattern at 30 fps, a calibrated perspective map and a red cap mask specific to this recording. The hip position starts at an approximate waist center and accumulates saved CoTracker displacements. Both markers use the same pool motion estimate. A 0.4 s local linear fit smooths each curve, using shorter windows at the ends. Each marker's 100% is its own mean over the sample period.

The two marker curves reach a minimum near 2.33 s. The sign of the lowest hip estimate changes with smoothing. Coverage measures how many samples passed the checks. It cannot establish accuracy or prove backward swimming. These measurements describe projected markers. Whole-body speed, physical units and force require separate validation.

## Code map

| Module under vision/strokelab | Responsibility |
| --- | --- |
| baseline.py, rows.py, replay.py | Reproduce the calibrated four-second experiment |
| analyze.py, video.py | Read new clips and coordinate selections |
| tracking.py | Waist point initialization, SAM, CoTracker and optical flow |
| background.py | Refresh background features as the camera pans |
| motion.py | Reject outliers and estimate relative speed |
| export.py, paths.py | Store each run separately and render diagnostics |

The next experiment is automatic tile calibration on a second camera view. Keep the reference experiment unchanged so it remains a regression check. The repository ignores recordings, model weights and run outputs by default.
