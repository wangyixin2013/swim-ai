# StrokeLab • velocity experiment

Extract this ZIP to its own folder and open the folder in VS Code. Use the Python interpreter where your existing PyTorch and torchvision work together. In PowerShell:

    python setup_check.py
    python run.py --example
    python run.py

The first command checks your environment and installs missing dependencies via pip with the existing torch and torchvision versions pinned. No new environment or PyTorch installation is requested. If you have only CPU or want to skip all AI dependencies, you can use the OpenCV-only option below with numpy, opencv-python and imageio-ffmpeg.

The example is a short, silent excerpt from your recording, preselected to test tracking. It contains no reference speed labels. The example marks a lane divider as an approximate camera reference because the broadcast has no clear rigid pool landmark close to the swimmer. A rope may bob and the perspective is oblique. Keep this footage and the example outputs private if publishing your code.

## Test your video

Run python run.py to open a file picker, or give the video path:

    python run.py "C:\Videos\swim.mp4" --start 2 --seconds 4
    python run.py "C:\Videos\fixed.mp4" --fixed
    python run.py --example --method opencv
    python run.py --help

Use the original wide footage. Choose one side-on, real-time shot with a distinct waistband, no cuts, no zooming and no slow motion. Select each rectangle by dragging, then press Enter. The next window replaces the previous one.

1. Draw around one swimmer, including the limbs, for the initial SAM 2.1 mask. This step is skipped with --no-sam or --method opencv.
2. Draw a much smaller box on a textured patch of swimsuit at the waist. Avoid arms, legs, spray and surrounding water.
3. For a moving camera, select a stationary, high-contrast pool marking visible throughout at similar depth. Avoid other swimmers, reflections, timing graphics and repetitive unmarked ropes. If no such detail is visible, use another shot. Use --fixed only for a genuinely stationary camera.

Default duration is 4 seconds sampled near 15 fps, capped at 120 samples to limit memory. The program prints the interval actually used. Source frame rate is assumed constant. Try --seconds 2 --fps 12 on limited GPU memory, or --cpu. If SAM misses, try --no-sam. Pass --boxes "path/to/boxes.json" to repeat selections on exactly the same video and start time. --smooth 0.45 sets the local regression window in seconds.

## Outputs

Under results, open the latest timestamped folder. Check initial_points.png first. The following folders each contain tracking.mp4 (mint torso, yellow reference), summary.png, velocity.csv and points.npz. If all speed estimates fail, only the data files are available.

- opencv uses Lucas–Kanade optical flow with a forward/backward check.
- cotracker uses CoTracker3 offline to follow the same points. It can lose sight of the swimmer underwater.
- hybrid uses OpenCV on the torso and CoTracker on the pool marker. Available in the default moving-camera comparison.
- --method ai runs only CoTracker. --method opencv skips the models and uses a rectangular waist selection. In the default comparison both methods share the initial SAM mask.

A complete curve does not establish accuracy. Watch for point drift. Check each method on multiple clips before comparing speeds. The sample recording loses torso visibility in the neural tracker, so the code intentionally leaves gaps. For this recording start with hybrid.

## Calculation

Each step uses median displacement of matched points after outlier rejection. Subtract pool displacement from torso displacement and project onto the direction of overall corrected travel. This only corrects image translation. Zoom, perspective, depth changes, parallax, moving ropes, swimmer rotation and camera rotation can all distort the result. We track a torso patch, not the body's true center of mass.

The code estimates velocity from local linear fits to cumulative projected positions. It avoids fitting across lost tracks. The forward_step_px and speed_px_s columns use processed-image pixels (longest side at most 960). Relative speed is 100 × local velocity divided by net distance over elapsed time. A value of 120 means 20% faster than that clip's average. Blank fields represent unavailable estimates. With missing increments or under 10 pixels of net travel, normalization is withheld. A negative speed suggests apparent reversal or drift. Neither force nor metres per second is estimated.

## Reproducibility and dependencies

Run python -m unittest test_motion for synthetic tests. The demo was tested on Linux CPU with Python 3.12, torch 2.8, torchvision 0.23 and ultralytics 8.3.230. CUDA is selected automatically if available. Windows GUI and CUDA need testing on your machine. The first full run downloads about 206 MiB of model files and pinned source into models. File hashes are verified. No video is uploaded by the analysis code.

- Meta CoTracker3 code and offline weights: https://github.com/facebookresearch/co-tracker (CC BY-NC 4.0, noncommercial), https://huggingface.co/facebook/cotracker3
- SAM 2.1 Tiny via Ultralytics: https://github.com/ultralytics/ultralytics (AGPL-3.0 or enterprise terms)
- See trackers.py for URLs and exact versions. Review upstream terms before redistribution or commercial use.
