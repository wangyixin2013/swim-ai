# SwimAI 3D

Stop the app, run `python swim_direct.py` beside start.bat and restart. New clips start in 3D. Reopening a clip restores its chat. Click **Analyze 3D** to rerun a saved clip. The worker reuses pose17-v1.npz when available. The new pipeline bypasses SMPL. Existing results retain their original labels and files.

For the first trial use a short side view with a single swimmer and at least two similar breaststroke cycles. The app does not identify the stroke, distinguish swimmers or detect a flume. Choose the flume label for infinite pools. That mode produces poses without a still-water simulation.

## Interpreting the results

- The overlay shows retained observations in white and interpolated 2D points in amber. Unsupported positions are hidden. The rotatable view shows the fitted 3D pose relative to the hips. Left and right refer to the swimmer. Frame numbers begin at 0.
- 3D flexion is the angle between successive limb vectors, with a straight limb at 0 degrees. Compare left and right independently. The panel and chat report the constrained angles before temporal smoothing. Expand Peak flexion to see how smoothing changes them.
- Review flags identify poor visibility or a degenerate body basis, a sudden change in torso direction exceeding 90 degrees, a collapsed torso, an unsupported body joint, or an orthographic projection residual above 24% of the image skeleton's RMS radius. This flexible camera check can miss incorrect depth. Asterisks identify repaired or incomplete inputs. Neither a good fit nor a high score establishes accuracy.
- The model sometimes reverses the depth direction. The cycle fit gives flagged frames zero direct weight. These frames may still influence nearby frames through the temporal models. Inspect the 3D motion before using a result.
- Type **Knee angles at frame 303**, **Knee angles at 10.19 seconds**, **3D pose summary**, **Stroke rate** or **Simulation summary** to query saved results without Ollama. For a specific cycle, type **Run SWUM from 9.01 to 11.06 seconds**. A range limits cycle selection. The lifter and IK solver still process the complete clip.
- **Track waist** and **Track contrast** are separate image-speed tools in px/s. Root-relative 3D coordinates cannot provide pool-relative speed. Simulated net fluid force includes drag and is not a measurement of propulsion.

## Joint repairs and constrained inverse kinematics

Ask **Which joints did you repair at frame 102?** or **Left knee outliers**. The agent reads the saved run. The LLM never edits coordinates. The direct answers also work without Ollama.

- A joint sample means one landmark on one video frame. The robust detector measures each track separately after subtracting estimated common motion. It looks for a jump and return, compares the deviation against a median absolute deviation threshold, and checks projected limb lengths. Sudden genuine changes can trigger a false rejection.
- Bounded gaps up to approximately 0.25 s are interpolated linearly. Unbounded or longer gaps remain blank in cleaned exports. The temporal network requires dense arrays, so numerical placeholders still enter their windows. Unsupported observations have zero direct IK data weight. The solver can still estimate these positions from nearby frames and constraints.
- The depth check fits a per-frame orthographic orientation and checks the lifter's local segment lengths, projection residuals, sudden jumps, and torso collapse. Short gaps in the depth prior receive reduced weight. Missing depth priors provide no direct depth constraint. One continuous side view is assumed, with one approximate image scale and a consistent depth reflection.
- The NumPy solver minimizes robust reprojection and depth errors over the clip, with velocity and acceleration penalties and weak leg separation and extension preferences. Each update projects the directions onto a fixed skeleton. The IK model assumes 40.5 cm thighs, 40 cm shins, 29.5 cm upper arms and 25.5 cm forearms. It caps flexion at 155 degrees for knees and 160 degrees for elbows. These are adjustable heuristics in physics/ik.py. A shared lateral axis limits trunk twist. IK dimensions are separate from the downstream solver's sample geometry.
- This is an estimate from a single view. A fixed segment length, smooth trajectory or low projection error does not establish correct depth. The output can still contain incorrect limb orientation or identity swaps.

## Implementation

1. The lifter consumes 27 COCO-17 observations at the clip's original frame rate. Screen coordinates use (2x/w − 1, 2y/w − h/w). The model inputs use interpolation for keypoints with score below 0.30 or outside the image. Missing facial landmarks can use the nose. End frames are replicated. At least 27 frames are required.
2. The 3D results are centred on the hips. Constrained IK estimates joint positions. No SMPL weights or pose parameters are loaded for new runs.
3. Cycle timing uses autocorrelation of available nose elevation, wrist reach, and 3D knee and elbow bends. Candidates span 0.85–3.6 seconds with at least two periods of data. Short intervals without a clear repeat are assumed to contain one stroke if they fall in that duration range. A complete, well-supported cycle is selected. No template motion is substituted when fitting fails.
4. The body axes are left, toward the shoulders, and their cross product. Each of eight limb directions gets a periodic Gaussian filter with standard deviation 3.5% of a cycle or one frame, whichever is longer. Reviewed frames have zero direct weight and repaired endpoints receive 30% weight. Four flexion curves align the original breaststroke motion to the selected stroke. No speed or force is used to choose a phase.
5. SWUM receives separate left and right upper arm, forearm, thigh and shank directions. The reference provides torso inclination, twist and hand and foot motion relative to their parent segments. The exporter swings each reference direction to its smoothed IK target with two half rotations. Nearly opposite directions use an intermediate waypoint. The file is read back to check limb directions and flexion at every keyframe within 0.001 degrees. This checks the conversion only. The simulator can interpolate between these poses. Discontinuities above 85 degrees in a rotation channel stop the export.
6. Swumsuit uses the sample body (1.705 m, 64.9 kg), initial direction, still water and fluid coefficients. It repeats one reconstructed stroke ten times. The chart defaults to cycle 10. Choose any cycle to see the simulated centre of mass velocity and net fluid force along the fixed forward axis (negative world X). The app warns about a simulated travel direction over 30 degrees off course in any of the last three cycles. This is a diagnostic threshold. Even a straight trajectory can be inaccurate.

## Export

- Use rotation_check.csv to compare original IK flexion with the smoothed target and the exported file in degrees. Frame numbers correspond to the input clip.
- cycles.csv includes 720 simulation steps. Force is sampled at the start and velocity at the end of each step. Use the corresponding time column. Simulation time starts from zero and is separate from video time.
- The project ZIP also contains pose17.csv, repairs.csv, raw_lifter.csv, joints3d.csv, angles3d.csv, reconstruction.npz, run.json and skeleton previews. A completed fit adds fit.json, body_geometry.dat, analysis_settings.dat and joint_motion.dat. A successful Windows solve adds native outputs. Check engine.log for solver failures.

The existing SwimXYZ lifter runs with ONNX Runtime on CPU. ViTPose configuration is unchanged. See https://huggingface.co/willalexm/vitpose-l-swimxyz for the models and https://www.swum.org/swumsuit/ for the simulation software.
