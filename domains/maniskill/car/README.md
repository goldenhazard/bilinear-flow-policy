# Phase rules written by a language model

The rules in this folder are the output of a language model (gpt-6-astra, high reasoning effort), without changes. They are
for the row "BFP + CaR" of Table 12, see `CodeAsReward` in `src/bfp/anchors/estimators.py`.

The model got the prompt below with four images of the first demonstration (the first frame, the last one, and two in
between). Its rule was then tested without knowing the right phases: it had to reach the last phase in each of the first
five demonstrations, and it had to stay out of the last phase if the first image was repeated for a whole episode. If one of
these tests failed, the model got the result and wrote the rule again, up to three times.

| | Rule accepted | `<TASK>` | `<STAGES>` |
|---|---|---|---|
| `pick_cube` | first answer | Pick up the cube and move it to the target position. | reach, grasp, carry, done |
| `stack_cube` | second answer | Stack cube A on top of cube B. | reach, grasp, carry, place, done |

- `<PROPRIO>`: [T, 8] float: [0] is_grasped flag (1.0 = the manipulated cube is grasped, 0.0 otherwise; may be unreliable on the very first frame after reset), [1:4] tool-center-point position xyz in metres, world frame (z up), [4:8] tool-center-point orientation quaternion wxyz
- `<GOAL>` of `pick_cube`: [T, 3] float: target position xyz of the cube centre (metres, world frame)
- `<GOAL>` of `stack_cube`: [T, 3] float: position xyz of cube B centre (metres, world frame)

```text
You are an expert in robotics, computer vision and code generation. Following the
Code-as-Reward recipe, you will write programs that detect the relevant entities directly in RGB
images (by colour, shape and edges) and check whether each sub-task of the task is complete.

Work in this order and show it:
1. Look at the attached frames (in temporal order: first frame ... last frame of one successful
   demonstration). Identify the robot / agent and say how to locate it in an image.
2. Infer what was achieved by the last frame, and describe every object relevant to the task.
3. For each stage in the vocabulary below, name the objects whose state decides it and how to
   detect them in an image.
4. Write the programs.

I want it to fulfill the following task: <TASK>

Stage vocabulary (ordered, fixed; index 0 is the first stage): <STAGES>

Inputs: `label_episode(obs)` receives a dict of numpy arrays with a leading time axis T:
  obs["proprio"]: <PROPRIO>
  obs["goal"]: <GOAL>
  obs["rgb"]: [T, 224, 224, 3] uint8: RGB frames from a single fixed camera (the attached images are frames of one such episode)

Requirements:
1. Please think step by step and tell me what this task means and what each stage should mean.
2. Write a complete Python module that defines `stage_names = (<STAGES>)` (exactly this tuple)
   and `def label_episode(obs: dict) -> np.ndarray` returning an integer array of length T with the
   stage index of every frame.
3. Causality: the label of frame t may use only obs[key][:t+1] (the current frame and earlier frames,
   e.g. the first frame or the time an earlier event happened). Never use later frames.
4. Return raw per-frame labels. Do not implement temporal smoothing, cumulative maximum or hysteresis;
   an external adapter applies a cumulative maximum to your labels.
5. Do not invent any variable or input that is not listed. No simulator internals, success flags,
   object sizes, camera parameters, timestep or episode length are supplied. Document every threshold
   or geometric size as an assumption, not a known property.
6. Use only numpy, cv2 (OpenCV), math and the Python standard library. Do not read or write files, do not use
   the network, do not spawn processes. Do not include example calls.
7. Put the complete executable module in ONE fenced ```python code block.
Do not run any commands or read any files; answer directly.
```
