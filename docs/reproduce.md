# Reproduce the paper

`bfp-reproduce <experiment>` tests the released checkpoints on the test episodes of the paper and prints the stored result
next to the new one. `--train` trains the policies again first, `--only <text>` picks runs by their name, and `--show` prints
the `bfp-train` commands. Results are kept beside the checkpoints, so a second call only runs what is missing.

| In the paper | Command |
|---|---|
| Tables 1 and 9 | `bfp-reproduce toy` |
| Figure 17 | `python -m domains.toy_problem.figure` |
| Tables 5 and 6, Figures 4a and 13 to 16 | `bfp-reproduce main` |
| the same, with one setting of BFP for all tasks | `bfp-reproduce one_setting` |
| Figure 5a | `bfp-reproduce extrapolation` |
| Figure 5b | `bfp-reproduce encoders`, `retrieval`, `backbones`, `ranks` |
| Figure 18a | `bfp-reproduce encoders` |
| Figure 18b | `bfp-reproduce symmetries` |
| Table 12 | `bfp-reproduce phase_estimators` |
| Table 13 | `bfp-reproduce phase_noise` |
| Table 14 | `bfp-reproduce matched_head` |
| Table 15 | `bfp-reproduce image_goals` |
| Table 16 | `bfp-reproduce flow_error` |
| Table 17 | `bfp-reproduce visual_shift` |
| Figure 20 | `bfp-reproduce dataset_size` |
| Table 2, Figure 4b | the robot, whose code and data will follow later |

The numbers of tables and figures are those of the revised paper, which is newer than version 2 on arXiv. The main results
(Tables 5 and 6) are the same as here. Rows of the ablations can come from other runs than the paper's and differ by some
points.

`bfp-reproduce` without an experiment lists them with their number of runs. Some of them do not have all rows of the paper;
their titles say what is missing.

Every environment can run only the tasks of its domain, for example `bfp-reproduce main --only stack_cube` in the one of
`maniskill`. One policy takes about 5 minutes for its 200 episodes on a GPU.

## Details of the runs

`reproduce/runs/<task>.yaml` has the settings of every run. These are easy to miss:

- **Success** is the success at the last step of an episode. **Reward** is the return, min-max normalized for each task to 0
  to 100 (`reproduce/reward_range.yaml`).
- **Settings**: for BFP, BT and EquiDP, the main comparison has for each task the setting with the highest success at unseen
  goals, for EquiDP among those with the camera of the other methods. On PushCube-D1 from images, this is BFP without phases
  (`phases=none`). With one setting for all tasks (`one_setting`), BFP solves 75% instead of 76% of the unseen goals from
  images, and 96% from states in both cases.
- **Weights**: the moving average of the training, except for CTA. Table 16 has the last weights, whose flow error is about
  1.4 to 2.6 times as high.
- **Learning rate**: 1e-3 for Flow on the MuJoCo tasks (1e-4 in Table 15), 3e-4 for CTA, 1e-4 for all others, but 1e-3 for BT
  on the toy problems.
- **Images** of PushCube and Relocate: BFP and BT see the center of the image, Flow and DARP all of it.
- **Actions** on PushCube, and on Relocate from images: BFP and BT normalize them to unit variance, Flow to the range from
  -1 to 1. DARP does the first on PushCube from states and the second otherwise. All other tasks use -1 to 1.
- **Training length**: 300,000 steps, and on Relocate 120,000 (D0) and 420,000 (D1), but CTA always has 300,000. DARP on
  the ManiSkill tasks has 5,000 or 10,000. Tables 15 and 16 have 500,000 (PushCube-D1) and 700,000 (Relocate-D1).
- **Dataset size**: Flow is trained for fewer steps on fewer demonstrations, BFP for the same number of steps.
- **CTA from images** trains its image network on all demonstrations, also on those that others keep for validation. Its goal
  is an image, too. On the MuJoCo tasks it is the last frame of a demonstration with the goal of the episode, and on the D1
  tasks also with the same start of the object. If no demonstration has this goal, the expert of the demonstrations solves
  the episode. `bfp-eval` needs
  `+overrides.task.environment.demo_goals=true` for it. Figure 18a has only seed 0 of CTA.
- **First image of PushCube**: a green marker shows the goal. Meta-World moves it there only in the first step, here it is
  there from the first image on. The paper's BT with rank 128 and its synchronized and random anchors were tested without
  this. On PushCube-D1, this BT solves 95% instead of 99% of the seen goals and 49% instead of 51% of the unseen ones here.
- **Anchors of BT at test time**: a random set of goal changes decides which demonstration fits best. It is the same one in
  every test.
- **Figure 5a**: the paper's curves belong to other checkpoints than the released ones, so the new values differ. Each held-out
  curve compares checkpoints of the MuJoCo tasks from two (BFP) or three (Flow) stages of the training, and the coverage
  curve has the 42 final BFP policies. `bfp-diagnose` averages the flow error over 10 noises and 10 flow times.
  With the released policies, the coverage predicts the error on the five MuJoCo tasks, but not on PickCube and StackCube. A
  lower held-out error of BFP goes with a lower error on unseen goals in 61 of 90 pairs of shorter and longer training, and in
  36 of 72 pairs of seeds.
- **Image goals**: the test episodes start and end like demonstrations of the expert, 100 (PushCube-D1) or 120 (Relocate-D1)
  outside of the training range and 20 or 25 inside. The image is the last frame of that demonstration.
- **Validation**: 5% of the demonstrations are held out, 10% on Relocate-D1 and in the runs with `data.val_share=0.1`.
- **Anchors in a rollout**: BFP takes the frame with the highest score among several demonstrations. Algorithm 2 of the paper
  draws a frame from one demonstration (`anchors.draw_frame=true`).
- **Anchors at test time** come from all demonstrations, except in the runs with `evaluation.all_anchors=false`.
