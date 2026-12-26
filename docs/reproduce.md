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
