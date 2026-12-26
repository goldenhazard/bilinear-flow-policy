# Test your own policy on unseen goals

Every task has expert demonstrations whose goals are in one region, and test episodes with goals inside (`in_dist`) and
outside (`ood`) of it. All policies get the same 100 episodes of each kind. The results are the success rate and the reward,
scaled to 0 to 100 as in the paper.

| Task | Goal | Demonstrations | Cameras |
|---|---|---|---|
| `push_cube_d0`, `push_cube_d1` | position on the table | 200 | `corner` |
| `relocate_d0`, `relocate_d1` | position in the air | 100, 250 | `free` (D0), `view_1` (D1) |
| `rotate_pen` | direction of the pen | 187 | `fixed` |
| `pick_cube` | position in the air | 200 | `base_camera` |
| `stack_cube` | position of the other cube | 200 (199 with images) | `base_camera`, `hand_camera` |

D0 tasks always start from the same place, D1 tasks do not.

## Connect a policy

1. Get the data: `bfp-download data push_cube_d1`, or with `--images` also the camera images. [data.md](data.md) describes the
   files. Train your policy in your own program, on `demos.npz`. With images on `push_cube_d0`, `pick_cube` and `stack_cube`,
   use `demos_image.npz` instead, because the images belong to that recording.
2. Copy `benchmark/policy_server.py` to your program. It needs only NumPy.

   ```python
   from policy_server import serve

   def act(obs, first):  # first: this is the first step of an episode
       return my_policy(obs["proprio"], obs["goal"], obs["corner"])  # the next actions (any number, action size)

   serve(act, observations=["proprio", "goal", "corner"], name="my_policy_s0")  # another name for each training seed
   ```

3. In the environment of the simulator, run `bfp-benchmark push_cube_d1 --policy http://localhost:8000`. The results are
   printed and written to `benchmark_results/my_policy_s0/push_cube_d1.json`. `--visualize 4` adds a video of the first 4
   episodes at seen and at unseen goals, and a map of the goals that were solved.

All actions that `act` returns are executed before it is asked again. The server answers one benchmark at a time. It has no
password, so keep it on your own computer or behind an SSH tunnel.

## Results by distance

The 100 unseen goals are sorted by their distance to the nearest goal of a demonstration and divided into three groups: near,
middle and far. The groups are the same for every policy.

## Is the difference significant?

`bfp-compare` uses the statistical test of the paper: N-SCORE ([Snyder et al., 2026](https://arxiv.org/abs/2603.13616)) for each
pair of policies, with a family-wise error rate of 5% for each task. Give it the result files of all training seeds,
the same number for each policy. Our result files come from testing our policies:

```bash
bfp-download checkpoints push_cube_d1/image/bfp_j1_no_phases
bfp-reproduce main --only push_cube_d1/image/bfp_j1_no_phases      # tests three seeds
bfp-compare push_cube_d1 'mine=benchmark_results/my_policy_s*/push_cube_d1.json' 'BFP=checkpoints/push_cube_d1/image/bfp_j1_no_phases_s*.json'
```

It prints success and reward with their standard errors, and letters. Policies that share a letter are not significantly
different. The test reads the episodes one after the other, in a fixed random order, so close cases can depend on this order.

## Rules for a fair comparison

- Train only on the demonstrations. Choose settings and checkpoints without the `ood` episodes.
- Use the same settings for all tasks, or say that they differ. The main results of the paper use the best setting of each
  task, and `bfp-reproduce one_setting` has BFP with one setting.
- Say what the policy sees. With `object` in its observations it knows the state of the objects, without it it needs a camera.
- Report at least three training seeds.
