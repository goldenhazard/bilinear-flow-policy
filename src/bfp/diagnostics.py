"""What one can measure before any rollout: the flow error, and how familiar the residuals are (Figure 5a, Table 16)."""
import numpy as np
import torch

NOISE_SEED = 260614  # every checkpoint gets the same noises


@torch.no_grad()
def diagnose(run, unseen=None, num_noises=10, num_reference=20_000, batch_size=2048):
    """The flow error at every step of the held-out demonstrations (in_dist) and of `unseen` ones (ood).

    run: a loaded `Experiment` that takes its anchors only from the training demonstrations.
    unseen: demonstrations for goals outside the training range. For policies with a residual, the result also has
        their coverage: how familiar the residual of each step is from the training, see `realism`.
    """
    policy, train = run.policy, run.train_set
    shape = (num_noises, policy.action_horizon, policy.action_dim)
    noises = np.random.default_rng(NOISE_SEED).standard_normal((num_noises, shape[1] * shape[2])).astype(np.float32)
    noises = torch.from_numpy(noises).view(shape).to(run.device)
    results = {}
    for split, demos in {"in_dist": run.val_set, "ood": unseen}.items():
        if demos is None:
            continue
        demo, step, anchor_demo, anchor_step = follow(demos, range(len(demos)), run.anchors)
        errors, residuals = [], []
        for start in range(0, len(demo), batch_size):
            rows = slice(start, start + batch_size)
            obs, anchor_obs = demos.fetch_obs(demo[rows], step[rows]), None
            if run.anchors:
                anchor_obs = train.fetch_obs(anchor_demo[rows], anchor_step[rows])
                residuals.append(policy.encode_pair(obs, anchor_obs)[1])
            action = demos.fetch_action(demo[rows], step[rows])
            errors.append(flow_errors(policy, noises, action, obs, anchor_obs).mean(dim=1))
        results[split] = {"demo": demo.tolist(), "step": step.tolist(), "flow_error": torch.cat(errors).tolist()}
        if split == "ood" and run.anchors:
            reference = training_residuals(policy, run.anchors, num_reference)
            results[split]["coverage"] = realism(reference, torch.cat(residuals)).tolist()
    return results


@torch.no_grad()
def flow_errors(policy, noises, action, obs, anchor_obs=None):
    """Squared error of the predicted velocity for each example, at each step from noise to action (B, steps).

    With 10 steps, the columns are the flow times 1.0, 0.9, ... 0.1. The paper averages over every second one.

    The policy starts at each of the `noises` (N, H, D) and follows its own velocities. The errors are averaged over the
    noises. The correct velocity is noise - action at every step.

    action: the next actions of the expert (B, H, D). anchor_obs: one anchor per example, for policies that use anchors.
    """
    policy.eval()
    clean = policy.normalizer["action"].normalize(action)
    condition = (policy.encode(obs),) if anchor_obs is None else policy.encode_pair(obs, anchor_obs)
    steps = policy.num_inference_steps
    errors = torch.zeros(len(clean), steps, device=clean.device)
    for noise in noises:
        x = noise.expand_as(clean)
        correct = x - clean
        for i, t in enumerate(torch.linspace(1, 0, steps + 1, device=clean.device)[:-1]):
            t = t.expand(len(x))
            velocity = policy.to_velocity(policy.net(x, t, *condition), x, t)
            errors[:, i] += (velocity - correct).square().flatten(1).mean(dim=1)
            x = x - velocity / steps
    return errors / len(noises)


def follow(demos, which, anchors=None, every=1):
    """The frames of the demonstrations `which`, and the anchors that a rollout with the same observations would use.

    demos: `Demonstrations`. every: use only every n-th step.
    Returns the arrays demo, step, anchor_demo and anchor_step. The last two are None without an anchor policy.
    """
    frames, chosen = [], []
    for demo in which:
        obs = demos.obs_of(demo)
        if anchors:
            anchors.reset()
        for step in range(demos.lengths[demo]):
            now = {part: x[step] for part, x in obs.items()}
            if anchors:
                anchors.observe(now)
            if step % every == 0:
                frames.append((demo, step))
                if anchors:
                    anchor = anchors.select(now, step)
                    chosen.append((anchor["demo"][0], anchor["step"][0]))
    demo, step = np.array(frames).T
    return demo, step, *(np.array(chosen).T if anchors else (None, None))


@torch.no_grad()
def training_residuals(policy, anchors, n=20_000, batch_size=512, trust=None):
    """Normalised residuals (n, D) of random training frames. Each uses one anchor, drawn by its training weight.

    trust: share of the scorer in these weights, for a learned anchor policy. None: the one at the end of the training.
    """
    policy.eval()
    if hasattr(anchors, "max_trust"):
        anchors.trust = anchors.max_trust if trust is None else trust
    residuals = []
    for size in [batch_size] * (n // batch_size) + [n % batch_size] * (n % batch_size > 0):
        query = anchors.dataset.sample(size, anchors.query_demos)
        candidates = anchors.sample_anchors(query)
        weight = candidates["weight"].view(size, -1)
        rows = torch.arange(size, device=weight.device) * weight.shape[1] + weight.multinomial(1)[:, 0]
        anchor_obs = {part: x[rows] for part, x in candidates["obs"].items()}
        residuals.append(policy.encode_pair(query["obs"], anchor_obs)[1])
    return torch.cat(residuals)


def realism(reference, query, k=10, chunk=2048):
    """How well the rows of `reference` (N, D) cover each row of `query` (Kynkäänniemi et al., 2019). Higher is better.

    Each reference point covers a ball that reaches to its k-th nearest neighbour. The score is the largest ratio
    between the radius of a ball and the distance to its centre, so it is at least 1 inside any ball. The larger half of
    the balls is left out, because they belong to isolated points.
    """
    def distances(a, b):
        return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")

    reference, query = reference.double(), query.double()
    # the nearest point is the point itself. kthvalue has no deterministic version for the GPU, topk has
    radius = torch.cat([distances(some, reference).topk(k + 1, largest=False).values[:, -1]
                        for some in reference.split(chunk)])
    small = radius <= radius.median()
    return torch.cat([(radius[small] / distances(some, reference[small]).clamp(min=1e-12)).amax(dim=1)
                      for some in query.split(chunk)])
