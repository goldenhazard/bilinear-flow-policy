"""The learned anchor policy: phases limit which frames are candidates, and a scorer chooses among them.

Training draws several candidates per query. The policy trains on all of them, with weights that move from uniform
towards the scorer's choice. The scorer trains to choose the candidates on which the policy has a low error, on
demonstrations that the policy does not get queries from.
"""
import contextlib
import hashlib
import json
import math
from functools import cached_property

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..policies.blocks import orthogonal_init
from ..policies.trunks import MLP
from .base import AnchorPolicy
from .phases import PhaseTable, PhaseTracker


class AnchorScorer(nn.Module):
    """Scores a candidate from the residual, its direction and length, and the anchor observation."""

    def __init__(self, obs_dim, hidden_dim=128, hidden_depth=3):
        super().__init__()
        self.trunk = MLP(3 * obs_dim + 1, 1, hidden_dim, hidden_depth)
        self.temperature = nn.Parameter(torch.ones(1))
        self.apply(orthogonal_init)

    def restart(self, seed):
        """New starting weights that depend only on the seed."""
        device = self.temperature.device
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            self.apply(orthogonal_init)
        nn.init.ones_(self.temperature)

    def forward(self, query, anchor, scale):
        """query and anchor are normalised; `scale` turns their difference back into the original units."""
        residual = query - anchor
        length = residual.norm(dim=-1, keepdim=True)
        x = self.trunk(residual / scale, residual / (length + 1e-6), torch.log(length + 1e-6), anchor)
        return x.squeeze(-1) / self.temperature.clamp(min=0.01)


class LearnedAnchorPolicy(AnchorPolicy):
    """The anchor policy of BFP.

    phases: a phase source, see phases.py. A candidate must be in the query's phase, within a `window` (a share of
        the phase's length) around the frame that is as far into the phase as the query. None: any frame.
    phase_noise: a PhaseNoise, for the robustness test.
    demos_per_query, frames_per_demo: the candidates. With several demonstrations they all compete with each other;
        with one, only the frames of this demonstration do, and in a rollout each retrieved demonstration counts as
        much as its retrieval score says.
    random_share, num_retrieved: this share of the demonstrations is drawn at random, the others from the
        `num_retrieved` with the best goal score.
    retrieval_temperature: in a rollout, how fast the weight of a demonstration falls with its goal score.
    nearest_goal_first: among demonstrations with the same goal score, prefer the closest goal. For goals on a grid.
    max_trust: final share of the scorer in the training weights; the rest stays uniform. It grows from 0 between
        the two points of training in `trust_ramp`.
    update_every, lr, batch_size, num_noises: training of the scorer. It gets one update after this many of the policy.
        The error of the policy is an average over `num_noises` noises and times.
    min_entropy: the scorer pays for probabilities with less than this share of the highest possible entropy.
    scorer_share: share of the demonstrations that the scorer learns on. The policy gets no queries from them.
    frozen: the scorer's weights are given and fixed.
    draw_frame: in a rollout, retrieve one demonstration and draw the frame with the scorer's probabilities (Algorithm 2
        of the paper). false, as in the paper's results: take the best frame of several demonstrations.
    seed: decides which demonstrations the scorer learns on. scorer_seed: its starting weights and random draws.
    """

    def __init__(self, dataset, policy, phases=None, window=0.25, phase_noise=None, demos_per_query=4,
                 frames_per_demo=4, num_retrieved=8, random_share=0.5, retrieval_temperature=0.05,
                 nearest_goal_first=False, max_trust=0.5, trust_ramp=(0.15, 0.5), update_every=5, lr=1e-4,
                 batch_size=32, num_noises=4, min_entropy=0.6, scorer_share=0.2, frozen=False, draw_frame=False,
                 seed=0, scorer_seed=0):
        super().__init__(dataset, policy)
        self.phases, self.window, self.noise = phases, window, phase_noise
        self.demos_per_query, self.frames_per_demo = demos_per_query, frames_per_demo
        self.candidates_per_query = demos_per_query * frames_per_demo
        self.num_retrieved, self.random_share = min(num_retrieved, len(self.lengths) - 1), random_share
        self.retrieval_temperature, self.nearest_goal_first = retrieval_temperature, nearest_goal_first
        self.max_trust, self.trust_ramp, self.frozen = max_trust, trust_ramp, frozen
        self.update_every, self.batch_size, self.num_noises = update_every, batch_size, num_noises
        self.min_entropy, self.draw_frame, self.scorer_seed = min_entropy, draw_frame, scorer_seed
        self.trust, self.last_loss = 0.0, float("nan")

        # The scorer learns on demonstrations that the policy gets no queries from.
        n = len(self.lengths)
        shuffled, k = np.random.RandomState(seed).permutation(n), max(1, round(scorer_share * n))
        self.scorer_demos, self.query_demos = np.sort(shuffled[:k]), np.sort(shuffled[k:])
        if phases is not None:
            labels, progress = phases.label_demos(dataset)
            if phase_noise is not None and progress is not None:
                raise ValueError("phase noise works only with phases that are matched by time, not by progress")
            self.table = PhaseTable(labels, self.lengths, phases.num_phases, progress)
            self.tracker = PhaseTracker()
        self.scorer = AnchorScorer(policy.obs_encoder.output_dim).to(self.device)
        self.scorer.restart(scorer_seed)
        self.optimizer = torch.optim.Adam(self.scorer.parameters(), lr=lr)
        self.reset()

    # --- Scores ---------------------------------------------------------------------------------------------

    @property
    def scale(self):
        """Factor from the original units of the encoded observation to normalised ones."""
        size = self.policy.obs_encoder.output_dim
        zero, one = (self.policy.normalize_obs(torch.full((1, size), x, device=self.device)) for x in (0.0, 1.0))
        return (one - zero).abs().clamp(min=1e-6)

    def score(self, query, anchor):
        """Score of each pair of an encoded query and an encoded anchor."""
        return self.scorer(self.policy.normalize_obs(query), self.policy.normalize_obs(anchor), self.scale)

    # --- Candidates -----------------------------------------------------------------------------------------

    @cached_property
    def goal_scores(self):
        """Goal score of each demonstration (column) for the goal of each demonstration (row)."""
        return self.retrieval.scores_32bit(self.retrieval.goals, self.device).fill_diagonal_(torch.inf)

    @cached_property
    def ranking(self):
        return self.goal_scores.argsort(dim=1).cpu().numpy()

    def ranked_for(self, demo):
        """All demonstrations in the order of their goal score for the goal of `demo`."""
        if not self.nearest_goal_first:
            return self.ranking[demo]
        distance = np.linalg.norm(self.retrieval.goals - self.retrieval.goals[demo], axis=1)
        distance[demo] = np.inf
        return nearest_goal_order(self.goal_scores[demo].cpu().numpy(), distance)

    def candidates(self, demo, step):
        """Random candidate frames for each query: two arrays (B, J, M)."""
        phase = None
        if self.phases is not None:
            true_phase = self.table.label[demo, step]
            elapsed = step - self.table.start[demo, true_phase]
            phase = true_phase if self.noise is None else self.noise.phase(true_phase, self.table.num_phases)
        B, J, M = len(demo), self.demos_per_query, self.frames_per_demo
        anchor = self.draw_demos(demo, phase)
        share = np.random.rand(B, J, M)
        if phase is None:
            first, last = np.zeros_like(anchor), self.lengths[anchor] - 1
            share = np.arange(M) / M + share / M  # one from each of M equal parts
        else:
            progress = None if self.table.progress is None else self.table.progress[demo, step]
            per_anchor = (None if x is None else np.repeat(x, J) for x in (true_phase, phase, elapsed, progress))
            first, last = (x.reshape(B, J) for x in self.frame_range(anchor.reshape(-1), *per_anchor))
        frames = first[..., None] + (share * (last - first + 1)[..., None]).astype(np.int64)
        return np.repeat(anchor[..., None], M, axis=2), np.minimum(frames, last[..., None])

    def draw_demos(self, demo, phase):
        """J demonstrations for each query, half of them at random and half with a good goal score (B, J)."""
        B, J, n = len(demo), self.demos_per_query, len(self.lengths)
        anchor, at_random = np.empty((B, J), dtype=np.int64), np.random.rand(B, J) < self.random_share
        if phase is None:
            for j in range(J):
                some, others = at_random[:, j], ~at_random[:, j]
                draw = np.random.randint(n, size=some.sum())
                while (same := draw == demo[some]).any():
                    draw[same] = np.random.randint(n, size=same.sum())
                anchor[some, j] = draw
                if others.any():
                    best = np.stack([self.ranked_for(i)[:self.num_retrieved] for i in demo[others]])
                    pick = np.random.randint(self.num_retrieved, size=len(best))
                    anchor[others, j] = best[np.arange(len(best)), pick]
            return anchor
        for b in range(B):  # only demonstrations that reach the query's phase
            allowed = self.table.has(phase[b])
            allowed[demo[b]] = False
            pool = np.flatnonzero(allowed)
            if not pool.size:
                pool = np.delete(np.arange(n), demo[b])
            ranked = self.ranked_for(demo[b])
            best = ranked[allowed[ranked]][:self.num_retrieved]
            for j in range(J):
                options = pool if at_random[b, j] or not best.size else best
                anchor[b, j] = options[np.random.randint(options.size)]
        return anchor

    def frame_range(self, anchor, true_phase, phase, elapsed, progress):
        """First and last frame of each anchor demonstration that fits the query."""
        if progress is not None:
            centre = self.table.frame_at_progress(anchor, phase, progress)
        elif self.noise is not None:
            centre = self.noise.centre(self.table, anchor, true_phase, phase, elapsed)
        else:
            centre = self.table.frame_after(anchor, phase, elapsed)
        first, last = self.table.window(anchor, phase, centre, self.window)
        missing = self.table.length[anchor, phase] == 0
        return np.where(missing, 0, first), np.where(missing, self.lengths[anchor] - 1, last)

    # --- Training -------------------------------------------------------------------------------------------

    def before_step(self, step, num_steps):
        """The training weights follow the scorer more and more."""
        start, end = (share * num_steps for share in self.trust_ramp)
        self.trust = self.max_trust if step >= end else self.max_trust * max(step - start, 0) / max(1.0, end - start)

    def sample_anchors(self, query):
        demo, step = self.candidates(query["demo"], query["step"])
        demo, step, K = demo.reshape(-1), step.reshape(-1), self.candidates_per_query
        frozen = self.policy.obs_encoder.frozen
        with torch.no_grad() if frozen else contextlib.nullcontext():
            anchor = self.encode(demo, step)
            repeated = self.encode(np.repeat(query["demo"], K), np.repeat(query["step"], K))
        with torch.no_grad():
            p = self.score(repeated, anchor).view(-1, K).softmax(dim=1)
        out = self.frames(demo, step, (((1.0 - self.trust) / K + self.trust * p) * K).view(-1, 1))
        if not frozen:  # the policy uses the same encodings, which saves a second pass through the image network
            out.update(query_encoded=repeated, encoded=anchor)
        return out

    def after_step(self, step, averaged_policy):
        if not self.frozen and step % self.update_every == 0:
            self.update(averaged_policy, step)

    def logs(self):
        return {"scorer_loss": self.last_loss, "trust": self.trust}

    def update(self, policy, step):
        """One step of the scorer. Its random draws depend only on `scorer_seed` and the step."""
        with isolated_random([self.scorer_seed, step], self.device):
            demo = self.scorer_demos[np.random.randint(len(self.scorer_demos), size=self.batch_size)]
            step = self.dataset.sample_step(demo)
            anchor_demo, anchor_step = (x.reshape(-1) for x in self.candidates(demo, step))
            K = self.candidates_per_query
            repeated = np.repeat(demo, K), np.repeat(step, K)
            with torch.no_grad():
                errors = self.policy_errors(policy, demo, step, repeated, (anchor_demo, anchor_step))
                anchor, query = self.encode(anchor_demo, anchor_step), self.encode(*repeated)
            p = self.score(query, anchor).view(-1, K).softmax(dim=1)
        entropy = -(p.clamp(min=1e-12) * p.clamp(min=1e-12).log()).sum(dim=1)
        too_sure = F.relu(self.min_entropy * math.log(K) - entropy).square().mean()
        loss = (p * standardize(errors)).sum(dim=1).mean()
        self.optimizer.zero_grad()
        (loss + too_sure).backward()
        torch.nn.utils.clip_grad_norm_(self.scorer.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.last_loss = loss.item()

    def policy_errors(self, policy, demo, step, query, anchor):
        """Flow-matching error of the policy for each candidate (B, K), averaged over a few noises and times."""
        B, K = len(demo), self.candidates_per_query
        action = self.policy.normalizer["action"].normalize(self.dataset.fetch_action(demo, step))
        clean = action.repeat_interleave(K, dim=0)
        encoder = policy.obs_encoder
        pair = policy.anchor_and_residual(encoder(self.dataset.fetch_obs(*query)),
                                          encoder(self.dataset.fetch_obs(*anchor)))
        errors = torch.zeros(B * K, device=self.device)
        for _ in range(self.num_noises):  # all candidates of a query share the noise and the time
            noise = torch.randn_like(action).repeat_interleave(K, dim=0)
            t = torch.rand(B, device=self.device).repeat_interleave(K)
            out = policy.net(policy.interpolate(clean, noise, t), t, *pair)
            errors += F.mse_loss(out, policy.target(clean, noise), reduction="none").flatten(1).mean(dim=1)
        return (errors / self.num_noises).view(B, K)

    # --- Rollout --------------------------------------------------------------------------------------------

    def reset(self):
        self.progress, self.retrieved_for, self.choice = 0.0, None, None
        if self.phases is not None:
            self.phases.reset()
            self.tracker.reset()

    def observe(self, obs):
        if self.phases is None:
            return
        label, progress = self.phases.update(obs)
        self.tracker.update(label)
        if progress is not None:  # it belongs to `label`, which the tracker may not have accepted yet
            self.progress = progress if label == self.tracker.phase else float(label > self.tracker.phase)

    def retrieve(self, obs):
        """All demonstrations in the order of their goal score, and the weight of each of the best ones."""
        goal = np.asarray(obs["goal"], dtype=np.float32)
        if self.retrieved_for is None or not np.array_equal(goal, self.retrieved_for):
            scores = self.retrieval.scores_32bit(goal[None], self.device)[0].cpu().numpy()
            distance = np.linalg.norm(self.retrieval.goals.astype(np.float64) - goal.astype(np.float64), axis=1)
            self.order = nearest_goal_order(scores, distance) if self.nearest_goal_first else np.argsort(scores)
            best = scores[self.order[:self.num_retrieved]]
            weight = np.exp(-(best - best.min()) / self.retrieval_temperature)
            self.retrieved_for, self.order_weight = goal, weight / weight.sum()
        return self.order, self.order_weight

    @torch.no_grad()
    def select(self, obs, step):
        order, weight = self.retrieve(obs)
        demos = order[:len(weight)].copy()
        phase = None
        if self.phases is not None:
            true_phase, elapsed = self.tracker.phase, max(step - self.tracker.start, 0)
            phase = true_phase if self.noise is None else int(
                self.noise.phase(np.array([true_phase]), self.table.num_phases)[0])
            # Replace each demonstration that never reaches the phase by the next one that does.
            allowed = self.table.has(phase)
            spare = iter([j for j in order[len(demos):] if allowed[j]])
            demos = np.array([j if allowed[j] else next(spare, j) for j in demos])
        if self.demos_per_query > 1:
            demos, weight = demos[:self.demos_per_query], weight[:self.demos_per_query]
            weight = weight / weight.sum()
        if self.draw_frame:
            demos, weight = demos[:1], np.ones(1)
        if self.phases is not None:
            progress = None if self.table.progress is None else self.progress
            first, last = self.frame_range(demos, true_phase, phase, elapsed, progress)
        else:
            first, last = np.zeros_like(demos), self.lengths[demos] - 1
        sizes = (last - first + 1).tolist()
        demo, steps = np.repeat(demos, sizes), np.concatenate([np.arange(a, b + 1) for a, b in zip(first, last)])
        scores = self.score(self.encode_query(obs).expand(len(demo), -1), self.encode_in_chunks(demo, steps))
        if self.demos_per_query > 1 or self.draw_frame:
            prior = np.repeat(np.log(np.maximum(weight.astype(np.float64), 1e-12)), sizes)
            p = (scores + torch.as_tensor(prior, dtype=scores.dtype, device=scores.device)).softmax(dim=0)
            best = p.multinomial(1) if self.draw_frame else p.topk(1).indices
        else:  # the four best frames of each demonstration share the weight of the demonstration
            tops = [part.softmax(dim=0).topk(min(4, len(part))) for part in scores.split(sizes)]
            kept = torch.cat([top.indices + start for top, start in zip(tops, np.cumsum(sizes) - sizes)])
            share = torch.cat([top.values * float(w) for top, w in zip(tops, weight)])
            p = torch.zeros_like(scores)
            p[kept] = share / share.sum()
            best = kept[p[kept].topk(1).indices]
        best = best.cpu().numpy()
        self.choice = {"demo": demo, "step": steps, "weight": p, "best": int(best[0]), "phase": phase}
        return self.frames(demo[best], steps[best])

    def encode_in_chunks(self, demo, step, size=128):
        """In parts if the encoder reads raw images, which would not fit into memory at once."""
        if self.policy.obs_encoder.frozen:
            return self.encode(demo, step)
        return torch.cat([self.encode(demo[i:i + size], step[i:i + size]) for i in range(0, len(demo), size)])


def nearest_goal_order(scores, distance, tolerance=1e-6):
    """Order by score, then by the distance between the goals, then at random."""
    scores, distance = (np.rint(x.astype(np.float64) / tolerance) for x in (scores, distance))
    return np.lexsort((np.random.random(len(scores)), distance, scores))


def standardize(errors):
    """Subtract the median of each row and divide by its median absolute deviation."""
    centred = errors - row_median(errors)
    return centred / (row_median(centred.abs()) + 1e-8)


def row_median(x):
    x, n = x.sort(dim=1).values, x.shape[1]
    return 0.5 * (x[:, (n - 1) // 2:(n - 1) // 2 + 1] + x[:, n // 2:n // 2 + 1])


@contextlib.contextmanager
def isolated_random(key, device):
    """Random draws that depend only on `key` and leave the global generators as they were."""
    text = json.dumps(key, sort_keys=True, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
    state, device = np.random.get_state(), torch.device(device)
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        np.random.set_state(state)
