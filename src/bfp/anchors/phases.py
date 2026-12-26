"""Which phase of the task a frame is in, and which anchor frames fit it.

A phase source labels the demonstrations before training and the live episode during a rollout:

    RulePhases(rule)            a hand-written rule per task, see domains/*/phases.py
    EstimatedPhases(...)        labels of an estimator that sees the images, see estimators.py

`PhaseTable` stores the labels of the demonstrations and answers "which frames of demonstration j match this query?".
"""
import numpy as np


class RulePhases:
    """Labels from a rule: `rule(obs)` gets all frames of an episode so far and labels each of them.

    A later phase never goes back to an earlier one, so labels are accumulated with a running maximum.
    """

    def __init__(self, rule):
        self.rule = rule
        self.num_phases = len(rule.names)
        self.reset()

    def label(self, obs):
        return np.maximum.accumulate(self.rule({k: np.asarray(obs[k]) for k in self.rule.inputs}))

    def label_demos(self, dataset):
        """Labels of all observations of each demonstration, and their progress within the phase."""
        return [self.label(dataset.obs_of(j, self.rule.inputs)) for j in range(len(dataset))], None

    def reset(self):
        self.seen = {k: [] for k in self.rule.inputs}

    def update(self, obs):
        """Label of the newest frame of a rollout, and its progress within the phase (unknown for a rule)."""
        for k, frames in self.seen.items():
            frames.append(np.asarray(obs[k], dtype=np.float32))
        return int(self.label({k: np.stack(v) for k, v in self.seen.items()})[-1]), None


class PhaseTable:
    """The phases of all demonstrations.

    label (N, T)                 phase of every frame; short demonstrations repeat their last label
    start, length (N, phases)    where each phase begins and how long it lasts; -1 and 0 if it never happens
    """

    def __init__(self, labels, lengths, num_phases, progress=None):
        N, T = len(labels), max(lengths)
        self.num_phases = num_phases
        self.lengths = np.asarray(lengths)
        self.label = np.zeros((N, T), dtype=np.int64)
        self.progress = None if progress is None else np.zeros((N, T), dtype=np.float32)
        self.start = np.full((N, num_phases), -1)
        self.length = np.zeros((N, num_phases), dtype=np.int64)
        labels = [np.asarray(x) for x in labels]
        for j, n in enumerate(lengths):
            # A demonstration may have one more observation than actions.
            if not 0 <= len(labels[j]) - n <= 1 or np.any(np.diff(labels[j]) < 0):
                raise ValueError(f"demonstration {j}: {len(labels[j])} labels for {n} steps, or labels go back")
            if labels[j][0] < 0 or labels[j][-1] >= num_phases:
                raise ValueError(f"demonstration {j}: labels outside of 0 to {num_phases - 1}")
            self.label[j, :n], self.label[j, n:] = labels[j][:n], labels[j][n - 1]
            if progress is not None:
                self.progress[j, :n], self.progress[j, n:] = progress[j][:n], progress[j][n - 1]
            for phase in range(num_phases):
                frames = np.flatnonzero(labels[j][:n] == phase)
                if frames.size:
                    self.start[j, phase], self.length[j, phase] = frames[0], frames.size

    def has(self, phase):
        """Which demonstrations reach the phase (N,)."""
        return self.length[:, phase] > 0

    def frame_after(self, demo, phase, elapsed):
        """The frame `elapsed` steps after the phase began, or the last frame of the phase."""
        return self.start[demo, phase] + np.minimum(elapsed, np.maximum(self.length[demo, phase], 1) - 1)

    def frame_at_progress(self, demo, phase, progress):
        """The first frame of the phase that is at least as far as `progress` (0 to 1)."""
        demo, phase, progress = np.broadcast_arrays(demo, phase, progress)
        frames = np.empty(demo.shape, dtype=np.int64)
        for i, (j, f, u) in enumerate(zip(demo.flat, phase.flat, progress.flat)):
            first, n = max(self.start[j, f], 0), max(self.length[j, f], 1)
            reached = self.progress[j, first:first + n].astype(np.float64) * SHRINK >= u * SHRINK - 1e-9
            frames.flat[i] = first + (np.argmax(reached) if reached.any() else n - 1)
        return frames

    def window(self, demo, phase, centre, width):
        """First and last frame of the phase that are within `width` times its length of the centre."""
        first, n = self.start[demo, phase], np.maximum(self.length[demo, phase], 1)
        last = first + n - 1
        centre, half = np.clip(centre, first, last), np.floor(width * (n - 1)).astype(np.int64)
        return np.maximum(first, centre - half), np.minimum(last, centre + half)


SHRINK = 1.0 - 1e-6  # keeps the end of one phase below the start of the next when progress values are compared


class PhaseTracker:
    """The phase of a live episode. A change counts after three equal votes in a row, which ignores short glitches."""
    PATIENCE = 3

    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = self.start = self.step = 0
        self.candidate = self.votes = self.votes_back = 0

    def update(self, label):
        if label > self.phase:
            self.votes = self.votes + 1 if label == self.candidate else 1
            self.candidate = label
            if self.votes == self.PATIENCE:
                self.phase, self.start = label, self.step - self.PATIENCE + 1
                self.votes = self.candidate = self.votes_back = 0
        else:
            self.votes = self.candidate = 0
            self.votes_back = self.votes_back + 1 if label == self.phase - 1 else 0
            if self.votes_back == self.PATIENCE:
                self.phase, self.start, self.votes_back = self.phase - 1, self.step, 0
        self.step += 1


class PhaseNoise:
    """Makes the phase estimate worse on purpose, to measure how much the policy depends on it (Table 13).

    With probability `flip` the phase becomes a neighbouring one. The centre of each window then moves by a normal
    random number with a standard deviation of `sigma` times the length of the phase. The random numbers are its own and
    go on from one evaluation to the next.
    """

    def __init__(self, sigma, flip, seed=0):
        self.sigma, self.flip = sigma, flip
        self.random = np.random.RandomState(seed)

    def phase(self, phase, num_phases):
        if not self.flip or not (flipped := self.random.rand(len(phase)) < self.flip).any():
            return phase
        step = np.where(self.random.rand(len(phase)) < 0.5, -1, 1)
        return np.clip(phase + step * flipped, 0, num_phases - 1)

    def centre(self, table, demo, phase, noisy_phase, elapsed):
        """The same relative position in the noisy phase as `elapsed` in the true one, plus the random shift."""
        old, new = (np.maximum(table.length[demo, p] - 1, 0) for p in (phase, noisy_phase))
        centre = table.start[demo, noisy_phase] + np.rint(
            np.minimum(elapsed, old) / np.maximum(old, 1) * new).astype(np.int64)
        if not self.sigma:
            return centre
        shift = self.random.normal(0.0, self.sigma * np.maximum(table.length[demo, noisy_phase], 1.0))
        return centre + np.rint(shift).astype(np.int64)
