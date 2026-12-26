"""Phase rules, the table of the demonstrations' phases, the tracker of a live episode, and the phase noise."""
import numpy as np
import pytest

from bfp.anchors import PhaseNoise, RulePhases
from bfp.anchors.phases import PhaseTable, PhaseTracker
from bfp.data import Demonstrations
from domains.maniskill import phases as maniskill
from domains.mujoco_based_sim import phases as mujoco


def columns(size, **values):
    """An array (T, size) with the given columns, for example _0=[...]; the rest is zero."""
    x = np.zeros((len(next(iter(values.values()))), size))
    for name, column in values.items():
        x[:, int(name[1:])] = column
    return x


def repeated(row, n):
    return np.tile(np.asarray(row, dtype=float), (n, 1))


# --- Rules ------------------------------------------------------------------------------------------------------

def test_push_cube():
    goal = repeated([0.3, 0, 0], 6)
    for rule, descend, travel, radius in (
            (mujoco.push_cube_d0(), 0.015, 0.01, 0.05), (mujoco.push_cube_d1(), 0.0175, 0.045, 0.04)):
        e = 1e-4
        x = [0, 0, travel - e, travel + e, 0.3 - radius - e, 0.3 - radius + e]
        assert rule({"proprio": columns(4, _0=x), "goal": goal}).tolist() == [0, 0, 0, 1, 1, 2]
        z = [0.2, 0.2, 0.2 - descend + e, 0.2 - descend - e, 0.2, 0.2]
        assert rule({"proprio": columns(4, _2=z), "goal": goal}).tolist() == [0, 0, 0, 1, 0, 0]


def test_push_cube_from_the_full_state():
    hand = columns(3, _0=[0, 0.05, 0.07, 0.07, 0.07])
    cube = columns(7, _0=[0.1, 0.1, 0.1, 0.12, 0.26])
    got = mujoco.PushCubeState()({"proprio": hand, "object": cube, "goal": repeated([0.3, 0, 0], 5)})
    assert got.tolist() == [0, 0, 1, 1, 2]


@pytest.mark.parametrize("rule, flexion, lift, radius", [(mujoco.relocate_d0(), 0.2, 0.025, 0.14),
                                                         (mujoco.relocate_d1(), 0.25, 0.04, 0.13)])
def test_relocate(rule, flexion, lift, radius):
    # Arm joints that put the palm at a wanted place.
    M = rule.palm_map
    palm = np.array([[0, 0, 0], [0, 0, 0], [0, 0, lift - 1e-3], [0, 0, lift + 1e-3], [0, 0, 0.5 - radius + 1e-3]])
    arm = np.linalg.lstsq(M[:6].T, (palm - M[6]).T, rcond=None)[0].T
    fingers = np.array([0, flexion - 1e-3, flexion + 1e-3, flexion + 1e-3, flexion + 1e-3])
    obs = {"proprio": np.hstack([arm, repeated(np.ones(24), 5) * fingers[:, None]]), "goal": repeated([0, 0, 0.5], 5)}
    assert rule(obs).tolist() == [0, 0, 1, 1, 3]  # heights count from the first grasp, the third frame
    obs["proprio"][2, :6] = arm[0]
    assert rule(obs).tolist() == [0, 0, 1, 2, 3]
    obs["goal"][4, 2] += 2e-3  # now just too far from the goal
    assert rule(obs).tolist() == [0, 0, 1, 2, 2]
    obs["proprio"][:, 6:] = 0
    assert rule(obs).tolist() == [0] * 5


def test_relocate_from_the_full_state():
    ball = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.02], [0, 0, 0.04], [0, 0, 0.41]])
    palm = ball + [[0.09, 0, 0], [0.07, 0, 0], [0, 0, 0], [0.09, 0, 0], [0, 0, 0]]
    got = mujoco.RelocateState()({"object": np.hstack([ball, palm]), "goal": repeated([0, 0, 0.5], 5)})
    assert got.tolist() == [0, 1, 1, 2, 3]


def test_pick_cube():
    holding, height = [1, 0, 1, 1, 1, 0], [0.1, 0, 0, 0.019, 0.021, 0.3]
    got = maniskill.PickCube()({"proprio": columns(8, _0=holding, _3=height), "goal": repeated([0, 0, 0.32], 6)})
    assert got.tolist() == [0, 0, 1, 1, 2, 3]  # the grasp in the first frame does not count
    cube = columns(7, _2=[0, 0, 0, 0.019, 0.021, 0.3], _3=[1] * 6)
    obs = {"proprio": columns(8, _0=holding), "object": cube, "goal": repeated([0, 0, 0.32], 6)}
    assert maniskill.PickCubeState()(obs).tolist() == [0, 0, 1, 1, 2, 3]


def test_stack_cube():
    goal = repeated([0.3, 0, 0], 7)
    proprio = columns(8, _0=[1, 0, 1, 1, 1, 1, 0], _1=[0, 0, 0, 0, 0.27, 0.3, 0.3], _3=[0, 0, 0, 0.03, 0.1, 0.05, 0.2])
    assert maniskill.StackCube()({"proprio": proprio, "goal": goal}).tolist() == [0, 0, 1, 2, 3, 3, 4]
    proprio[5, 3] = 0.1  # it lets go without ever being low enough
    assert maniskill.StackCube()({"proprio": proprio, "goal": goal}).tolist() == [0, 0, 1, 2, 3, 3, 0]
    cube = columns(7, _0=[0, 0, 0, 0, 0.28, 0.3, 0.3], _2=[0, 0, 0, 0.03, 0.1, 0.05, 0.04], _3=[1] * 7)
    obs = {"proprio": columns(8, _0=[1, 0, 1, 1, 1, 1, 0]), "object": cube, "goal": goal}
    assert maniskill.StackCubeState()(obs).tolist() == [0, 0, 1, 2, 3, 3, 4]
    assert obs["goal"][0].tolist() == [0.3, 0, 0]  # the observation stays as it is


# --- Phase sources ----------------------------------------------------------------------------------------------

class Threshold:
    names = ("low", "middle", "high")
    inputs = ("x",)

    def __call__(self, obs):
        return (obs["x"][:, 0] > 1).astype(int) + (obs["x"][:, 0] > 2)


def test_rule_phases_never_go_back():
    phases, x = RulePhases(Threshold()), np.array([[0.0], [1.5], [0.0], [2.5], [1.5]])
    dataset = Demonstrations([4, 4], np.zeros((8, 1)), {"unused": np.zeros((10, 1)), "x": np.concatenate([x, x - 1])},
                             parts=["unused"])
    labels, progress = phases.label_demos(dataset)  # also of the observation after the last action
    assert [y.tolist() for y in labels] == [[0, 1, 1, 2, 2], [0, 0, 0, 1, 1]]
    assert progress is None and phases.num_phases == 3
    for _ in range(2):  # step by step gives the same, also in a second episode
        assert [phases.update({"x": row, "unused": None})[0] for row in x] == [0, 1, 1, 2, 2]
        phases.reset()



# --- Table ------------------------------------------------------------------------------------------------------

def table(progress=None):
    return PhaseTable([[0, 0, 0, 1, 1, 2, 2, 2, 2, 2], [0, 0, 2, 2, 2, 2]], [10, 5], 3, progress)


def test_table():
    t = table()
    assert t.start.tolist() == [[0, 3, 5], [0, -1, 2]] and t.length.tolist() == [[3, 2, 5], [2, 0, 3]]
    assert t.label[1].tolist() == [0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
    assert t.has(1).tolist() == [True, False] and t.has(2).all()
    assert t.frame_after(np.array([0, 0, 1]), np.array([2, 2, 2]), np.array([1, 9, 9])).tolist() == [6, 9, 4]


@pytest.mark.parametrize("labels, lengths", [([[0, 1, 0]], [3]), ([[0, 1]], [3]), ([[0, 0, 0, 1, 1]], [3]),
                                             ([[0, 1, 2]], [3]), ([[-1, 0, 1]], [3])])
def test_table_refuses_wrong_labels(labels, lengths):
    with pytest.raises(ValueError, match="demonstration 0"):
        PhaseTable(labels, lengths, 2)


def test_window_stays_in_its_phase():
    labels = [[0] * 10 + [1] * 21]
    t = PhaseTable(labels, [31], 2)
    zero = np.zeros(4, dtype=int)
    first, last = t.window(zero, zero + 1, np.array([20, 10, 30, 99]), 0.25)
    assert first.tolist() == [15, 10, 25, 25] and last.tolist() == [25, 15, 30, 30]
    first, last = t.window(zero, zero, zero + 5, 0.0)
    assert (first == 5).all() and (last == 5).all()


def test_frame_at_progress():
    t = table([[0, 0.5, 1, 0, 1, 0, 0.2, 0.4, 0.6, 1], [0, 1, 0, 0.5, 1]])
    ask = lambda demo, phase, u: t.frame_at_progress(np.array([demo]), np.array([phase]), np.array([u]))[0]
    assert [ask(0, 2, u) for u in (0, 0.2, 0.21, 0.6, 0.99, 1)] == [5, 6, 7, 8, 9, 9]
    assert ask(0, 0, 0.5) == 1 and ask(1, 2, 0.4) == 3
    t = table([[0, 0.5, 0.6, 0, 1, 0, 0.2, 0.4, 0.6, 1], [0, 1, 0, 0.5, 0.7]])
    assert ask(0, 0, 0.9) == 2 and ask(1, 2, 0.9) == 4  # nothing is that far: the last frame of the phase
    assert t.progress[1, 5:] == pytest.approx(0.7)


# --- Tracker ----------------------------------------------------------------------------------------------------

def track(labels):
    tracker, seen = PhaseTracker(), []
    for label in labels:
        tracker.update(label)
        seen.append((tracker.phase, tracker.start))
    return seen


def test_tracker_needs_three_equal_votes():
    assert track([0, 1, 1, 1, 1])[-3:] == [(0, 0), (1, 1), (1, 1)]  # the phase started at the first vote
    assert track([1, 1, 0, 1, 1])[-1] == (0, 0)
    assert track([1, 2, 1, 2, 1, 2])[-1] == (0, 0)
    assert track([1, 2, 2, 2])[-1] == (2, 1)


def test_tracker_can_go_back_by_one_phase():
    assert track([1, 1, 1, 0, 0, 0])[-2:] == [(1, 0), (0, 5)]
    assert track([1, 1, 1, 0, 0, 1, 0, 0])[-1] == (1, 0)
    assert track([2, 2, 2, 0, 0, 0, 0])[-1] == (2, 0)  # two phases back is ignored
    assert track([2, 2, 2, 1, 1, 1])[-1] == (1, 5)


# --- Noise ------------------------------------------------------------------------------------------------------

def test_noise_changes_the_phase_as_often_as_asked():
    noise, phase = PhaseNoise(0.0, 0.3), np.full(20000, 1)
    got = noise.phase(phase, 3)
    assert np.mean(got != 1) == pytest.approx(0.3, abs=0.01) and np.mean(got == 2) == pytest.approx(0.15, abs=0.01)
    assert set(noise.phase(np.zeros(1000, dtype=int), 3)) == {0, 1}
    assert (PhaseNoise(0.0, 0.0).phase(phase, 3) == 1).all()


def test_noise_draws_nothing_for_a_part_that_is_off():
    t, one = PhaseTable([[0] * 11 + [1] * 21], [32], 2), np.array([1])
    noise, untouched = PhaseNoise(0.0, 0.0, seed=3), np.random.RandomState(3)
    noise.phase(one, 2), noise.centre(t, one - 1, one, one, one)
    assert noise.random.rand() == untouched.rand()


def test_noise_keeps_the_relative_position_and_shifts_it():
    t = PhaseTable([[0] * 11 + [1] * 21], [32], 2)
    n = 20000
    demo, old, new = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.ones(n, dtype=int)
    centre = PhaseNoise(0.0, 1.0).centre(t, demo, old, new, np.full(n, 5))
    assert (centre == 21).all()  # half of phase 0 -> half of phase 1
    shift = PhaseNoise(0.5, 1.0).centre(t, demo, old, new, np.full(n, 5)) - 21
    assert np.std(shift) == pytest.approx(0.5 * 21, rel=0.03) and abs(np.mean(shift)) < 0.3
