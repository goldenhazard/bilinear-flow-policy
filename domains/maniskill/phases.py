"""Phases of the ManiSkill tasks.

PickCube and StackCube are the rules of Table 8. They read the robot's own state (is it holding something, position of
the gripper) and the goal, which every policy sees. PickCubeState and StackCubeState read the cube's position, for
policies that observe it.
"""
import numpy as np

NEAR = np.linalg.norm


class PickCube:
    names = ("reach", "grasp", "carry", "done")
    inputs = ("proprio", "goal")

    def __call__(self, obs):
        proprio, goal = (obs[k].astype(np.float64) for k in self.inputs)
        holding, hand = proprio[:, 0] > 0.5, proprio[:, 1:4]
        holding[0] = False  # the simulator reports a grasp in the frame after a reset
        done = NEAR(hand - goal, axis=1) <= 0.025
        return np.where(done, 3, np.where(holding & lifted(hand, holding), 2, np.where(holding, 1, 0)))


class StackCube:
    names = ("reach", "grasp", "carry", "place", "done")
    inputs = ("proprio", "goal")

    def __call__(self, obs):
        proprio, goal = (obs[k].astype(np.float64) for k in self.inputs)
        holding, hand = proprio[:, 0] > 0.5, proprio[:, 1:4]
        holding[0] = False
        above = holding & (NEAR(hand[:, :2] - goal[:, :2], axis=1) <= 0.035)
        placed = above & (np.abs(hand[:, 2] - goal[:, 2] - 0.04) <= 0.02)
        done = np.maximum.accumulate(placed) & ~holding
        carrying = holding & lifted(hand, holding)
        return np.where(done, 4, np.where(above, 3, np.where(carrying, 2, np.where(holding, 1, 0))))


def lifted(hand, holding):
    """Has the gripper risen by 2 cm since the first grasp?"""
    first = np.argmax(holding) if holding.any() else -1
    return hand[:, 2] - hand[first, 2] > 0.02


class PickCubeState:
    names = PickCube.names
    inputs = ("proprio", "object", "goal")

    def __call__(self, obs):
        proprio, cube, goal = (obs[k].astype(np.float32) for k in self.inputs)
        cube, holding = cube[:, :3], proprio[:, 0] > 0.5
        holding[0] = False
        carrying = holding & (cube[:, 2] - cube[0, 2] > 0.02)
        done = NEAR(cube - goal, axis=1) <= 0.025
        return np.where(done, 3, np.where(carrying, 2, np.where(holding, 1, 0)))


class StackCubeState:
    names = StackCube.names
    inputs = ("proprio", "object", "goal")

    def __call__(self, obs):
        proprio, cube, goal = (obs[k].astype(np.float32) for k in self.inputs)
        cube, holding = cube[:, :3], proprio[:, 0] > 0.5
        goal = goal + np.array([0.0, 0.0, 0.04], dtype=np.float32)  # on top of the other cube
        holding[0] = False
        above = NEAR(cube[:, :2] - goal[:, :2], axis=1) <= np.sqrt(2) * 0.02 + 0.005
        done = above & (np.abs(cube[:, 2] - goal[:, 2]) <= 0.005) & ~holding
        carrying = holding & (cube[:, 2] - cube[0, 2] > 0.02)
        return np.where(done, 4, np.where(holding & above, 3, np.where(carrying, 2, np.where(holding, 1, 0))))
