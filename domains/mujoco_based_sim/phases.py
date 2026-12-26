"""Phases of the MuJoCo tasks. RotatePen has none.

PushCube and Relocate are the rules of Table 8. They read the robot's own state and the goal, which every policy sees.
PushCubeState and RelocateState read the object's position, for policies that observe the full state.
"""
import numpy as np

NEAR = np.linalg.norm


class PushCube:
    names = ("reach", "push", "done")
    inputs = ("proprio", "goal")

    def __init__(self, descend, travel, goal_radius):
        self.descend, self.travel, self.goal_radius = descend, travel, goal_radius

    def __call__(self, obs):
        hand, goal = (obs[k].astype(np.float64)[:, :3] for k in self.inputs)
        pushing = (hand[0, 2] - hand[:, 2] > self.descend) | (NEAR(hand[:, :2] - hand[0, :2], axis=1) > self.travel)
        done = NEAR(hand[:, :2] - goal[:, :2], axis=1) <= self.goal_radius
        return np.where(done, 2, np.where(pushing, 1, 0))


class Relocate:
    names = ("reach", "grasp", "carry", "done")
    inputs = ("proprio", "goal")

    def __init__(self, flexion, lift, goal_radius, palm_map):
        self.flexion, self.lift, self.goal_radius = flexion, lift, goal_radius
        self.palm_map = np.asarray(palm_map)  # (7, 3): palm position from the six arm joints and a constant

    def __call__(self, obs):
        joints, goal = (obs[k].astype(np.float64) for k in self.inputs)
        palm = np.concatenate([joints[:, :6], np.ones((len(joints), 1))], axis=1) @ self.palm_map
        grasped = joints[:, 6:].mean(axis=1) > self.flexion
        first = np.argmax(grasped) if grasped.any() else -1
        lifted = palm[:, 2] - palm[first, 2] > self.lift
        near = NEAR(palm - goal, axis=1) <= self.goal_radius
        return np.where(grasped & near, 3, np.where(grasped & lifted, 2, np.where(grasped, 1, 0)))


class PushCubeState:
    names = PushCube.names
    inputs = ("proprio", "object", "goal")

    def __call__(self, obs):
        hand, cube, goal = (obs[k].astype(np.float32)[:, :3] for k in self.inputs)
        pushing = (NEAR(cube[:, :2] - cube[:1, :2], axis=1) > 0.01) | (NEAR(hand - cube, axis=1) <= 0.04)
        done = NEAR(cube[:, :2] - goal[:, :2], axis=1) <= 0.05
        return np.where(done, 2, np.where(pushing, 1, 0))


class RelocateState:
    names = Relocate.names
    inputs = ("object", "goal")

    def __call__(self, obs):
        both, goal = (obs[k].astype(np.float32) for k in self.inputs)
        ball, palm = both[:, :3], both[:, 3:6]
        reached = NEAR(palm - ball, axis=1) <= 0.08
        lifted = ball[:, 2] - ball[0, 2] > 0.03
        done = NEAR(ball - goal[:, :3], axis=1) < 0.10
        return np.where(done, 3, np.where(lifted, 2, np.where(reached, 1, 0)))


def push_cube_d0():
    return PushCube(descend=0.015, travel=0.01, goal_radius=0.05)


def push_cube_d1():
    return PushCube(descend=0.0175, travel=0.045, goal_radius=0.04)


# Least-squares fits of the palm position on the demonstrations; 6 mm error.
PALM_MAP_D0 = [
    [-0.9892707695550864, 0.08612885194608495, 0.015650077654777456],
    [-0.031438223296358765, -0.57315864263432, -0.3158416015029714],
    [-0.002559097875131655, 0.9873595048907553, 0.02555615794916922],
    [-0.005838812442075592, -0.024043393354926636, -0.46571428576088725],
    [-0.498499282653857, 0.07422757896231631, 0.01124229786591013],
    [-0.048175369690793876, -0.06740303920339091, 0.08321546385816256],
    [-0.013034406764839648, -0.18920942087167256, 0.15161949586428786],
]
PALM_MAP_D1 = [
    [-1.0170075502544482, 0.05868187552554731, -0.010051734900109814],
    [0.06460399046013626, -0.5157062576420183, 0.7257816601482042],
    [-0.007279673942992241, 0.9890657452558189, 0.013038384010595675],
    [-0.019189096175783335, -0.029751269321420474, -0.48629525522625],
    [-0.4934134732383486, 0.060914876891957404, 0.015620907837922872],
    [-0.08613126851022307, -0.09142562138347439, 0.022405034016456053],
    [-0.010405779661280921, -0.19290747038269523, 0.15068802634422646],
]


def relocate_d0():
    return Relocate(flexion=0.2, lift=0.025, goal_radius=0.14, palm_map=PALM_MAP_D0)


def relocate_d1():
    return Relocate(flexion=0.25, lift=0.04, goal_radius=0.13, palm_map=PALM_MAP_D1)
