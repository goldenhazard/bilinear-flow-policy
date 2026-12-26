"""PushCube, Relocate and RotatePen in MuJoCo."""
import copy
import sys
from pathlib import Path

import numpy as np

from bfp.rollout import Environment, Observation

from .visual_shift import VisualShift

IMAGE_SIZE = 224
sys.path.append(str(Path(__file__).resolve().parents[2] / "third_party"))  # metaworld, mj_envs and mjrl


class MuJoCoTask(Environment):
    """parts: where the named parts of an observation are in the simulator's flat observation.

    demo_goals: for CTA from images, whose goal is an image. true, as in the paper: the last frame of a demonstration
        with the goal of the episode (`matched_goal_frame` in a condition). false: the finished scene, with the robot at
        its start.
    """
    parts, shift, demo_goals = {}, None, False

    def change_scenes(self, kind, **scene):
        """Let each episode look different from the demonstrations. kind: see visual_shift.py, None for no change."""
        self.shift = VisualShift(kind, self.sim, **scene) if kind else None

    def observation(self, flat):
        flat = np.asarray(flat)
        return Observation({name: flat[part] for name, part in self.parts.items()}, self.render)

    def goal_observation(self, cameras=()):
        if not self.demo_goals:
            return self.finished_scene(cameras)
        frame = self.condition.get("matched_goal_frame", {})
        missing = [camera for camera in cameras or ["any camera"] if camera not in frame]
        if missing:
            raise ValueError(f"demo_goals=true, but there are no frames of {', '.join(missing)} for this policy in "
                             f"matched_goal_frame of episode {self.condition.get('number')}")
        if not np.allclose(frame["goal"], self.condition["goal"], rtol=0, atol=1e-6):
            raise ValueError(f"the goal in the frame is {frame['goal']} instead of {self.condition['goal']}")
        return Observation(frame, self.render)

    def finished_scene(self, cameras=()):
        """An observation with the object at the goal and the robot at its start. The simulator stays as it is."""
        raise NotImplementedError

    @property
    def sim(self):
        return self.env.sim


class PushCube(MuJoCoTask):
    """Metaworld's push-v2: push a cube to a goal on the table. D0 always starts from the same place, D1 does not.

    Actions: movement of the hand (x, y, z) and the gripper. proprio: position of the hand and opening of the gripper.
    """
    horizon = 100
    parts = {"proprio": slice(0, 4), "object": slice(4, 7), "goal": slice(36, 39)}

    def __init__(self, seed=0, visual_shift=None, demo_goals=False):
        from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE

        self.demo_goals = demo_goals
        self.env = ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE["push-v2-goal-observable"](seed=seed)
        self.env.random_init = self.env._freeze_rand_vec = False
        self.action_low, self.action_high = self.env.action_space.low, self.env.action_space.high
        self.height = float(self.env.obj_init_pos[2])
        self.change_scenes(visual_shift, object_geom="objGeom", camera="corner",
                           free_areas=[((0.36, 0.52), (0.30, 0.85)), ((-0.52, -0.36), (0.30, 0.85))])

    def reset(self, condition):
        """condition: `object` (x, y) and `goal` (x, y, z)."""
        if self.shift:
            self.shift.start_episode(condition["number"])
        self.condition = condition
        self.env.reset()
        self.goal = np.asarray(condition["goal"], dtype=np.float64)
        return self.observation(self.place(condition["object"]))

    def place(self, position):
        x, y = position[:2]
        flat = self.env.reset_model_ood(obj_pos=np.array([x, y, self.height]), goal_pos=self.goal)[0]
        if not np.allclose(flat[4:6], (x, y), rtol=0, atol=1e-6):
            raise RuntimeError(f"the cube is at {flat[4:6]} instead of {(x, y)}")
        # Metaworld moves the goal marker only in the next step, but the first image should already show it.
        marker = self.env.model.site_name2id("goal")
        self.env.model.site_pos[marker] = self.env.data.site_xpos[marker] = self.env._target_pos
        return flat

    def step(self, action):
        flat, reward, _, info = self.env.step(action)
        return self.observation(flat), reward, info["success"] >= 1.0

    def render(self, camera):
        return self.sim.render(IMAGE_SIZE, IMAGE_SIZE, mode="offscreen", camera_name=camera)

    def finished_scene(self, cameras=()):
        env, names = self.env, ("goal", "_target_pos", "init_config", "obj_init_pos", "num_resets", "curr_path_length",
                                "_prev_obs")
        before = copy.deepcopy({name: getattr(env, name) for name in names})
        qpos, qvel, sites = env.data.qpos.ravel().copy(), env.data.qvel.ravel().copy(), env.model.site_pos.copy()
        obs = self.observation(np.copy(self.place(self.goal)))
        for camera in cameras:
            obs[camera] = self.render(camera)
        env.model.site_pos[:] = sites
        env.set_state(qpos, qvel)
        for name, value in before.items():
            setattr(env, name, value)
        return obs


class Relocate(MuJoCoTask):
    """Adroit's relocate: a hand with 24 joints brings a ball to a goal in the air.

    D0 always starts from the same place, D1 does not. proprio: the joints. object: positions of ball and palm.
    """
    horizon = 200
    parts = {"proprio": slice(0, 30), "object": slice(30, 36), "goal": slice(36, 39)}

    def __init__(self, visual_shift=None, demo_goals=False):
        import mj_envs  # noqa: F401  registers the task
        from mjrl.utils.gym_env import GymEnv

        self.demo_goals = demo_goals
        self.gym = GymEnv("relocate-v0")
        self.env = self.gym.env.unwrapped
        self.env.relative_positions = self.env.sample_start = self.env.sample_goal = False
        self.action_low, self.action_high = self.gym.action_space.low, self.gym.action_space.high
        self.change_scenes(visual_shift, object_geom="sphere", camera="view_1",
                           free_areas=[((0.33, 0.42), (-0.30, 0.42)), ((-0.42, -0.33), (-0.30, 0.42)),
                                       ((-0.30, 0.30), (0.33, 0.42))])

    def reset(self, condition):
        """condition: `goal` (x, y, z), and for D1 `object` (x, y)."""
        if self.shift:
            self.shift.start_episode(condition["number"])
        self.condition = condition
        self.env.obj_fixed = np.asarray(condition.get("object", (0, 0)), dtype=np.float64)[:2]
        self.env.goal_fixed = self.goal = np.asarray(condition["goal"], dtype=np.float64)
        obs = self.observation(self.gym.reset())
        if not np.allclose(obs["goal"], self.goal):
            raise RuntimeError(f"the goal is {obs['goal']} instead of {self.goal}")
        return obs

    def step(self, action):
        flat, reward, _, info = self.gym.step(action)
        return self.observation(flat), reward, bool(info["goal_achieved"])

    def render(self, camera):
        """camera: "free" for the simulator's default view, or a camera of the scene, such as "view_1"."""
        name = None if camera == "free" else camera
        image = self.sim.render(IMAGE_SIZE, IMAGE_SIZE, mode="offscreen", camera_name=name)
        return np.ascontiguousarray(image[::-1, ::-1] if name is None else image[::-1])

    def finished_scene(self, cameras=()):
        env = self.env
        qpos, qvel = env.data.qpos.ravel().copy(), env.data.qvel.ravel().copy()
        ball, marker = env.model.body_pos[env.obj_bid], env.model.site_pos[env.target_obj_sid]
        before = ball.copy(), marker.copy()
        ball[:] = marker[:] = self.goal
        env.sim.forward()
        obs = self.observation(np.copy(env.get_obs()))
        for camera in cameras:
            obs[camera] = self.render(camera)
        env.set_state(qpos, qvel)
        ball[:], marker[:] = before
        env.sim.forward()
        return obs


class RotatePen(MuJoCoTask):
    """Adroit's pen: turn a pen in the hand until it points in the direction of the goal, which is given as angles."""
    horizon = 100
    parts = {"proprio": slice(0, 27), "object": slice(27, 45)}

    def __init__(self, demo_goals=False):
        import gym
        import mj_envs  # noqa: F401  registers the task

        self.demo_goals = demo_goals
        self.gym = gym.make("pen-v0")
        self.env = self.gym.unwrapped
        size = self.gym.action_space.shape[0]
        self.action_low, self.action_high = np.full(size, -3.0, np.float32), np.full(size, 3.0, np.float32)

    def observation(self, flat):
        obs = super().observation(flat)
        obs["goal"] = self.goal.copy()
        return obs

    def reset(self, condition):
        """condition: `goal`, three angles."""
        self.condition = condition
        self.gym.reset()
        self.goal = np.asarray(condition["goal"], dtype=np.float64)[:3]
        self.show_goal()
        return self.observation(self.env.get_obs())

    def show_goal(self):
        from mj_envs.utils.quatmath import euler2quat

        self.env.model.body_quat[self.env.target_obj_bid] = euler2quat(self.goal)
        self.sim.forward()

    def step(self, action):
        flat, reward, _, info = self.gym.step(action)
        return self.observation(flat), reward, bool(info["goal_achieved"])

    def render(self, camera):
        return np.flipud(self.sim.render(IMAGE_SIZE, IMAGE_SIZE, mode="offscreen", camera_name=camera)).copy()

    def finished_scene(self, cameras=()):
        env = self.env
        qpos, qvel = env.data.qpos.ravel().copy(), env.data.qvel.ravel().copy()
        self.sim.forward()
        self.turn_pen((env.data.site_xpos[env.tar_t_sid] - env.data.site_xpos[env.tar_b_sid]) / env.tar_length)
        obs = self.observation(np.copy(env.get_obs()))
        for camera in cameras:
            obs[camera] = self.render(camera)
        env.set_state(qpos, qvel)
        self.sim.forward()
        return obs

    def turn_pen(self, direction):
        env = self.env

        def set_angles(angles):  # the last three joints hold the pen
            env.set_state(np.concatenate([env.data.qpos[:-3], angles]), env.data.qvel.copy())
            self.sim.forward()

        set_angles(np.zeros(3))
        rotation = env.data.body_xmat[env.obj_bid].reshape(3, 3)
        x, y, z = rotation.T @ (direction / np.linalg.norm(direction))
        set_angles(np.array([np.arctan2(-y, z), np.arctan2(x, np.hypot(y, z)), 0.0]))
