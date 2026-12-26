"""Scenes that look different from those of the demonstrations: Table 17.

Only the images change, not the physics or the numbers in an observation. The kinds and their ranges come from the
COLOSSEUM benchmark (Pumacay et al., 2024).
"""
import numpy as np

# COLOSSEUM's colors without the two greens, because the marker of the goal is green
COLORS = ((1, 0, 0), (.5, 0, 0), (0, 0, 1), (0, 0, .5), (1, 1, 0), (0, 1, 1), (1, 0, 1), (.75, .75, .75), (.5, .5, .5),
          (1, .5, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5), (0, .5, 1), (.5, 0, 1), (1, 0, .5), (0, 0, 0), (1, 1, 1))
KINDS = ("object_color", "light_color", "camera_pose", "distractors")
SHAPES = ("box", "cylinder", "sphere")


class VisualShift:
    """Changes the scene of a MuJoCo simulator anew for each episode.

    kind: one of KINDS. Distractors are two more objects on the table.
    object_geom: name of the object that the robot moves. camera: name of the camera of the policy.
    free_areas: list of ((x_min, x_max), (y_min, y_max)) on the table where distractors are not in the way.
    seed: together with the number of the episode, it determines the change. So all policies see the same scenes, and
        an episode looks the same whether or not the others are tested, too.
    """

    def __init__(self, kind, sim, object_geom, camera, free_areas, seed=0):
        if kind not in KINDS:
            raise ValueError(f"visual_shift is {kind!r}, but it should be one of {', '.join(KINDS)}")
        self.change = getattr(self, f"change_{kind}")
        self.sim, self.model, self.free_areas, self.seed = sim, sim.model, free_areas, seed
        self.object, self.camera = self.model.geom_name2id(object_geom), self.model.camera_name2id(camera)
        self.position, self.rotation = (x[self.camera].copy() for x in (self.model.cam_pos, self.model.cam_quat))

    def start_episode(self, number):
        self.change(np.random.default_rng([self.seed, 1109, number]))

    def change_object_color(self, random):
        self.model.geom_matid[self.object] = -1  # without a material, which has its own color
        self.model.geom_rgba[self.object] = (*COLORS[random.integers(len(COLORS))], 1)

    def change_light_color(self, random):
        self.model.light_diffuse[:] = random.uniform(0, 0.5, size=(self.model.nlight, 3))

    def change_camera_pose(self, random):
        """Up to 10 cm and 0.05 rad for each axis."""
        self.model.cam_pos[self.camera] = self.position + random.uniform(-0.1, 0.1, 3)
        self.model.cam_quat[self.camera] = multiply(self.rotation, quaternion(random.uniform(-0.05, 0.05, 3)))

    def change_distractors(self, random):
        self.distractors = []
        while len(self.distractors) < 2:
            x, y = (random.uniform(*limits) for limits in self.free_areas[random.integers(len(self.free_areas))])
            if any(np.hypot(x - other["pos"][0], y - other["pos"][1]) < 0.08 for other in self.distractors):
                continue
            color, shape = COLORS[random.integers(len(COLORS))], SHAPES[random.integers(3)]
            size, angle = random.uniform(0.02, 0.035), random.uniform(0, np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
            self.distractors.append({"pos": [x, y, size], "size": [size] * 3, "mat": rotation, "rgba": [*color, 1],
                                     "type": shape, "label": ""})
        self.sim.render_callback = self.draw_distractors

    def draw_distractors(self, sim, context):
        """They are only drawn, so nothing can collide with them."""
        from mujoco_py.generated import const

        types = {"box": const.GEOM_BOX, "cylinder": const.GEOM_CYLINDER, "sphere": const.GEOM_SPHERE}
        context._markers[:] = [{**x, "type": types[x["type"]]} for x in self.distractors]


def quaternion(angles):
    """(w, x, y, z) of rotations about the x, y and z axes."""
    (cx, cy, cz), (sx, sy, sz) = np.cos(angles / 2), np.sin(angles / 2)
    return np.array([cx * cy * cz + sx * sy * sz, sx * cy * cz - cx * sy * sz,
                     cx * sy * cz + sx * cy * sz, cx * cy * sz - sx * sy * cz])


def multiply(a, b):
    (aw, ax, ay, az), (bw, bx, by, bz) = a, b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])
