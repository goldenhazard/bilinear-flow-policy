import cv2
import numpy as np


stage_names = ('reach', 'grasp', 'carry', 'done')

# All thresholds below are heuristic assumptions for the illustrated scene,
# not known object dimensions, camera properties, or task success criteria.

# Metric assumptions:
LIFT_DISTANCE_M = 0.015
GOAL_TOLERANCE_M = 0.040

# Assume a valid grasp flag is above this threshold after frame zero.
GRASP_FLAG_THRESHOLD = 0.5

# OpenCV HSV assumptions: H in [0, 179], S and V in [0, 255].
RED_HUE_LOW_MAX = 12
RED_HUE_HIGH_MIN = 168
RED_SATURATION_MIN = 120
RED_VALUE_MIN = 65

ROBOT_SATURATION_MAX = 65
ROBOT_VALUE_MIN = 145

# Image geometry assumptions, expressed relative to image dimensions.
CUBE_MIN_AREA_FRACTION = 0.00004
CUBE_MAX_AREA_FRACTION = 0.020
CUBE_MIN_FILL_RATIO = 0.25
CUBE_MAX_ASPECT_RATIO = 3.0
ROBOT_MIN_AREA_FRACTION = 0.002
GRIPPER_BAND_HEIGHT_FRACTION = 0.07
CUBE_GRIPPER_GAP_DIAGONAL_FRACTION = 0.05


def _components(mask):
    """Return connected-component labels and statistics."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return count, labels, stats, centroids


def _gripper_mask(hsv):
    """Approximate the gripper as the bottom band of the bright robot."""
    height, width = hsv.shape[:2]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    bright_neutral = (
        (saturation <= ROBOT_SATURATION_MAX)
        & (value >= ROBOT_VALUE_MIN)
    ).astype(np.uint8)

    # A 3x3 closing kernel is an assumed image-scale gap tolerance.
    bright_neutral = cv2.morphologyEx(
        bright_neutral,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )

    count, labels, stats, _ = _components(bright_neutral)
    minimum_area = max(
        4, int(np.ceil(ROBOT_MIN_AREA_FRACTION * height * width))
    )
    candidates = [
        index
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= minimum_area
    ]

    if not candidates:
        return None

    # Assumption: the robot is the largest bright neutral component.
    selected = max(
        candidates, key=lambda index: stats[index, cv2.CC_STAT_AREA]
    )
    robot = labels == selected
    rows = np.flatnonzero(np.any(robot, axis=1))
    if rows.size == 0:
        return None

    lowest_row = int(rows[-1])
    band_height = max(
        3, int(np.ceil(GRIPPER_BAND_HEIGHT_FRACTION * height))
    )
    first_row = max(0, lowest_row - band_height + 1)

    gripper = np.zeros((height, width), dtype=bool)
    gripper[first_row:lowest_row + 1] = robot[first_row:lowest_row + 1]
    return gripper


def _cube_mask(hsv):
    """Find the dominant compact red component, assumed to be the cube."""
    height, width = hsv.shape[:2]
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    red = (
        ((hue <= RED_HUE_LOW_MAX) | (hue >= RED_HUE_HIGH_MIN))
        & (saturation >= RED_SATURATION_MIN)
        & (value >= RED_VALUE_MIN)
    )

    # Avoid opening: the cube may occupy only a few pixels when occluded.
    count, labels, stats, _ = _components(red)
    minimum_area = max(
        2, int(np.ceil(CUBE_MIN_AREA_FRACTION * height * width))
    )
    maximum_area = max(
        minimum_area,
        int(np.floor(CUBE_MAX_AREA_FRACTION * height * width)),
    )

    candidates = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        box_width = int(stats[index, cv2.CC_STAT_WIDTH])
        box_height = int(stats[index, cv2.CC_STAT_HEIGHT])

        if not minimum_area <= area <= maximum_area:
            continue

        fill_ratio = area / float(box_width * box_height)
        aspect_ratio = max(box_width, box_height) / float(
            min(box_width, box_height)
        )
        if (
            fill_ratio >= CUBE_MIN_FILL_RATIO
            and aspect_ratio <= CUBE_MAX_ASPECT_RATIO
        ):
            candidates.append(index)

    if not candidates:
        return None

    # Assumption: no larger, similarly coloured compact distractor exists.
    selected = max(
        candidates, key=lambda index: stats[index, cv2.CC_STAT_AREA]
    )
    return labels == selected


def _visual_grasp_consistency(rgb):
    """
    Return True for nearby cube/gripper, False for clear separation,
    or None when image evidence is unavailable.

    Pixel proximity supports a grasp flag but cannot prove physical contact.
    """
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    cube = _cube_mask(hsv)
    gripper = _gripper_mask(hsv)

    if cube is None or gripper is None:
        return None

    # Distance transform gives distance to the nearest gripper-mask pixel.
    distance_to_gripper = cv2.distanceTransform(
        (~gripper).astype(np.uint8), cv2.DIST_L2, 5
    )
    gap_pixels = float(np.min(distance_to_gripper[cube]))

    height, width = rgb.shape[:2]
    allowed_gap = (
        CUBE_GRIPPER_GAP_DIAGONAL_FRACTION
        * float(np.hypot(height, width))
    )
    return gap_pixels <= allowed_gap


def label_episode(obs: dict) -> np.ndarray:
    """
    Return raw integer stage labels with shape [T].

    Required inputs:
        proprio: [T, 8], grasp flag, TCP xyz, quaternion wxyz
        goal:    [T, 3], desired cube-centre xyz in world metres
        rgb:     [T, 224, 224, 3], uint8 RGB

    Causal reference:
        Only the TCP height at the first confirmed grasp is retained.
        No previous labels influence a current label.

    Limitations:
        TCP is an approximate proxy for a held cube's centre.
        Image masks assume the scene colours shown in the supplied frames.
        Missing visual evidence falls back to the grasp flag; visible
        cube/gripper separation rejects that frame's grasp flag.
        Orientation is unused because no TCP-to-cube attachment transform
        is supplied.
    """
    proprio = np.asarray(obs["proprio"])
    goal = np.asarray(obs["goal"])
    rgb = np.asarray(obs["rgb"])

    if proprio.ndim != 2 or proprio.shape[1] != 8:
        raise ValueError("obs['proprio'] must have shape [T, 8].")

    frame_count = proprio.shape[0]
    if goal.shape != (frame_count, 3):
        raise ValueError("obs['goal'] must have shape [T, 3].")
    if rgb.shape != (frame_count, 224, 224, 3):
        raise ValueError("obs['rgb'] must have shape [T, 224, 224, 3].")
    if rgb.dtype != np.uint8:
        raise ValueError("obs['rgb'] must have dtype uint8.")

    labels = np.zeros(frame_count, dtype=np.int64)
    first_grasp_height = None

    for t in range(frame_count):
        tcp = np.asarray(proprio[t, 1:4], dtype=np.float64)
        target = np.asarray(goal[t], dtype=np.float64)
        grasp_flag = float(proprio[t, 0])

        visual_consistency = _visual_grasp_consistency(rgb[t])

        held = (
            t > 0
            and np.isfinite(grasp_flag)
            and grasp_flag > GRASP_FLAG_THRESHOLD
            and visual_consistency is not False
        )

        if not held:
            labels[t] = 0  # reach
            continue

        # A current valid flag establishes grasp even if metric data is missing.
        labels[t] = 1  # grasp
        if not np.all(np.isfinite(tcp)):
            continue

        if first_grasp_height is None:
            first_grasp_height = float(tcp[2])

        lifted = (
            float(tcp[2]) - first_grasp_height >= LIFT_DISTANCE_M
        )

        at_goal = (
            np.all(np.isfinite(target))
            and float(np.linalg.norm(tcp - target)) <= GOAL_TOLERANCE_M
        )

        # Arrival takes precedence: an already-held cube can be at its goal
        # without a newly observed lifting event.
        if at_goal:
            labels[t] = 3  # done
        elif lifted:
            labels[t] = 2  # carry

    return labels
