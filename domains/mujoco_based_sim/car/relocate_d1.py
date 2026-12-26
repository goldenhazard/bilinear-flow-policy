import math

import cv2
import numpy as np


stage_names = ('reach', 'grasp', 'carry', 'done')

# ASSUMPTIONS: All constants below are heuristic thresholds, not supplied
# physical properties. Pixel quantities scale with the input image dimensions.
#
# Scene assumptions:
# - Fixed camera, consistent colours, one blue ball and one green target.
# - Frame zero shows the ball on the table and relatively open fingers.
# - Upward image motion is a useful lift cue in this particular camera view.
# - Holding the ball at the target completes the task; release is unnecessary.
#
# OpenCV HSV uses H in [0, 179], S and V in [0, 255].
BLUE_LOW = (108, 75, 65)
BLUE_HIGH = (138, 255, 255)
GREEN_LOW = (35, 65, 25)
GREEN_HIGH = (90, 255, 255)
TAN_LOW = (5, 35, 65)
TAN_HIGH = (35, 220, 255)

# Assumed component size/shape bounds, expressed relative to image area.
BALL_MIN_PIXELS = 3
BALL_MAX_AREA_FRACTION = 0.006
BALL_MIN_ASPECT = 0.25
BALL_MAX_ASPECT = 4.0

TARGET_MIN_AREA_FRACTION = 0.0002
TARGET_MAX_AREA_FRACTION = 0.04
TARGET_MIN_ASPECT = 0.45
TARGET_MAX_ASPECT = 2.2
TARGET_MIN_CIRCULARITY = 0.25
TARGET_MIN_FILL = 0.35

# Assumed minimum visible amount of tan robot.
HAND_MIN_AREA_FRACTION = 0.0003

# Assumed finger closure relative to frame zero:
# at least one quarter of finger joints increase by > 0.12 rad,
# and the mean signed increase across all finger joints exceeds 0.06 rad.
FINGER_DELTA_RAD = 0.12
FINGER_CLOSED_FRACTION = 0.25
FINGER_MEAN_DELTA_RAD = 0.06

# Assumed contact tolerance beyond the estimated ball radius.
CONTACT_PADDING_DIAG_FRACTION = 0.012
CONTACT_RADIUS_FACTOR = 1.5

# Assumed carry thresholds relative to frame zero.
BALL_MOVE_DIAG_FRACTION = 0.035
BALL_MOVE_RADIUS_FACTOR = 1.5
BALL_RISE_HEIGHT_FRACTION = 0.02
BALL_RISE_RADIUS_FACTOR = 0.75
ARM_TRANSLATION_M = 0.01
ARM_ROTATION_RAD = 0.10

# Assumed completion tolerance: ball centre within 75% of target-image radius.
# This is an image-space tolerance, not a known simulator success criterion.
TARGET_CENTRE_RADIUS_FACTOR = 0.75

# Numerical tolerance for treating world-space goal coordinates as unchanged.
GOAL_REFERENCE_TOLERANCE_M = 1e-6

# Assumed candidate-ranking weights. These affect detection, not temporal state.
BALL_HAND_DISTANCE_SCALE = 0.03
BALL_AREA_PENALTY = 0.20
BALL_SHAPE_PENALTY = 0.15


def _mask(hsv, lower, upper):
    return cv2.inRange(
        hsv,
        np.asarray(lower, dtype=np.uint8),
        np.asarray(upper, dtype=np.uint8),
    )


def _components(mask, min_pixels, max_pixels):
    """Return current-frame component geometry; no temporal processing."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    height, width = mask.shape
    components = []

    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if area < min_pixels or area > max_pixels:
            continue

        # Assumption: relevant entities are not clipped by the image boundary.
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue

        local = (labels[y:y + h, x:x + w] == index).astype(np.uint8)
        contours, _ = cv2.findContours(
            local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        contour_area = cv2.contourArea(contour)
        circularity = (
            4.0 * math.pi * contour_area / (perimeter * perimeter)
            if perimeter > 0.0 else 0.0
        )
        circle_xy, radius = cv2.minEnclosingCircle(contour)

        components.append({
            "centre": np.asarray(centroids[index], dtype=float),
            "circle_centre": np.array(
                [circle_xy[0] + x, circle_xy[1] + y], dtype=float
            ),
            "radius": float(radius),
            "area": float(area),
            "aspect": float(w) / float(h),
            "fill": float(area) / float(w * h),
            "circularity": float(np.clip(circularity, 0.0, 1.0)),
        })

    return components


def _detect_target(green_mask):
    """Estimate the visible green marker's image-space circle."""
    image_area = green_mask.size
    candidates = _components(
        green_mask,
        max(3, int(math.ceil(
            TARGET_MIN_AREA_FRACTION * image_area
        ))),
        TARGET_MAX_AREA_FRACTION * image_area,
    )
    candidates = [
        c for c in candidates
        if TARGET_MIN_ASPECT <= c["aspect"] <= TARGET_MAX_ASPECT
        and c["circularity"] >= TARGET_MIN_CIRCULARITY
        and c["fill"] >= TARGET_MIN_FILL
    ]
    if not candidates:
        return None

    # Assumption: the dominant compact green component is the target.
    best = max(
        candidates,
        key=lambda c: c["area"] * c["circularity"] * c["fill"],
    )
    return {
        "centre": best["circle_centre"].copy(),
        "radius": best["radius"],
    }


def _detect_ball(blue_mask, hand_distance, diagonal, reference_area=None):
    """Choose a compact blue component, favouring proximity to the robot."""
    candidates = _components(
        blue_mask, BALL_MIN_PIXELS,
        BALL_MAX_AREA_FRACTION * blue_mask.size,
    )
    candidates = [
        c for c in candidates
        if BALL_MIN_ASPECT <= c["aspect"] <= BALL_MAX_ASPECT
    ]
    if not candidates:
        return None

    def score(candidate):
        x, y = candidate["centre"]
        ix = int(np.clip(round(x), 0, blue_mask.shape[1] - 1))
        iy = int(np.clip(round(y), 0, blue_mask.shape[0] - 1))

        distance_cost = 0.0
        if hand_distance is not None:
            distance_cost = float(hand_distance[iy, ix]) / max(
                1.0, BALL_HAND_DISTANCE_SCALE * diagonal
            )

        area_cost = 0.0
        if reference_area is not None:
            area_cost = BALL_AREA_PENALTY * abs(math.log(
                candidate["area"] / reference_area
            ))

        shape_cost = BALL_SHAPE_PENALTY * (
            1.0 - candidate["circularity"]
        )
        return distance_cost + area_cost + shape_cost

    return min(candidates, key=score)


def label_episode(obs: dict) -> np.ndarray:
    """
    Return raw causal stage indices, one per frame.

    Historical references are exclusively frame-zero observations.
    No smoothing, hysteresis, stage latching, or cumulative maximum is used.

    If the ball is not visible, the current frame receives reach (0).
    Missing initial ball evidence prevents carry/done classification.
    These conservative fallbacks can produce temporary label regressions.
    """
    rgb = np.asarray(obs["rgb"])
    proprio = np.asarray(obs["proprio"])
    goal = np.asarray(obs["goal"])

    if rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3):
        raise ValueError('obs["rgb"] must have shape [T, 224, 224, 3]')
    if rgb.dtype != np.uint8:
        raise ValueError('obs["rgb"] must have dtype uint8')

    time_count = rgb.shape[0]
    if proprio.shape != (time_count, 30):
        raise ValueError('obs["proprio"] must have shape [T, 30]')
    if goal.shape != (time_count, 3):
        raise ValueError('obs["goal"] must have shape [T, 3]')

    labels = np.zeros(time_count, dtype=np.int64)
    if time_count == 0:
        return labels

    height, width = rgb.shape[1:3]
    diagonal = math.hypot(width, height)
    initial_q = np.asarray(proprio[0], dtype=float).copy()
    initial_goal = np.asarray(goal[0], dtype=float).copy()
    initial_ball = None
    initial_target = None

    for t in range(time_count):
        # Every data-dependent operation uses frame zero or the current frame.
        hsv = cv2.cvtColor(
            np.ascontiguousarray(rgb[t]), cv2.COLOR_RGB2HSV
        )
        blue = _mask(hsv, BLUE_LOW, BLUE_HIGH)
        green = _mask(hsv, GREEN_LOW, GREEN_HIGH)
        tan = _mask(hsv, TAN_LOW, TAN_HIGH)

        hand_visible = (
            np.count_nonzero(tan) >= HAND_MIN_AREA_FRACTION * tan.size
        )
        hand_distance = None
        if hand_visible:
            # Distance from each pixel to the nearest tan robot pixel.
            outside_hand = (tan == 0).astype(np.uint8)
            hand_distance = cv2.distanceTransform(
                outside_hand, cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )

        reference_area = (
            None if initial_ball is None else initial_ball["area"]
        )
        ball = _detect_ball(
            blue, hand_distance, diagonal, reference_area
        )
        visible_target = _detect_target(green)

        if t == 0:
            initial_ball = ball
            initial_target = visible_target

        current_goal = np.asarray(goal[t], dtype=float)
        goal_valid = np.all(np.isfinite(current_goal))
        unchanged_goal = (
            goal_valid
            and np.all(np.isfinite(initial_goal))
            and np.linalg.norm(current_goal - initial_goal)
            <= GOAL_REFERENCE_TOLERANCE_M
        )

        # A fixed camera and unchanged goal allow the initial marker geometry
        # to remain a reference even when the hand occludes the green marker.
        target = (
            initial_target
            if unchanged_goal and initial_target is not None
            else visible_target
        )

        q = np.asarray(proprio[t], dtype=float)
        if (
            ball is None
            or hand_distance is None
            or not np.all(np.isfinite(q))
            or not np.all(np.isfinite(initial_q))
        ):
            continue

        finger_delta = q[6:30] - initial_q[6:30]
        closed = (
            np.mean(finger_delta > FINGER_DELTA_RAD)
            >= FINGER_CLOSED_FRACTION
            and np.mean(finger_delta) >= FINGER_MEAN_DELTA_RAD
        )

        centre = ball["centre"]
        ix = int(np.clip(round(centre[0]), 0, width - 1))
        iy = int(np.clip(round(centre[1]), 0, height - 1))
        radius = (
            initial_ball["radius"]
            if initial_ball is not None else ball["radius"]
        )
        near_hand = (
            float(hand_distance[iy, ix])
            <= CONTACT_RADIUS_FACTOR * radius
            + CONTACT_PADDING_DIAG_FRACTION * diagonal
        )
        grasped = bool(closed and near_hand)

        carried = False
        if grasped and initial_ball is not None:
            displacement = centre - initial_ball["centre"]
            moved = (
                np.linalg.norm(displacement)
                >= max(
                    BALL_MOVE_DIAG_FRACTION * diagonal,
                    BALL_MOVE_RADIUS_FACTOR * radius,
                )
            )
            risen = (
                -displacement[1]
                >= max(
                    BALL_RISE_HEIGHT_FRACTION * height,
                    BALL_RISE_RADIUS_FACTOR * radius,
                )
            )

            translation_changed = (
                np.linalg.norm(q[:3] - initial_q[:3])
                >= ARM_TRANSLATION_M
            )
            angle_delta = q[3:6] - initial_q[3:6]
            angle_delta = np.arctan2(
                np.sin(angle_delta), np.cos(angle_delta)
            )
            rotation_changed = (
                np.linalg.norm(angle_delta) >= ARM_ROTATION_RAD
            )
            carried = bool(
                moved and risen
                and (translation_changed or rotation_changed)
            )

        at_target = False
        if carried and goal_valid and target is not None:
            at_target = bool(
                np.linalg.norm(centre - target["centre"])
                <= TARGET_CENTRE_RADIUS_FACTOR * target["radius"]
            )

        if at_target:
            labels[t] = 3
        elif carried:
            labels[t] = 2
        elif grasped:
            labels[t] = 1
        else:
            labels[t] = 0

    return labels
