"""Causal RGB/proprioception stage detector for the illustrated pushing task.

All appearance thresholds and geometric tolerances below are heuristic
assumptions, not supplied simulator properties.

Completion uses:
1. A visible object near a sufficiently supported projected world goal; or
2. A contact-based world-position proxy when the object is occluded or the
   projection is unavailable.

The second route assumes planar pushing, approximately fixed hand orientation,
limited slip, and an engaged object within 4 cm horizontally of the hand-body
origin. Without camera calibration or known hand/object geometry, this route
is necessarily approximate.

No label smoothing, hysteresis, cumulative maximum, or future observations
are used. Historical state describes calibration and object tracking only.
"""

import cv2
import numpy as np

stage_names = ('reach', 'push', 'done')

# Assumed colour thresholds: OpenCV HSV, hue in [0, 179].
GREEN_LO = (36, 95, 65)
GREEN_HI = (80, 255, 255)
CYAN_LO = (81, 90, 80)
CYAN_HI = (105, 255, 255)
RED_HUE_LOW = 12
RED_HUE_HIGH = 170
RED_MIN_SAT = 100
RED_MIN_VALUE = 45
WHITE_MAX_SAT = 65
WHITE_MIN_VALUE = 180

# Assumed component areas at the specified 224 x 224 resolution.
GREEN_AREA = (1, 250)       # Preserve single-pixel occlusion fragments.
CYAN_AREA = (2, 180)
WHITE_AREA = (2, 180)

# Assumed image geometry, in pixels unless otherwise stated.
RED_NEIGHBORHOOD = 19
WHITE_SEARCH_X = 14
WHITE_SEARCH_Y = 6
FINGER_BOTTOM_QUANTILE = 0.90
CONTACT_BASE = 8.0
CONTACT_RADIUS_FACTOR = 1.5
GOAL_TOLERANCE = 5.0
GOAL_RADIUS_FACTOR = 1.5
MAX_OCCLUDED_TIP_TRAVEL = 32.0
IMAGE_MARGIN = 4.0

# Assumed world geometry, in metres.
MAX_HAND_ABOVE_GOAL = 0.12
MAX_HAND_BELOW_GOAL = 0.02
CONTACT_GOAL_XY_TOLERANCE = 0.040
MIN_PUSH_TRAVEL = 0.008
MIN_GOAL_PROGRESS = 0.004
MAX_OCCLUDED_HAND_TRAVEL = 0.080
MAX_OCCLUDED_HEIGHT_CHANGE = 0.015

# Assumed calibration quality thresholds.
CALIBRATION_HEIGHT_BAND = 0.008
MIN_CALIBRATION_POINTS = 4
MIN_CALIBRATION_SPAN = 0.010
MIN_SINGULAR_VALUE = 0.002
RELATIVE_SINGULAR_CUTOFF = 0.05
MAX_UNSUPPORTED_DISTANCE = 0.003
MAX_EXTRAPOLATION = 0.025
MIN_IMAGE_SCALE = 10.0       # pixels per metre
MAX_IMAGE_SCALE = 2000.0
MAX_MAPPING_RMS = 2.0       # pixels
LOCALIZATION_ERROR = 0.75   # pixels


def _components(mask, area_range):
    """Return components without erosion, preserving tiny green fragments."""
    n, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    parts = []
    for k in range(1, n):
        area = int(stats[k, cv2.CC_STAT_AREA])
        if area_range[0] <= area <= area_range[1]:
            ys, xs = np.nonzero(labels == k)
            parts.append({
                "area": area,
                "uv": centers[k].astype(float),
                "xs": xs,
                "ys": ys,
            })
    return parts


def _detect(frame):
    """Detect the green object and a consistent two-strip fingertip anchor."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)

    green = cv2.inRange(
        hsv, np.array(GREEN_LO, np.uint8),
        np.array(GREEN_HI, np.uint8)
    )
    green_parts = _components(green, GREEN_AREA)
    obj = None
    radius = None
    if green_parts:
        # Assumes the task object is the dominant small green component.
        part = max(green_parts, key=lambda p: p["area"])
        obj = part["uv"]
        radius = float(np.sqrt(part["area"] / np.pi))

    red = (
        ((h <= RED_HUE_LOW) | (h >= RED_HUE_HIGH))
        & (s >= RED_MIN_SAT)
        & (v >= RED_MIN_VALUE)
    )
    near_red = cv2.dilate(
        red.astype(np.uint8),
        np.ones((RED_NEIGHBORHOOD, RED_NEIGHBORHOOD), np.uint8),
    ).astype(bool)

    cyan = cv2.inRange(
        hsv, np.array(CYAN_LO, np.uint8),
        np.array(CYAN_HI, np.uint8)
    )
    cyan_parts = [
        p for p in _components(cyan, CYAN_AREA)
        if np.any(near_red[p["ys"], p["xs"]])
    ]
    if not cyan_parts:
        return None, obj, radius

    cp = max(cyan_parts, key=lambda p: p["area"])
    cx = float(cp["uv"][0])
    ymin, ymax = int(cp["ys"].min()), int(cp["ys"].max())
    height, width = frame.shape[:2]

    x0 = max(0, int(np.floor(cx)) - WHITE_SEARCH_X)
    x1 = min(width, int(np.ceil(cx)) + WHITE_SEARCH_X + 1)
    y0 = max(0, ymin - WHITE_SEARCH_Y)
    y1 = min(height, ymax + WHITE_SEARCH_Y + 1)

    white = np.zeros((height, width), np.uint8)
    white[y0:y1, x0:x1] = (
        (s[y0:y1, x0:x1] <= WHITE_MAX_SAT)
        & (v[y0:y1, x0:x1] >= WHITE_MIN_VALUE)
    ).astype(np.uint8)

    white_parts = [
        p for p in _components(white, WHITE_AREA)
        if p["ys"].max() >= ymin and p["ys"].min() <= ymax
    ]
    if not white_parts:
        return None, obj, radius

    wp = min(
        white_parts,
        key=lambda p: np.linalg.norm(p["uv"] - cp["uv"]),
    )
    tip = np.array([
        0.5 * (cp["uv"][0] + wp["uv"][0]),
        0.5 * (
            np.quantile(cp["ys"], FINGER_BOTTOM_QUANTILE)
            + np.quantile(wp["ys"], FINGER_BOTTOM_QUANTILE)
        ),
    ])
    return tip, obj, radius


def _project_goal(history, reference_z, goal):
    """Estimate a local affine projection using only observations so far.

    Assumes the fingertip anchor approximates the object's effective plane
    at the contact height. Rank-one motion supports only nearby goals along
    that observed direction.
    """
    if reference_z is None:
        return None

    eligible = [
        (p, uv) for p, uv in history
        if abs(p[2] - reference_z) <= CALIBRATION_HEIGHT_BAND
    ]
    if len(eligible) < MIN_CALIBRATION_POINTS:
        return None

    xy = np.asarray([p[:2] for p, _ in eligible])
    uv = np.asarray([q for _, q in eligible])
    xy_mean, uv_mean = xy.mean(axis=0), uv.mean(axis=0)
    x, y = xy - xy_mean, uv - uv_mean

    _, singular, vt = np.linalg.svd(x, full_matrices=False)
    if singular[0] < MIN_SINGULAR_VALUE:
        return None

    cutoff = max(
        MIN_SINGULAR_VALUE, RELATIVE_SINGULAR_CUTOFF * singular[0]
    )
    basis = vt[singular >= cutoff].T
    coordinates = x @ basis
    if np.max(np.ptp(coordinates, axis=0)) < MIN_CALIBRATION_SPAN:
        return None

    query = goal[:2] - xy_mean
    q = query @ basis
    unsupported = float(np.linalg.norm(query - basis @ q))
    if unsupported > MAX_UNSUPPORTED_DISTANCE:
        return None

    if (
        np.any(q < coordinates.min(axis=0) - MAX_EXTRAPOLATION)
        or np.any(q > coordinates.max(axis=0) + MAX_EXTRAPOLATION)
    ):
        return None

    coefficients, _, _, _ = np.linalg.lstsq(coordinates, y, rcond=None)
    scales = np.linalg.svd(coefficients, compute_uv=False)
    if scales.min() < MIN_IMAGE_SCALE or scales.max() > MAX_IMAGE_SCALE:
        return None

    residual = y - coordinates @ coefficients
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    if rms > MAX_MAPPING_RMS:
        return None

    target_uv = uv_mean + q @ coefficients
    error = LOCALIZATION_ERROR + rms + unsupported * float(scales.max())
    if not np.all(np.isfinite(target_uv)):
        return None
    if np.any(target_uv < 0) or np.any(target_uv >= 224):
        return None
    return target_uv, error


def label_episode(obs: dict) -> np.ndarray:
    """Return raw causal integer labels: reach=0, push=1, done=2.

    A static repeated initial observation cannot pass the motion gate.
    Completion is not latched: labels can regress on later frames.

    Gripper opening is unused because pushing does not require a specified
    opening, and no opening-to-finger-geometry calibration is supplied.
    """
    proprio = np.asarray(obs["proprio"])
    goals = np.asarray(obs["goal"])
    rgb = np.asarray(obs["rgb"])

    if proprio.ndim != 2 or proprio.shape[1] != 4:
        raise ValueError('obs["proprio"] must have shape [T, 4]')
    count = proprio.shape[0]
    if goals.shape != (count, 3):
        raise ValueError('obs["goal"] must have shape [T, 3]')
    if rgb.shape != (count, 224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError('obs["rgb"] must be uint8 [T, 224, 224, 3]')

    labels = np.zeros(count, dtype=np.int64)
    history = []
    first_contact_position = None
    reference_z = None

    # Most recent *visible* contact observation:
    # (hand position, fingertip image position, object-minus-tip offset).
    # Missing frames never refresh this anchor, so propagation stays bounded.
    visible_contact_anchor = None

    for t in range(count):
        position = np.asarray(proprio[t, :3], dtype=float)
        goal = np.asarray(goals[t], dtype=float)
        tip, obj, radius = _detect(rgb[t])

        if not np.all(np.isfinite(position)):
            visible_contact_anchor = None
            continue

        if tip is not None:
            history.append((position.copy(), tip.copy()))

        if not np.all(np.isfinite(goal)):
            visible_contact_anchor = None
            continue

        height_ok = (
            -MAX_HAND_BELOW_GOAL
            <= position[2] - goal[2]
            <= MAX_HAND_ABOVE_GOAL
        )

        visible_contact = False
        if tip is not None and obj is not None and height_ok:
            limit = CONTACT_BASE + CONTACT_RADIUS_FACTOR * radius
            visible_contact = bool(np.linalg.norm(obj - tip) <= limit)

        occluded_contact = False
        if obj is not None:
            if visible_contact:
                visible_contact_anchor = (
                    position.copy(), tip.copy(), (obj - tip).copy()
                )
            else:
                # Current visible separation contradicts continued contact.
                visible_contact_anchor = None
        elif tip is not None and height_ok and visible_contact_anchor is not None:
            old_position, old_tip, offset = visible_contact_anchor
            predicted_obj = tip + offset
            occluded_contact = bool(
                np.linalg.norm(position[:2] - old_position[:2])
                <= MAX_OCCLUDED_HAND_TRAVEL
                and abs(position[2] - old_position[2])
                <= MAX_OCCLUDED_HEIGHT_CHANGE
                and np.linalg.norm(tip - old_tip)
                <= MAX_OCCLUDED_TIP_TRAVEL
                and np.all(predicted_obj >= IMAGE_MARGIN)
                and np.all(predicted_obj < 224 - IMAGE_MARGIN)
            )
            if not occluded_contact:
                visible_contact_anchor = None
        else:
            visible_contact_anchor = None

        engaged = visible_contact or occluded_contact
        if visible_contact and first_contact_position is None:
            first_contact_position = position.copy()
            reference_z = float(position[2])

        if engaged:
            labels[t] = 1

        if first_contact_position is None:
            continue

        # Require actual horizontal motion after observed contact.
        # This is event-relative geometry, not smoothing or label hysteresis.
        travel = float(np.linalg.norm(
            position[:2] - first_contact_position[:2]
        ))
        if travel < MIN_PUSH_TRAVEL:
            continue

        projection = None
        if obj is not None:
            projection = _project_goal(history, reference_z, goal)

        if projection is not None:
            target_uv, error = projection
            tolerance = max(
                GOAL_TOLERANCE, GOAL_RADIUS_FACTOR * radius
            )
            if np.linalg.norm(obj - target_uv) + error <= tolerance:
                labels[t] = 2
            # A supported visible estimate takes precedence over the proxy.
            continue

        # Fallback for occlusion or insufficient calibration:
        # infer object proximity only under current engagement, plausible
        # height, movement after contact, and progress toward the current goal.
        if not engaged or not height_ok:
            continue

        current_distance = float(np.linalg.norm(position[:2] - goal[:2]))
        contact_distance = float(np.linalg.norm(
            first_contact_position[:2] - goal[:2]
        ))
        progress = contact_distance - current_distance

        if (
            current_distance <= CONTACT_GOAL_XY_TOLERANCE
            and progress >= MIN_GOAL_PROGRESS
        ):
            labels[t] = 2

    return labels
