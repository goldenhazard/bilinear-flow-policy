import cv2
import numpy as np

stage_names = ('reach', 'grasp', 'carry', 'place', 'done')

# All thresholds below are heuristic assumptions, not supplied properties.

# Assumed color ranges for these red and green cubes.
# OpenCV uint8 HSV hue ranges from 0 through 179.
MIN_SATURATION = 110
MIN_VALUE = 65
RED_HUE_LOW_MAX = 12
RED_HUE_HIGH_MIN = 170
GREEN_HUE_MIN = 35
GREEN_HUE_MAX = 90

# Assumed component limits at 224 x 224. Preserve small visible fragments.
MIN_COMPONENT_AREA = 3
MAX_COMPONENT_IMAGE_FRACTION = 0.03
MIN_COMPONENT_FILL = 0.15
MAX_COMPONENT_ASPECT = 5.0

# Assumed interpretation of the nominally binary grasp flag.
GRASP_FLAG_THRESHOLD = 0.5

# Assumed TCP motion thresholds in metres.
LIFT_DISTANCE_M = 0.012
TRANSPORT_DISTANCE_M = 0.025
LOWERING_DISTANCE_M = 0.008

# Assumed placement neighborhood relative to B's supplied center.
PLACE_XY_DISTANCE_M = 0.035
PLACE_TCP_Z_MIN_M = 0.000
PLACE_TCP_Z_MAX_M = 0.085

# A tighter assumed neighborhood for completion under visual occlusion.
# These bounds absorb unknown cube dimensions and TCP-to-cube offset.
SEATED_XY_DISTANCE_M = 0.030
SEATED_TCP_Z_MIN_M = 0.000
SEATED_TCP_Z_MAX_M = 0.075

# Assumed projection: world-up appears upward in this fixed camera.
# Distances below are multiples of observed cube footprint dimensions.
PLACE_IMAGE_X_WIDTHS = 1.25
PLACE_IMAGE_Y_MIN_HEIGHTS = -0.60
PLACE_IMAGE_Y_MAX_HEIGHTS = 3.00

# Partial cube masks may have displaced centroids and truncated edges.
STACK_IMAGE_X_WIDTHS = 0.85
STACK_IMAGE_Y_MIN_HEIGHTS = 0.10
STACK_IMAGE_Y_MAX_HEIGHTS = 1.90
STACK_EDGE_OVERLAP_HEIGHTS = 0.70
STACK_EDGE_GAP_HEIGHTS = 0.80

# A substantially visible pair can contradict the metric fallback.
# Small fragments are not treated as reliable negative evidence.
CLEAR_AREA_FRACTION = 0.60
CLEAR_WIDTH_FRACTION = 0.60


def _detect_cube(hsv, color):
    """Find the largest plausible saturated component of the given color."""
    h, s, v = cv2.split(hsv)
    vivid = (s >= MIN_SATURATION) & (v >= MIN_VALUE)

    if color == "red":
        hue_ok = (h <= RED_HUE_LOW_MAX) | (h >= RED_HUE_HIGH_MIN)
    else:
        hue_ok = (h >= GREEN_HUE_MIN) & (h <= GREEN_HUE_MAX)

    mask = np.ascontiguousarray((vivid & hue_ok).astype(np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    best = None
    for k in range(1, count):
        x, y, w, h, area = map(int, stats[k])
        if not (
            MIN_COMPONENT_AREA
            <= area
            <= mask.size * MAX_COMPONENT_IMAGE_FRACTION
        ):
            continue
        if area / float(w * h) < MIN_COMPONENT_FILL:
            continue
        if max(w / float(h), h / float(w)) > MAX_COMPONENT_ASPECT:
            continue

        candidate = {
            "x": float(x),
            "y": float(y),
            "w": float(w),
            "h": float(h),
            "area": float(area),
            "cx": float(centroids[k, 0]),
            "cy": float(centroids[k, 1]),
        }
        if best is None or candidate["area"] > best["area"]:
            best = candidate

    return best


def _pair_geometry(a, b, reference_a, reference_b):
    """Normalize current pair geometry by causal observed footprints."""
    widths = [a["w"], b["w"]]
    heights = [a["h"], b["h"]]
    for reference in (reference_a, reference_b):
        if reference is not None:
            widths.append(reference["w"])
            heights.append(reference["h"])

    width = max(widths)
    height = max(heights)
    dx = abs(a["cx"] - b["cx"])
    dy = b["cy"] - a["cy"]  # Positive means A is above B.
    edge_gap = b["y"] - (a["y"] + a["h"] - 1.0)
    return width, height, dx, dy, edge_gap


def _looks_stacked(a, b, reference_a, reference_b):
    """Accept partial visible red-above-green geometry."""
    if a is None or b is None:
        return False

    width, height, dx, dy, gap = _pair_geometry(
        a, b, reference_a, reference_b
    )
    return bool(
        dx <= STACK_IMAGE_X_WIDTHS * width
        and STACK_IMAGE_Y_MIN_HEIGHTS * height
        <= dy
        <= STACK_IMAGE_Y_MAX_HEIGHTS * height
        and -STACK_EDGE_OVERLAP_HEIGHTS * height
        <= gap
        <= STACK_EDGE_GAP_HEIGHTS * height
    )


def _clearly_visible(current, reference):
    if current is None or reference is None:
        return False
    return bool(
        current["area"] >= CLEAR_AREA_FRACTION * reference["area"]
        and current["w"] >= CLEAR_WIDTH_FRACTION * reference["w"]
    )


def _image_contradicts_placement(a, b, reference_a, reference_b):
    """Only a substantially visible, misaligned pair vetoes placement."""
    if not (
        _clearly_visible(a, reference_a)
        and _clearly_visible(b, reference_b)
    ):
        return False

    width, height, dx, dy, _ = _pair_geometry(
        a, b, reference_a, reference_b
    )
    return not (
        dx <= PLACE_IMAGE_X_WIDTHS * width
        and PLACE_IMAGE_Y_MIN_HEIGHTS * height
        <= dy
        <= PLACE_IMAGE_Y_MAX_HEIGHTS * height
    )


def label_episode(obs: dict) -> np.ndarray:
    """
    Return raw causal stage indices for every frame.

    Uses only rgb, proprio, and goal. Quaternion entries are unused because
    no required gripper orientation or gripper geometry is supplied.

    Frame 0 receives reach because its grasp flag may be unreliable.

    Historical state records observed physical events: a grasp's starting
    TCP, its highest TCP z, its maximum displacement, and each cube's first
    detected footprint. This is not label smoothing or stage hysteresis.
    Every label is recomputed from current evidence and these causal event
    measurements; labels may decrease.

    'done' is an apparent stacking detector, not proof of physical support.
    It permits a still-held cube to count as seated after transport and
    lowering. Missing RGB evidence uses assumed TCP-to-stack geometry.
    """
    rgb = np.asarray(obs["rgb"])
    proprio = np.asarray(obs["proprio"])
    goal = np.asarray(obs["goal"])

    if rgb.ndim != 4 or rgb.shape[1:] != (224, 224, 3):
        raise ValueError('obs["rgb"] must have shape [T, 224, 224, 3]')
    if rgb.dtype != np.uint8:
        raise ValueError('obs["rgb"] must have dtype uint8')

    length = rgb.shape[0]
    if proprio.shape != (length, 8):
        raise ValueError('obs["proprio"] must have shape [T, 8]')
    if goal.shape != (length, 3):
        raise ValueError('obs["goal"] must have shape [T, 3]')

    labels = np.zeros(length, dtype=np.int64)

    reference_a = None
    reference_b = None

    grasp_origin = None
    peak_z = None
    max_xy_displacement = 0.0
    previous_held = False

    for t in range(length):
        hsv = cv2.cvtColor(
            np.ascontiguousarray(rgb[t]), cv2.COLOR_RGB2HSV
        )
        a = _detect_cube(hsv, "red")
        b = _detect_cube(hsv, "green")

        if reference_a is None and a is not None:
            reference_a = dict(a)
        if reference_b is None and b is not None:
            reference_b = dict(b)

        # Do not use the potentially unreliable reset grasp flag.
        if t == 0:
            continue

        tcp = np.asarray(proprio[t, 1:4], dtype=float)
        target = np.asarray(goal[t], dtype=float)
        tcp_valid = bool(np.all(np.isfinite(tcp)))
        target_valid = bool(np.all(np.isfinite(target)))

        flag = float(proprio[t, 0])
        flag_known = bool(np.isfinite(flag))
        held = bool(flag_known and flag >= GRASP_FLAG_THRESHOLD)
        released = bool(flag_known and flag < GRASP_FLAG_THRESHOLD)

        # Start a new physical grasp episode. Retain the previous episode's
        # measurements after release so current visible stacking can count.
        if held and not previous_held:
            grasp_origin = None
            peak_z = None
            max_xy_displacement = 0.0

        if held and tcp_valid:
            if grasp_origin is None:
                grasp_origin = tcp.copy()
                peak_z = float(tcp[2])

            peak_z = max(peak_z, float(tcp[2]))
            max_xy_displacement = max(
                max_xy_displacement,
                float(np.linalg.norm(tcp[:2] - grasp_origin[:2])),
            )

        has_transport_history = False
        lowered = False
        currently_displaced = False

        if grasp_origin is not None and peak_z is not None:
            has_transport_history = bool(
                peak_z - grasp_origin[2] >= LIFT_DISTANCE_M
                or max_xy_displacement >= TRANSPORT_DISTANCE_M
            )
            if tcp_valid:
                lowered = bool(
                    peak_z - tcp[2] >= LOWERING_DISTANCE_M
                )
                movement = tcp - grasp_origin
                currently_displaced = bool(
                    movement[2] >= LIFT_DISTANCE_M
                    or np.linalg.norm(movement[:2])
                    >= TRANSPORT_DISTANCE_M
                )

        near_placement = False
        near_seated = False

        if tcp_valid and target_valid:
            delta = tcp - target
            xy_distance = float(np.linalg.norm(delta[:2]))
            near_placement = bool(
                xy_distance <= PLACE_XY_DISTANCE_M
                and PLACE_TCP_Z_MIN_M
                <= delta[2]
                <= PLACE_TCP_Z_MAX_M
            )
            near_seated = bool(
                xy_distance <= SEATED_XY_DISTANCE_M
                and SEATED_TCP_Z_MIN_M
                <= delta[2]
                <= SEATED_TCP_Z_MAX_M
            )

        visual_stack = _looks_stacked(
            a, b, reference_a, reference_b
        )
        visual_contradiction = _image_contradicts_placement(
            a, b, reference_a, reference_b
        )

        # A visible released stack can remain complete after TCP withdrawal.
        released_stack = bool(
            released
            and has_transport_history
            and visual_stack
        )

        # Transport followed by lowering prevents a stationary initial
        # observation from satisfying this occlusion-tolerant alternative.
        seated_stack = bool(
            flag_known
            and has_transport_history
            and lowered
            and not visual_contradiction
            and (
                near_seated
                or (near_placement and visual_stack)
            )
        )

        if released_stack or seated_stack:
            labels[t] = 4
        elif held and near_placement and not visual_contradiction:
            labels[t] = 3
        elif held and currently_displaced:
            labels[t] = 2
        elif held:
            labels[t] = 1
        else:
            labels[t] = 0

        previous_held = held

    return labels
