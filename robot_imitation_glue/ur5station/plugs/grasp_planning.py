"""Grasp planning for the plugs on the plate: pure geometry, no hardware.

A plug's mask pixels are back-projected with the depth image into base-frame points. From those: the plug centre
(median x/y), its top height (median z), its principal axis in the horizontal plane (PCA of x/y) and its extent along
any direction. Oval plugs are grasped across their minor axis (fingers close perpendicular to the principal axis);
round plugs in whichever direction leaves the fingers the most room from the neighbouring plugs. The plate is taken
as horizontal: the tool z axis points straight down for the grasp.
"""

import numpy as np

# plug type ids from plug_segmentation, confirmed by the operator on 2026-10-28
TYPE_NAMES = {0: "white", 1: "small_oval_black", 2: "big_round_black", 3: "big_oval_black"}
OVAL_TYPES = {"small_oval_black", "big_oval_black"}
ROUND_CANDIDATE_STEP_DEG = 15

# Black plug types from their measured size (plug_geometry, metres), not from plug_segmentation's relative
# k-means ranking, whose names shift once fewer than three black types are left on the plate. Measured on the
# plate view of 2026-10-28 with the 2026-11-05 calibration (major / minor extent, mm): small oval 26.2-27.7 /
# 20.6-24.5, big round 30.0-31.2 / 29.5-31.1 (ratio 1.00-1.01), big oval 34.3-36.8 / 30.9-31.1 (ratio 1.11-1.18).
SMALL_OVAL_MAX_MAJOR_M = 0.0288
BIG_OVAL_MIN_MAJOR_M = 0.033
BIG_OVAL_MIN_RATIO = 1.07
PLAUSIBLE_MAJOR_M = (0.020, 0.042)  # outside: merged or fragmented blob, not one plug
PLAUSIBLE_MAX_RATIO = 1.5
# With the light added on 2026-11-06 the absolute sizes above no longer separate the types: the lit rubber rim is
# partly lost from the masks, and the big round plug measured 28.7-33.0 / 26.8-30.4 mm (ratio up to 1.11), so it was
# typed big or small oval. The plate always holds one plug of each black type, and their areas rank reliably in every
# capture (major x minor, mm^2: small oval ~600, big round 800-930, big oval 1050-1180). So when exactly three
# plausible black plugs are seen, they are typed by area rank; otherwise (a plug missing, an extra one) by the
# absolute sizes. RANK_MIN_AREA_RATIO: the neighbouring areas must differ at least this much, or the ranking is not
# trusted either (smallest margin seen: 1.12).
RANK_TYPES = ("small_oval_black", "big_round_black", "big_oval_black")
RANK_MIN_AREA_RATIO = 1.06
# calipers, 2026-12-08 (mm): big oval 36 x 31, small oval 27 x 23, big round ~31 (camera), white 23.5; black 12, white 9 high
BLACK_PLUG_HEIGHT_M = 0.012
WHITE_PLUG_HEIGHT_M = 0.009


def mask_points_in_base(mask, depth, intrinsics, camera_pose_in_base, min_depth=0.1, max_depth=1.0):
    """(N, 3) base-frame points of the mask's pixels with valid depth."""
    v, u = np.nonzero(mask)
    d = depth[v, u]
    valid = (d > min_depth) & (d < max_depth)
    u, v, d = u[valid], v[valid], d[valid]
    rays = np.linalg.inv(intrinsics) @ np.vstack([u, v, np.ones_like(u)]).astype(float)
    points_camera = rays * d
    return (camera_pose_in_base[:3, :3] @ points_camera + camera_pose_in_base[:3, 3:4]).T


def mask_points_on_plane(mask, intrinsics, camera_pose_in_base, z):
    """(N, 3) base-frame points where the mask pixels' camera rays cross the horizontal plane at height z.

    Used for the outline: depth at a plug's edge mixes plug and background, the ray-plane intersection does not."""
    v, u = np.nonzero(mask)
    rays = camera_pose_in_base[:3, :3] @ (np.linalg.inv(intrinsics) @ np.vstack([u, v, np.ones_like(u)]).astype(float))
    origin = camera_pose_in_base[:3, 3:4]
    scale = (z - origin[2]) / rays[2]
    return (origin + rays * scale).T


def plug_points(mask, depth, intrinsics, camera_pose_in_base, erode_px=7):
    """Top height from the depth of the mask's inner pixels, outline points on the plane at that height."""
    import cv2

    inner = cv2.erode(mask.astype(np.uint8), np.ones((erode_px, erode_px), np.uint8)) > 0
    depth_points = mask_points_in_base(inner, depth, intrinsics, camera_pose_in_base)
    if len(depth_points) < 50:
        raise ValueError(f"only {len(depth_points)} valid depth pixels on the plug")
    top_z = float(np.median(depth_points[:, 2]))
    return mask_points_on_plane(mask > 0, intrinsics, camera_pose_in_base, top_z), top_z


def classify_black_plug(geometry):
    """The black plug type name for a plug's measured geometry, or None if it does not look like one plug."""
    major, minor = geometry["major_extent"], geometry["minor_extent"]
    ratio = major / max(minor, 1e-6)
    if not PLAUSIBLE_MAJOR_M[0] <= major <= PLAUSIBLE_MAJOR_M[1] or ratio > PLAUSIBLE_MAX_RATIO:
        return None
    if major < SMALL_OVAL_MAX_MAJOR_M:
        return "small_oval_black"
    if major >= BIG_OVAL_MIN_MAJOR_M or ratio >= BIG_OVAL_MIN_RATIO:
        return "big_oval_black"
    return "big_round_black"


def classify_black_plugs(geometries):
    """Type names for all black plugs seen on the plate (None = does not look like one plug): by area rank when
    exactly three plausible plugs are seen and their areas are clearly apart, else by classify_black_plug."""
    types = [classify_black_plug(g) for g in geometries]
    plausible = [i for i, t in enumerate(types) if t is not None]
    if len(plausible) != len(RANK_TYPES):
        return types
    areas = {i: geometries[i]["major_extent"] * geometries[i]["minor_extent"] for i in plausible}
    ranked = sorted(plausible, key=areas.get)
    if any(areas[b] < RANK_MIN_AREA_RATIO * areas[a] for a, b in zip(ranked, ranked[1:])):
        return types
    for i, name in zip(ranked, RANK_TYPES):
        types[i] = name
    return types


def plug_geometry(points):
    """Centre (x, y, top z), unit principal axis in x/y, and the extents along the principal and minor axes."""
    points = np.asarray(points, float)
    xy = points[:, :2]
    center_xy = np.median(xy, axis=0)
    centred = xy - xy.mean(axis=0)
    _, vectors = np.linalg.eigh(centred.T @ centred)
    major = vectors[:, 1]  # eigh sorts ascending: the last vector has the largest variance
    if major[0] < 0:
        major = -major
    minor = np.array([-major[1], major[0]])
    return {
        "center": np.array([center_xy[0], center_xy[1], float(np.median(points[:, 2]))]),
        "major_axis_xy": major,
        "major_extent": extent_along(points, major),
        "minor_extent": extent_along(points, minor),
    }


def extent_along(points, direction_xy, low=0.2, high=99.8):
    """Width of the points along a horizontal direction (metres). Barely trimmed: a filled outline has few points at
    its ends, so e.g. 1/99 percentiles would underestimate an ellipse by ~8% (the fingers would land on the plug)."""
    projection = np.asarray(points, float)[:, :2] @ np.asarray(direction_xy, float)
    return float(np.percentile(projection, high) - np.percentile(projection, low))


def unit(angle_rad):
    return np.array([np.cos(angle_rad), np.sin(angle_rad)])


def finger_positions(center_xy, closing_xy, open_width, finger_width):
    """x/y of the two finger centres when the gripper is open to `open_width` (inner faces), across `closing_xy`."""
    offset = (open_width / 2 + finger_width / 2) * np.asarray(closing_xy, float)
    return np.asarray(center_xy, float) + offset, np.asarray(center_xy, float) - offset


def finger_clearance(center_xy, closing_xy, open_width, finger_width, obstacle_points_xy):
    """Smallest distance from either finger's footprint (a disc of radius finger_width / 2) to an obstacle point."""
    obstacles = np.asarray(obstacle_points_xy, float).reshape(-1, 2)
    if len(obstacles) == 0:
        return np.inf
    distances = [
        np.min(np.linalg.norm(obstacles - finger, axis=1))
        for finger in finger_positions(center_xy, closing_xy, open_width, finger_width)
    ]
    return float(min(distances) - finger_width / 2)


def closing_candidates(plug_type, geometry):
    """Horizontal closing directions to consider (each also stands for its opposite)."""
    if plug_type in OVAL_TYPES:
        major = geometry["major_axis_xy"]
        return [np.array([-major[1], major[0]])]
    return [unit(np.radians(a)) for a in range(0, 180, ROUND_CANDIDATE_STEP_DEG)]


def tool_rotation(closing_xy, finger_axis="x"):
    """Tool rotation with z straight down and the finger axis (tool x or y) along `closing_xy`."""
    z = np.array([0.0, 0.0, -1.0])
    closing = np.array([closing_xy[0], closing_xy[1], 0.0])
    closing /= np.linalg.norm(closing)
    if finger_axis == "x":
        x = closing
        y = np.cross(z, x)
    elif finger_axis == "y":
        y = closing
        x = np.cross(y, z)
    else:
        raise ValueError(f"finger_axis must be 'x' or 'y', not {finger_axis!r}")
    return np.column_stack([x, y, z])


def rotation_angle(rotation_a, rotation_b):
    return float(np.arccos(np.clip((np.trace(rotation_a.T @ rotation_b) - 1) / 2, -1.0, 1.0)))


def plan_grasp(
    plug_type, geometry, obstacle_points_xy, current_rotation, finger_axis, finger_width, finger_margin, max_open_width
):
    """Pick the closing direction and finger orientation. Returns a dict, or raises ValueError if no grasp fits.

    For every candidate direction (and its opposite): open width = the plug's extent along it + 2 * finger_margin;
    candidates wider than the gripper are dropped; among the rest, the one with the most finger clearance is kept
    (ties within 2 mm go to the smallest wrist rotation from the current orientation)."""
    options = []
    for closing in closing_candidates(plug_type, geometry):
        open_width = extent_along_geometry(geometry, closing) + 2 * finger_margin
        if open_width > max_open_width:
            continue
        clearance = finger_clearance(geometry["center"][:2], closing, open_width, finger_width, obstacle_points_xy)
        for sign in (1.0, -1.0):
            rotation = tool_rotation(sign * closing, finger_axis)
            options.append(
                {
                    "closing_xy": sign * closing,
                    "open_width": open_width,
                    "clearance": clearance,
                    "rotation": rotation,
                    "wrist_turn_rad": rotation_angle(current_rotation, rotation),
                }
            )
    if not options:
        raise ValueError(
            f"the plug is wider than the gripper opening ({max_open_width * 1000:.0f} mm) in every direction"
        )
    best_clearance = max(o["clearance"] for o in options)
    good = [o for o in options if o["clearance"] >= best_clearance - 0.002]
    return min(good, key=lambda o: o["wrist_turn_rad"])


def extent_along_geometry(geometry, direction_xy):
    """The plug's extent along a direction, from its principal / minor extents (ellipse model)."""
    major = geometry["major_axis_xy"]
    cos = abs(float(np.dot(major, direction_xy)))
    sin = np.sqrt(max(0.0, 1 - cos**2))
    a, b = geometry["major_extent"] / 2, geometry["minor_extent"] / 2
    return float(2 * np.sqrt((a * cos) ** 2 + (b * sin) ** 2))


def tcp_pose(rotation, center_xy, tcp_z):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = [center_xy[0], center_xy[1], tcp_z]
    return pose
