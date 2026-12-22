import numpy as np
from shapely.geometry import Polygon

def fit_min_area_box(points, angle_step=1.0, criterion="area", d0=0.05):
    """Fit an oriented box to a cluster. criterion: 'area' or 'closeness'."""
    xy = points[:, :2]
    best = None

    for angle in np.arange(0.0, 90.0, angle_step):
        t = np.radians(angle)
        u = xy[:, 0] * np.cos(t) + xy[:, 1] * np.sin(t)
        v = -xy[:, 0] * np.sin(t) + xy[:, 1] * np.cos(t)
        area = (u.max() - u.min()) * (v.max() - v.min())

        if criterion == "area":
            cost = area
        else:
            # distance of every point to its nearest box edge; near an edge scores high
            d = np.minimum.reduce([u - u.min(), u.max() - u, v - v.min(), v.max() - v])
            cost = -np.sum(1.0 / np.maximum(d, d0))

        if best is None or cost < best["cost"]:
            best = {"cost": cost, "area": area, "angle": angle,
                    "u": (u.min(), u.max()), "v": (v.min(), v.max())}

    # (everything below this line stays exactly as it is)

    # box centre in the turned (u, v) view, then back to x, y
    t = np.radians(best["angle"])
    cu = (best["u"][0] + best["u"][1]) / 2
    cv = (best["v"][0] + best["v"][1]) / 2
    cx = cu * np.cos(t) - cv * np.sin(t)
    cy = cu * np.sin(t) + cv * np.cos(t)

    size_u = best["u"][1] - best["u"][0]
    size_v = best["v"][1] - best["v"][0]

    # the longer side is the length; the yaw is the direction of that side
    if size_u >= size_v:
        length, width, yaw = size_u, size_v, best["angle"]
    else:
        length, width, yaw = size_v, size_u, best["angle"] + 90.0

    z_min, z_max = points[:, 2].min(), points[:, 2].max()
    return {
        "center": np.array([cx, cy, (z_min + z_max) / 2]),
        "size": (length, width, z_max - z_min),
        "yaw": yaw,
        "area": best["area"],
    }

def box_corners_2d(cx, cy, length, width, yaw_deg):
    """Four top-down corners of a box, in order."""
    a = np.radians(yaw_deg)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [length / 2, width / 2]
    return local @ rotation.T + [cx, cy]

PRIORS = {"car": (4.5, 1.9), "ped": (0.7, 0.7)}    # typical (length, width) in metres


def apply_size_prior(fit, kind):
    """Grow a too-small box to a typical size, extending away from the sensor (the origin)."""
    yaw = np.radians(fit["yaw"])
    axes = [np.array([np.cos(yaw), np.sin(yaw)]),       # along the length
            np.array([-np.sin(yaw), np.cos(yaw)])]      # along the width

    start = fit["center"][:2].copy()
    centre = fit["center"].copy()
    sizes = []
    for axis, size, prior in zip(axes, fit["size"][:2], PRIORS[kind]):
        grow = max(prior - size, 0.0)                    # only grow, never shrink
        side = 1.0 if start @ axis >= 0 else -1.0        # +1: the far side is the positive side
        centre[:2] += side * grow / 2 * axis             # near edge stays where it was
        sizes.append(size + grow)

    return {"center": centre, "size": (sizes[0], sizes[1], fit["size"][2]),
            "yaw": fit["yaw"], "area": fit["area"]}


def box_iou_2d(a, b):
    """Top-down IoU of two boxes given as (cx, cy, length, width, yaw_deg)."""
    pa, pb = Polygon(box_corners_2d(*a)), Polygon(box_corners_2d(*b))
    inter = pa.intersection(pb).area
    return inter / (pa.area + pb.area - inter)


def compare_to_annotation(fit, box):
    """Centre, length, width, yaw errors and box IoU of a fit against a nuScenes box."""
    length, width = box.wlh[1], box.wlh[0]
    R = box.rotation_matrix
    gt_yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))    # direction of the length axis

    centre_err = np.linalg.norm(fit["center"][:2] - box.center[:2])
    yaw_err = abs(fit["yaw"] - gt_yaw) % 180              # front/back cannot be told apart
    yaw_err = min(yaw_err, 180 - yaw_err)
    iou = box_iou_2d(
        (fit["center"][0], fit["center"][1], fit["size"][0], fit["size"][1], fit["yaw"]),
        (box.center[0], box.center[1], length, width, gt_yaw),
    )
    return centre_err, fit["size"][0] - length, fit["size"][1] - width, yaw_err, iou