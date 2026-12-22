import numpy as np

from src.detection.box_fitting import fit_min_area_box

rng = np.random.default_rng(0)


def make_car(yaw_deg, centre, sides="all", length=4.5, width=1.9, height=1.5):
    """Points on a car outline: all four sides, or just two (what a sensor sees)."""
    t = rng.uniform(-length / 2, length / 2, 30)
    s = rng.uniform(-width / 2, width / 2, 14)
    long_a = np.column_stack([t, np.full(30, -width / 2)])
    long_b = np.column_stack([t, np.full(30, width / 2)])
    short_a = np.column_stack([np.full(14, -length / 2), s])
    short_b = np.column_stack([np.full(14, length / 2), s])
    parts = [long_a, long_b, short_a, short_b] if sides == "all" else [long_a, short_a]

    a = np.radians(yaw_deg)
    rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = np.vstack(parts) @ rotation.T + centre[:2]
    z = rng.uniform(centre[2] - height / 2, centre[2] + height / 2, len(xy))
    return np.column_stack([xy, z])


centre = np.array([10.0, 5.0, 0.75])

for yaw in [0, 30, 120]:
    box = fit_min_area_box(make_car(yaw, centre))
    print(f"true yaw {yaw:3d}: fitted yaw {box['yaw']:5.1f}, "
          f"size {np.round(box['size'], 2)}, centre {np.round(box['center'], 2)}")

# a sensor sees only two sides of a car: the L-shape
box = fit_min_area_box(make_car(30, centre, sides="two"), criterion="closeness")
print(f"closeness, L-shape, true yaw 30: fitted yaw {box['yaw']:5.1f}, "
      f"size {np.round(box['size'], 2)}, centre {np.round(box['center'], 2)}")