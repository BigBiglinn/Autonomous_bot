"""Bird's-eye-view plot of points + 3D boxes (LiDAR frame)."""
import matplotlib.pyplot as plt
import numpy as np


def box_corners_bev(box):
    """4 BEV corners of a box x,y,z,dx,dy,dz,yaw."""
    x, y, _, dx, dy, _, yaw = box
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]]) / 2
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + [x, y]


def plot_bev(points, boxes=(), names=(), pc_range=None, ax=None, title="", color="r"):
    """points may be None to draw only boxes onto an existing ax."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 10))
    if points is not None:
        ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], s=0.3, cmap="viridis")
    for i, b in enumerate(boxes):
        cor = box_corners_bev(b)
        ax.plot(*np.vstack([cor, cor[:1]]).T, "-", color=color, lw=1.2)
        # heading tick: centre -> front edge
        front = cor[:2].mean(0)
        ax.plot([b[0], front[0]], [b[1], front[1]], "-", color=color, lw=1.2)
        if len(names):
            ax.text(b[0], b[1], str(names[i]), color=color, fontsize=7)
    if pc_range is not None:
        ax.set_xlim(pc_range[0], pc_range[3]); ax.set_ylim(pc_range[1], pc_range[4])
    ax.set_aspect("equal"); ax.set_xlabel("x forward (m)"); ax.set_ylabel("y left (m)")
    if title:
        ax.set_title(title)
    return ax
