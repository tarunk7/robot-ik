"""
3D visualizer for robot arm configurations and trajectories.
Uses matplotlib — no ROS or Isaac Sim required.
"""

import numpy as np
import sys
from typing import List, Optional
from .robot import RobotArm


def _ensure_3d():
    """Re-register 3D projection if the ROS2 environment loaded the wrong mpl_toolkits."""
    import os
    import matplotlib
    import matplotlib.projections
    if '3d' in matplotlib.projections.get_projection_names():
        return
    # Point mpl_toolkits at the same site-packages as our matplotlib install
    import mpl_toolkits
    good_path = os.path.join(os.path.dirname(os.path.dirname(matplotlib.__file__)), 'mpl_toolkits')
    mpl_toolkits.__path__ = [good_path] + [p for p in mpl_toolkits.__path__ if p != good_path]
    for k in [k for k in sys.modules if 'mpl_toolkits.' in k]:
        del sys.modules[k]
    from mpl_toolkits.mplot3d import Axes3D
    matplotlib.projections.register_projection(Axes3D)


def _joint_positions(robot: RobotArm, q: np.ndarray) -> np.ndarray:
    chain = robot.forward_kinematics(q, full_chain=True)
    return np.array([T[:3, 3] for T in chain])


def plot_robot(
    robot: RobotArm,
    q: np.ndarray,
    ax=None,
    color: str = "royalblue",
    label: str = "robot",
    target: Optional[np.ndarray] = None,
):
    """Plot a single robot configuration in 3D."""
    import matplotlib.pyplot as plt
    _ensure_3d()
    if ax is None:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection="3d")

    pts = _joint_positions(robot, q)

    # Links
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2],
            "o-", color=color, linewidth=3, markersize=6, label=label)

    # End-effector frame axes
    T_ee = robot.forward_kinematics(q)
    origin = T_ee[:3, 3]
    scale = 0.05
    colors_axes = ["red", "green", "blue"]
    labels_axes = ["X", "Y", "Z"]
    for j in range(3):
        ax.quiver(*origin, *T_ee[:3, j] * scale,
                  color=colors_axes[j], linewidth=2)

    if target is not None:
        ax.scatter(*target, color="gold", s=120, zorder=5,
                   marker="*", label="target")

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    return ax


def plot_trajectory(
    robot: RobotArm,
    joint_trajectory: List[np.ndarray],
    waypoints: Optional[np.ndarray] = None,
    title: str = "End-Effector Trajectory",
) -> None:
    """Plot end-effector path for a sequence of joint configurations."""
    import matplotlib.pyplot as plt
    _ensure_3d()
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ee_positions = np.array([
        robot.forward_kinematics(q)[:3, 3] for q in joint_trajectory
    ])

    # Fade from blue to red along the path
    n = len(ee_positions)
    for i in range(n - 1):
        t = i / max(n - 1, 1)
        color = (t, 0.2, 1 - t)
        ax.plot(
            ee_positions[i:i+2, 0],
            ee_positions[i:i+2, 1],
            ee_positions[i:i+2, 2],
            color=color, linewidth=2,
        )

    ax.scatter(*ee_positions[0], color="green", s=100, zorder=5, label="start")
    ax.scatter(*ee_positions[-1], color="red", s=100, zorder=5, label="end")

    if waypoints is not None:
        ax.scatter(waypoints[:, 0], waypoints[:, 1], waypoints[:, 2],
                   color="gold", s=80, marker="*", label="waypoints", zorder=6)

    ax.set_title(title)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_joint_angles(
    joint_trajectory: List[np.ndarray],
    title: str = "Joint Angles Over Trajectory",
) -> None:
    """Plot all joint angles across a trajectory."""
    import matplotlib.pyplot as plt
    traj = np.array(joint_trajectory)
    n_joints = traj.shape[1]
    fig, axes = plt.subplots(n_joints, 1, figsize=(10, 2 * n_joints), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(np.degrees(traj[:, i]), linewidth=2)
        ax.set_ylabel(f"J{i+1} (°)")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Waypoint index")
    axes[0].set_title(title)
    plt.tight_layout()
    plt.show()
