"""
Example: Follow a circular Cartesian trajectory.

Generates 36 waypoints around a circle in the XY plane,
solves IK for each, and plots the end-effector path + joint angles.

Run:
    python examples/trajectory.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mpl_toolkits as _mpl_tk, matplotlib as _mpl, os as _os
_good = _os.path.join(_os.path.dirname(_os.path.dirname(_mpl.__file__)), 'mpl_toolkits')
_mpl_tk.__path__ = [_good] + [p for p in _mpl_tk.__path__ if p != _good]
for _k in [_k for _k in sys.modules if 'mpl_toolkits.' in _k]: del sys.modules[_k]

import numpy as np
from robot_ik import RobotArm, IKSolver, IKConfig
from robot_ik import plot_trajectory, plot_joint_angles

robot = RobotArm()
solver = IKSolver(robot, IKConfig(method="dls", damping=0.05, max_iter=500))

# Circular path inside the actual workspace (z~0.9, x~0.2, r=0.08 m)
N = 36
theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
cx, cy, cz = 0.20, 0.0, 0.90
radius = 0.08

waypoints = np.column_stack([
    cx + radius * np.cos(theta),
    cy + radius * np.sin(theta),
    np.full(N, cz),
])

print(f"Solving IK for {N} waypoints on a circle (r={radius}m)...")
results = solver.solve_trajectory(waypoints)

successes = sum(r.success for r in results)
errors_mm = [r.position_error * 1000 for r in results]

print(f"Converged: {successes}/{N}")
print(f"Mean position error: {np.mean(errors_mm):.2f} mm")
print(f"Max  position error: {np.max(errors_mm):.2f} mm")

joint_traj = [r.q for r in results]

plot_trajectory(robot, joint_traj, waypoints=waypoints,
                title="Circular End-Effector Trajectory")

plot_joint_angles(joint_traj,
                  title="Joint Angles Along Circle")
