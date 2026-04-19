"""
Example: Solve IK to reach a single target position.
Compares Jacobian Transpose vs Damped Least Squares.

Run:
    python examples/reach_target.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mpl_toolkits as _mpl_tk, matplotlib as _mpl, os as _os
_good = _os.path.join(_os.path.dirname(_os.path.dirname(_mpl.__file__)), 'mpl_toolkits')
_mpl_tk.__path__ = [_good] + [p for p in _mpl_tk.__path__ if p != _good]
for _k in [_k for _k in sys.modules if 'mpl_toolkits.' in _k]: del sys.modules[_k]

import numpy as np
import matplotlib.pyplot as plt
from robot_ik import RobotArm, IKSolver, IKConfig, plot_robot

robot = RobotArm()
# Target derived from FK at a known valid configuration
q_ref = np.array([0.4, -0.4, 0.2, -1.2, 0.1, 1.3])
target = robot.forward_kinematics(q_ref)[:3, 3]

print(f"Target position: {target.round(4)}")
print(f"Home end-effector: {robot.end_effector_pose(robot.home)[0].round(4)}\n")

# ── Damped Least Squares ──────────────────────────────────────────
solver_dls = IKSolver(robot, IKConfig(method="dls", damping=0.05))
result_dls = solver_dls.solve(target, q_init=robot.home)
print(f"[DLS]       success={result_dls.success}  "
      f"iters={result_dls.iterations:>4d}  "
      f"pos_err={result_dls.position_error*1000:.2f} mm")

# ── Jacobian Transpose ────────────────────────────────────────────
solver_jt = IKSolver(robot, IKConfig(method="transpose", step_size=0.5))
result_jt = solver_jt.solve(target, q_init=robot.home)
print(f"[Transpose] success={result_jt.success}  "
      f"iters={result_jt.iterations:>4d}  "
      f"pos_err={result_jt.position_error*1000:.2f} mm")

# ── Visualise both solutions side by side ────────────────────────
fig = plt.figure(figsize=(14, 6))

ax1 = fig.add_subplot(121, projection="3d")
plot_robot(robot, result_dls.q, ax=ax1, color="royalblue",
           label="DLS solution", target=target)
ax1.set_title("Damped Least Squares")

ax2 = fig.add_subplot(122, projection="3d")
plot_robot(robot, result_jt.q, ax=ax2, color="tomato",
           label="JT solution", target=target)
ax2.set_title("Jacobian Transpose")

plt.suptitle(f"Target: {target}", fontsize=13)
plt.tight_layout()
plt.savefig("reach_target.png", dpi=150)
plt.show()
print("\nSaved → reach_target.png")
