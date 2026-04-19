"""
Inverse kinematics solvers for a 6-DOF robot arm.

Two methods:
  - Jacobian Transpose      — fast, simple, may oscillate near singularities
  - Damped Least Squares    — stable near singularities (Levenberg-Marquardt style)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from .robot import RobotArm


@dataclass
class IKResult:
    q: np.ndarray               # solved joint angles (rad)
    success: bool
    iterations: int
    position_error: float       # metres
    orientation_error: float    # rad


@dataclass
class IKConfig:
    method: str = "dls"             # "dls" | "transpose"
    max_iter: int = 1000
    pos_tol: float = 1e-4           # metres
    ori_tol: float = 1e-3           # rad
    step_size: float = 0.5          # for Jacobian transpose
    damping: float = 0.05           # λ for damped least squares
    pos_weight: float = 1.0
    ori_weight: float = 0.1


def _rotation_error(R_desired: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """
    Orientation error as axis-angle vector (3,).
    Uses the skew-symmetric part of R_err = R_d * R_c^T.
    """
    R_err = R_desired @ R_current.T
    # Extract axis from skew-symmetric part
    err = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ]) * 0.5
    return err


def _task_error(
    robot: RobotArm,
    q: np.ndarray,
    target_pos: np.ndarray,
    target_rot: Optional[np.ndarray],
    cfg: IKConfig,
) -> np.ndarray:
    pos, rot = robot.end_effector_pose(q)
    e_pos = (target_pos - pos) * cfg.pos_weight
    if target_rot is not None:
        e_ori = _rotation_error(target_rot, rot) * cfg.ori_weight
        return np.concatenate([e_pos, e_ori])
    return e_pos


class IKSolver:
    """
    Iterative inverse kinematics using the geometric Jacobian.

    Supports position-only and full 6-DOF (position + orientation) targets.
    """

    def __init__(self, robot: RobotArm, config: Optional[IKConfig] = None):
        self.robot = robot
        self.cfg = config or IKConfig()

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: Optional[np.ndarray] = None,
        q_init: Optional[np.ndarray] = None,
    ) -> IKResult:
        """
        Solve IK for a target end-effector pose.

        Args:
            target_pos:  Desired position [x, y, z] in metres.
            target_rot:  Desired rotation as 3x3 rotation matrix (optional).
            q_init:      Initial joint angles; defaults to robot home config.

        Returns:
            IKResult with solved joints, convergence flag, and errors.
        """
        q = (q_init.copy() if q_init is not None else self.robot.home.copy())
        cfg = self.cfg

        for i in range(cfg.max_iter):
            e = _task_error(self.robot, q, target_pos, target_rot, cfg)
            J = self.robot.jacobian(q)

            # Use only position rows if no orientation target
            if target_rot is None:
                J = J[:3]

            pos_err = np.linalg.norm(e[:3])
            ori_err = np.linalg.norm(e[3:]) if target_rot is not None else 0.0

            if pos_err < cfg.pos_tol and ori_err < cfg.ori_tol:
                return IKResult(q, True, i, pos_err, ori_err)

            dq = self._step(J, e, cfg)
            q = self.robot.clamp_joints(q + dq)

        pos_err = np.linalg.norm(e[:3])
        ori_err = np.linalg.norm(e[3:]) if target_rot is not None else 0.0
        return IKResult(q, False, cfg.max_iter, pos_err, ori_err)

    def _step(self, J: np.ndarray, e: np.ndarray, cfg: IKConfig) -> np.ndarray:
        if cfg.method == "transpose":
            return cfg.step_size * J.T @ e
        # Damped Least Squares: dq = J^T (J J^T + λ²I)^{-1} e
        lam2 = cfg.damping ** 2
        A = J @ J.T + lam2 * np.eye(J.shape[0])
        return J.T @ np.linalg.solve(A, e)

    def solve_trajectory(
        self,
        waypoints: np.ndarray,
        rotations: Optional[list] = None,
        q_init: Optional[np.ndarray] = None,
    ) -> list[IKResult]:
        """
        Solve IK for a sequence of Cartesian waypoints.
        Uses each solution as the seed for the next (warm-starting).
        """
        results = []
        q = q_init if q_init is not None else self.robot.home.copy()
        for idx, wp in enumerate(waypoints):
            rot = rotations[idx] if rotations else None
            result = self.solve(wp, rot, q_init=q)
            results.append(result)
            q = result.q   # warm-start next iteration
        return results
