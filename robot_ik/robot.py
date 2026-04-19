"""
Forward kinematics for a 6-DOF robot arm using Denavit-Hartenberg parameters.
DH convention: Craig (modified) — each frame defined by (a, alpha, d, theta).
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class DHLink:
    a: float       # link length (m)
    alpha: float   # link twist (rad)
    d: float       # link offset (m)
    theta: float   # joint angle offset (rad)
    limit: Tuple[float, float] = (-np.pi, np.pi)


def dh_transform(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """4x4 homogeneous transform from DH parameters (modified Craig convention)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct,       -st,      0,       a      ],
        [st * ca,  ct * ca,  -sa,     -sa * d],
        [st * sa,  ct * sa,   ca,      ca * d],
        [0,        0,         0,       1     ],
    ])


class RobotArm:
    """
    6-DOF robot arm with Franka Panda-like DH parameters.
    Provides forward kinematics and Jacobian computation.
    """

    def __init__(self):
        # Franka Panda approximate DH parameters (modified convention)
        self.links: List[DHLink] = [
            DHLink(a=0.0,     alpha=0.0,       d=0.333,  theta=0.0, limit=(-2.897, 2.897)),
            DHLink(a=0.0,     alpha=-np.pi/2,  d=0.0,    theta=0.0, limit=(-1.763, 1.763)),
            DHLink(a=0.0,     alpha=np.pi/2,   d=0.316,  theta=0.0, limit=(-2.897, 2.897)),
            DHLink(a=0.0825,  alpha=np.pi/2,   d=0.0,    theta=0.0, limit=(-3.072, -0.070)),
            DHLink(a=-0.0825, alpha=-np.pi/2,  d=0.384,  theta=0.0, limit=(-2.897, 2.897)),
            DHLink(a=0.0,     alpha=np.pi/2,   d=0.0,    theta=0.0, limit=(-0.018, 3.752)),
        ]
        self.n_joints = len(self.links)
        # Valid "ready" pose — joint 3 must be negative (range: -3.07 to -0.07)
        self.home = np.array([0.0, -0.3, 0.0, -1.5, 0.0, 1.5])

    @property
    def joint_limits(self) -> np.ndarray:
        return np.array([link.limit for link in self.links])

    def forward_kinematics(
        self, q: np.ndarray, full_chain: bool = False
    ) -> np.ndarray | List[np.ndarray]:
        """
        Compute end-effector pose (or full chain) given joint angles q (rad).

        Returns:
            4x4 transform (end-effector) or list of 4x4 transforms (full chain).
        """
        T = np.eye(4)
        chain = [T.copy()]
        for i, link in enumerate(self.links):
            theta = q[i] + link.theta
            T = T @ dh_transform(link.a, link.alpha, link.d, theta)
            chain.append(T.copy())
        return chain if full_chain else T

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """
        Geometric Jacobian (6 x n_joints): maps joint velocities to
        end-effector linear + angular velocity [vx,vy,vz, wx,wy,wz].
        """
        chain = self.forward_kinematics(q, full_chain=True)
        T_ee = chain[-1]
        p_ee = T_ee[:3, 3]

        J = np.zeros((6, self.n_joints))
        for i in range(self.n_joints):
            # Modified DH (Craig): joint i rotates about z of frame {i+1}
            T_i = chain[i + 1]
            z_i = T_i[:3, 2]
            p_i = T_i[:3, 3]
            J[:3, i] = np.cross(z_i, p_ee - p_i)
            J[3:, i] = z_i

        return J

    def end_effector_pose(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (position [3], rotation_matrix [3x3]) of end-effector."""
        T = self.forward_kinematics(q)
        return T[:3, 3], T[:3, :3]

    def clamp_joints(self, q: np.ndarray) -> np.ndarray:
        limits = self.joint_limits
        return np.clip(q, limits[:, 0], limits[:, 1])
