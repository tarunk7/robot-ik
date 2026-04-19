import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest
from robot_ik import RobotArm, IKSolver, IKConfig


@pytest.fixture
def robot():
    return RobotArm()


@pytest.fixture
def solver(robot):
    return IKSolver(robot, IKConfig(method="dls", max_iter=1000, pos_tol=1e-4))


# ── Forward kinematics ────────────────────────────────────────────

def test_fk_home_shape(robot):
    T = robot.forward_kinematics(robot.home)
    assert T.shape == (4, 4)

def test_fk_home_is_valid_transform(robot):
    T = robot.forward_kinematics(robot.home)
    R = T[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
    assert pytest.approx(np.linalg.det(R), abs=1e-10) == 1.0

def test_fk_full_chain_length(robot):
    chain = robot.forward_kinematics(robot.home, full_chain=True)
    assert len(chain) == robot.n_joints + 1

def test_fk_deterministic(robot):
    q = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    T1 = robot.forward_kinematics(q)
    T2 = robot.forward_kinematics(q)
    assert np.allclose(T1, T2)


# ── Jacobian ─────────────────────────────────────────────────────

def test_jacobian_shape(robot):
    J = robot.jacobian(robot.home)
    assert J.shape == (6, robot.n_joints)

def test_jacobian_numerical(robot):
    """Compare analytic Jacobian to finite-difference estimate."""
    q = np.array([0.1, -0.3, 0.2, -0.5, 0.4, -0.1])
    eps = 1e-6
    J_analytic = robot.jacobian(q)
    p0 = robot.forward_kinematics(q)[:3, 3]

    J_fd = np.zeros((3, robot.n_joints))
    for i in range(robot.n_joints):
        dq = np.zeros(robot.n_joints)
        dq[i] = eps
        p1 = robot.forward_kinematics(q + dq)[:3, 3]
        J_fd[:, i] = (p1 - p0) / eps

    assert np.allclose(J_analytic[:3], J_fd, atol=1e-5)


# ── Inverse kinematics ────────────────────────────────────────────

def test_ik_reachable_target(solver, robot):
    # Derive target from FK at a known valid config — guaranteed reachable
    q_ref = np.array([0.5, -0.3, 0.2, -1.0, 0.1, 0.5])
    target = robot.forward_kinematics(q_ref)[:3, 3]

    result = solver.solve(target, q_init=robot.home)
    assert result.position_error < 2e-3   # within 2 mm

def test_ik_position_accuracy(solver, robot):
    # Targets computed from FK at valid configs — inside actual workspace
    configs = [
        np.array([0.0, -0.5, 0.0, -1.2, 0.0, 1.0]),
        np.array([0.3, -0.4, 0.1, -1.8, 0.2, 1.2]),
        np.array([-0.3, -0.4, -0.1, -1.8, -0.2, 1.2]),
    ]
    for q_ref in configs:
        target = robot.forward_kinematics(q_ref)[:3, 3]
        result = solver.solve(target, q_init=robot.home)
        ee_pos, _ = robot.end_effector_pose(result.q)
        err = np.linalg.norm(ee_pos - target)
        assert err < 5e-3, f"Error={err*1000:.1f} mm for config {q_ref}"

def test_ik_joint_limits_respected(solver, robot):
    target = np.array([0.5, 0.1, 0.35])
    result = solver.solve(target)
    limits = robot.joint_limits
    assert np.all(result.q >= limits[:, 0] - 1e-9)
    assert np.all(result.q <= limits[:, 1] + 1e-9)

def test_ik_trajectory(solver, robot):
    # Waypoints derived from FK at valid configs
    configs = [
        np.array([0.0,  -0.4,  0.1, -1.5,  0.0, 1.5]),
        np.array([0.2,  -0.4,  0.0, -1.5,  0.1, 1.5]),
        np.array([-0.2, -0.4, -0.1, -1.5, -0.1, 1.5]),
    ]
    waypoints = np.array([robot.forward_kinematics(q)[:3, 3] for q in configs])
    results = solver.solve_trajectory(waypoints, q_init=robot.home)
    assert len(results) == len(waypoints)
    for r in results:
        assert r.position_error < 5e-3

def test_ik_methods_both_converge(robot):
    q_ref = np.array([0.0, -0.5, 0.0, -1.2, 0.0, 1.0])
    target = robot.forward_kinematics(q_ref)[:3, 3]
    for method in ("dls", "transpose"):
        cfg = IKConfig(method=method, max_iter=1000)
        result = IKSolver(robot, cfg).solve(target, q_init=robot.home)
        assert result.position_error < 5e-3, f"{method} failed"
