"""7-DoF differential QP-IK powered by MuJoCo + Mink (DAQP) with CBF margin."""
from __future__ import annotations

import mink
import mujoco
import numpy as np


class _FeasibleConfigurationLimit(mink.ConfigurationLimit):
    """ConfigurationLimit that stays feasible (`dq=0` allowed) inside the CBF margin."""

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> mink.limits.Constraint:
        c = super().compute_qp_inequalities(configuration, dt)
        if c.h is not None:
            c = mink.limits.Constraint(G=c.G, h=np.maximum(c.h, 0.0))
        return c


class MinkDifferentialIK:
    """7-DoF differential QP-IK powered by MuJoCo + Mink (DAQP)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        comfort_q: np.ndarray,
        v_max: np.ndarray,
        *,
        position_cost: float = 10.0,
        orientation_cost: float = 0.8,
        posture_cost: float = 0.45,
        posture_gain: float = 0.30,
        damping_cost: float = 1.0,
        lm_damping: float = 0.08,
        solver_damping: float = 2e-2,
        ee_gain: float = 0.5,
        solver: str = "daqp",
        enable_cbf_margin: bool = True,
    ) -> None:
        self.model = model
        self.dof = int(model.nq)
        self.lower = model.jnt_range[:, 0].copy()
        self.upper = model.jnt_range[:, 1].copy()
        self.comfort_q = np.clip(np.asarray(comfort_q, dtype=float), self.lower, self.upper)
        self.v_max = np.asarray(v_max, dtype=float).copy()
        self.solver = solver
        self.solver_damping = float(solver_damping)
        self.enable_cbf_margin = bool(enable_cbf_margin)

        self.configuration = mink.Configuration(model, self.comfort_q.copy())
        self.ee_task = mink.FrameTask(
            frame_name="tcp",
            frame_type="site",
            position_cost=position_cost,
            orientation_cost=orientation_cost,
            lm_damping=lm_damping,
        )
        self.ee_task.gain = float(ee_gain)
        self.posture_task = mink.PostureTask(model, cost=posture_cost)
        self.posture_task.gain = float(posture_gain)
        self.posture_task.set_target(self.comfort_q.copy())
        self.damping_task = mink.DampingTask(model, cost=damping_cost)
        self.tasks = [self.ee_task, self.posture_task, self.damping_task]

        vel_map = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): float(self.v_max[j])
            for j in range(self.dof)
        }
        cfg_limit = (
            _FeasibleConfigurationLimit(model, gain=0.5, min_distance_from_limits=0.12)
            if self.enable_cbf_margin
            else mink.ConfigurationLimit(model)
        )
        self.limits = [
            cfg_limit,
            mink.VelocityLimit(model, vel_map),
        ]

    def reset(self, q: np.ndarray) -> None:
        q_clipped = np.clip(np.asarray(q, dtype=float).reshape(self.dof), self.lower, self.upper)
        self.configuration.update(q_clipped)

    def fk(self, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if q is not None:
            self.reset(q)
        tf = self.configuration.get_transform_frame_to_world("tcp", "site")
        return tf.translation().copy(), tf.rotation().as_matrix().copy()

    def step(
        self,
        p_tgt: np.ndarray,
        r_tgt: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        mat = np.eye(4, dtype=float)
        mat[:3, :3] = np.asarray(r_tgt, dtype=float).reshape(3, 3)
        mat[:3, 3] = np.asarray(p_tgt, dtype=float).reshape(3)
        self.ee_task.set_target(mink.SE3.from_matrix(mat))
        vel = mink.solve_ik(
            self.configuration,
            self.tasks,
            dt,
            solver=self.solver,
            damping=self.solver_damping,
            safety_break=False,
            limits=self.limits,
        )
        self.configuration.integrate_inplace(vel, dt)
        q_out = np.clip(self.configuration.q.copy(), self.lower, self.upper)
        return q_out, np.asarray(vel, dtype=float).copy()
