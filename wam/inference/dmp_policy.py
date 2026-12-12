"""DMP base policy for the real WAM robot.

The trajectory is loaded from an HDF5 episode written by ``HDF5Recorder``.
The DMP emits absolute joint positions; the residual policy and controller
handle the correction on top of that target.
"""

from __future__ import annotations

import h5py
import numpy as np
from movement_primitives.dmp import DMP

from policy_interface import PolicyTemplate


class DMPPolicy(PolicyTemplate):
    """Fit a DMP to a recorded trajectory and send its open-loop rollout once per episode."""

    def __init__(
        self,
        trajectory_path: str,
        *,
        dt: float,
        dof: int = 7,
        use_gripper: bool = False,
        horizon: int = 1000,
        n_weights_per_dim: int = 20,
    ):
        if dt <= 0 or horizon < 1:
            raise ValueError("dt and horizon must be positive")
        self.dt = dt
        trajectory = self._load_trajectory(trajectory_path, dof, use_gripper, self.dt)

        execution_time = (len(trajectory) - 1) * self.dt
        self.dmp = DMP(
            n_dims=trajectory.shape[1],
            dt=self.dt,
            n_weights_per_dim=n_weights_per_dim,
        )
        time = np.linspace(0.0, execution_time, len(trajectory))
        self.dmp.imitate(time, trajectory)
        self.dmp.set_execution_time_(execution_time)
        self.goal = trajectory[-1].copy()

        self.dof = dof
        self.use_gripper = use_gripper
        self.horizon = horizon
        self.action_size = dof + int(use_gripper)
        self.needs_images = False
        self.image_size = None

        self._rollout: np.ndarray | None = None
        self.start()

    @staticmethod
    def _load_trajectory(path: str, dof: int, use_gripper: bool, dt: float) -> np.ndarray:
        with h5py.File(path, "r") as f:
            # New episodes contain full-rate states and aligned observations.
            state = f["raw_low_dim"] if "raw_low_dim" in f else f["low_dim"]
            trajectory = np.asarray(state["leader_jp"], np.float64)
            if trajectory.shape[1] != dof:
                raise ValueError(f"trajectory has {trajectory.shape[1]} joints, expected {dof}")
            if use_gripper:
                gripper = np.asarray(state["gripper_pos"], np.float64).reshape(-1, 1)
                trajectory = np.concatenate([trajectory, gripper], axis=1)
            timestamp_key = "robot_state_sampled_ns" if "robot_state_sampled_ns" in state else "timestamp_ns"
            timestamps = np.asarray(state[timestamp_key], dtype=np.int64)

        # Resample either 500 Hz or 10 Hz recordings at the DMP execution rate.
        timestamps, indices = np.unique(timestamps, return_index=True)
        trajectory = trajectory[indices]
        if len(timestamps) < 2 or timestamps[0] <= 0:
            raise ValueError("DMP demonstration needs at least two valid state timestamps")
        times = (timestamps - timestamps[0]) / 1e9
        sample_times = np.linspace(0, times[-1], max(2, round(times[-1] / dt) + 1))
        return np.column_stack([
            np.interp(sample_times, times, trajectory[:, i])
            for i in range(trajectory.shape[1])
        ])

    def start(self) -> None:
        self._rollout = None

    def infer(self, obs: dict) -> np.ndarray | None:
        if self._rollout is not None:
            return None

        low_dim = obs["low_dim"]
        start_y = list(np.asarray(low_dim["leader_jp"], np.float64))
        start_yd = list(np.asarray(low_dim.get("leader_jv", np.zeros(self.dof)), np.float64))
        if self.use_gripper:
            start_y.append(float(low_dim.get("gripper_pos", 0.0)))
            start_yd.append(float(low_dim.get("gripper_vel", 0.0)))

        self.dmp.reset()
        self.dmp.configure(
            start_y=np.asarray(start_y),
            start_yd=np.asarray(start_yd),
            goal_y=self.goal,
        )
        _, rollout = self.dmp.open_loop()
        if not 1 <= len(rollout) <= self.horizon:
            raise ValueError(f"DMP rollout has {len(rollout)} points; horizon is {self.horizon}")
        self._rollout = rollout.astype(np.float32)
        return self._rollout
