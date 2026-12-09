from pathlib import Path

import numpy as np

from openpi.shared import normalize
from wam.inference.hil_encoder import discrete_gripper


class JointActionNormalizer:
    def __init__(self):
        path = Path(__file__).resolve().parents[1] / "config/hil"
        stats = normalize.load(path)["actions"]

        low = np.asarray(stats.q01, np.float32)
        high = np.asarray(stats.q99, np.float32)

        if (
            low.shape != (7,)
            or high.shape != (7,)
            or not np.isfinite([low, high]).all()
            or np.any(high < low)
        ):
            raise ValueError("Invalid joint action bounds")

        self.center = (high + low) / 2
        self.scale = (high - low) / 2

    def normalize(self, jp):
        action = (
            (np.asarray(jp, np.float32) - self.center)
            / np.maximum(self.scale, 1e-8)
        )
        return np.clip(action, -1, 1)

    def unnormalize(self, action):
        action = np.asarray(action, np.float32)
        if not np.isfinite(action).all():
            raise ValueError("Non-finite policy action")

        return self.center + self.scale * np.clip(action, -1, 1)

    def demonstration_action(self, low_dim, use_gripper):
        action = self.normalize(low_dim["leader_jp"])
        if use_gripper:
            gripper = discrete_gripper(float(low_dim.get("gripper_cmd", low_dim.get("gripper_pos", 0.0))))
            action = np.concatenate([action, [gripper]]).astype(np.float32)
        return action
