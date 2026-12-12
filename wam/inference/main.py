"""Run one base policy and one residual policy on the real robot.

Example:
uv run python -m wam.inference.main \
    --base_policy dmp \
    --base_horizon 1000 \
    --res_policy rlpd \
    --res_checkpoint /home/serg/projects/openpi-wam/checkpoints/hil/test_rlpd \
    --res_data_dir /home/serg/projects/openpi-wam/interventions/test_rlpd

pure teleop offline intialization

uv run python -m wam.inference.main \
    --demo_only \
    --res_data_dir /home/serg/projects/openpi-wam/interventions/test_rlpd
    """

import argparse
import multiprocessing

from termcolor import cprint

from policy_interface import Runner, PolicyTemplate
from wam.inference.hil_policy import HilPolicy
from wam.inference.openpi_policy import OpenPIPolicy


def build_policy(
    kind: str,
    *,
    checkpoint: str,
    model_config: str,
    data_dir: str,
    trajectory: str,
    dof: int,
    loop_hz: int,
    action_horizon: int,
    base_horizon: int,
    use_gripper: bool,
    debug: bool,
    demo_only: bool = False,
) -> PolicyTemplate | None:
    if demo_only:
        return HilPolicy(checkpoint, data_dir, dof=dof, demo_only=True)
    if kind == "none":
        return None
    if kind == "dmp":
        from wam.inference.dmp_policy import DMPPolicy

        return DMPPolicy(
            trajectory,
            dt=1.0 / loop_hz,
            dof=dof,
            use_gripper=use_gripper,
            horizon=base_horizon,
        )
    if kind == "openpi":
        return OpenPIPolicy(
            checkpoint,
            model_config,
            "libero",
            debug=debug,
            dof=dof,
            action_horizon=action_horizon,
        )

    policy = HilPolicy(checkpoint, data_dir, dof=dof)
    if kind == "rlpd":
        if policy.algorithm != "rlpd":
            raise ValueError(f"Expected an RLPD checkpoint, got {policy.algorithm}")
    elif policy.encoder_config.kind != kind:
        raise ValueError(
            f"policy {kind} but {checkpoint}/config.json was trained with "
            f"encoder kind {policy.encoder_config.kind!r}"
        )
    cprint(
        f"[HIL] {kind} loaded from {checkpoint} (image_size={policy.image_size})",
        "green",
    )
    return policy


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser(description="Run base + residual policies")

    # Network config
    parser.add_argument("--ip", type=str, default="127.0.0.1", help="Remote UDP IP")
    parser.add_argument("--recv_port", type=int, default=6554, help="UDP receive port")
    parser.add_argument("--dof", type=int, default=7, help="Degrees of freedom")

    # Base policy
    parser.add_argument(
        "--base_policy",
        choices=["none", "dmp", "openpi", "hilserl", "rltoken", "timm", "rlpd"],
        default="none",
    )
    parser.add_argument("--base_trajectory", type=str, default="/home/serg/projects/wam-ros-docker/wam_ws/src/wam_haptic_dmps/dataset/episode_0.hdf5")
    parser.add_argument("--base_checkpoint", type=str, default="")
    parser.add_argument("--base_config", type=str, default="haptic_wam_pi05")
    parser.add_argument("--base_data_dir", type=str, default="./interventions")
    parser.add_argument("--base_use_gripper", action="store_true")
    parser.add_argument("--base_horizon", type=int, default=1000)
    parser.add_argument("--base_leader_port", type=int, default=10000)
    parser.add_argument("--base_follower_port", type=int, default=20000)

    # Residual policy
    parser.add_argument(
        "--res_policy",
        choices=["none", "dmp", "openpi", "hilserl", "rltoken", "timm", "rlpd"],
        default="none",
    )
    parser.add_argument("--res_checkpoint", type=str, default="")
    parser.add_argument("--res_config", type=str, default="haptic_wam_pi05")
    parser.add_argument("--res_data_dir", type=str, default="./interventions")
    parser.add_argument("--res_trajectory", type=str, default="")
    parser.add_argument("--res_use_gripper", action="store_true")
    parser.add_argument("--res_horizon", type=int, default=1000)
    parser.add_argument("--res_leader_port", type=int, default=10001)
    parser.add_argument("--res_follower_port", type=int, default=20001)

    # Camera config
    parser.add_argument("--wrist_cam", type=str, default="18475182")
    parser.add_argument("--front_cam", type=str, default="18475176")

    # System config
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--loop_hz", type=int, default=10)
    parser.add_argument("--action_horizon", type=int, default=5)

    parser.add_argument("--demo_only", action="store_true")

    args = parser.parse_args()
    if args.demo_only and (args.base_policy != "none" or args.offline):
        parser.error("--demo_only requires --base_policy none and real robot telemetry")

    base_policy = build_policy(
        args.base_policy,
        checkpoint=args.base_checkpoint,
        model_config=args.base_config,
        data_dir=args.base_data_dir,
        trajectory=args.base_trajectory,
        dof=args.dof,
        loop_hz=args.loop_hz,
        action_horizon=args.action_horizon,
        base_horizon=args.base_horizon,
        use_gripper=args.base_use_gripper,
        debug=args.debug,
    )
    res_policy = build_policy(
        args.res_policy,
        checkpoint=args.res_checkpoint,
        model_config=args.res_config,
        data_dir=args.res_data_dir,
        trajectory=args.res_trajectory,
        dof=args.dof,
        loop_hz=args.loop_hz,
        action_horizon=args.action_horizon,
        base_horizon=args.res_horizon,
        use_gripper=args.res_use_gripper,
        debug=args.debug,
        demo_only=args.demo_only,
    )

    teleop = Runner(
        remote_ip=args.ip,
        recv_port=args.recv_port,
        dof=args.dof,
        camera_configs={
            "wrist_image": {"serial": args.wrist_cam, "exposure_time": 12000, "gain": 8, "fps": 45},
            # "front_image": {"serial": args.front_cam, "exposure_time": 7000, "gain": 8, "fps": 45},
        },
        base_policy=base_policy,
        base_ports=(args.base_leader_port, args.base_follower_port),
        res_policy=res_policy,
        res_ports=(args.res_leader_port, args.res_follower_port),
        loop_hz=args.loop_hz,
        debug=args.debug,
        offline=args.offline,
    )

    teleop.run()
