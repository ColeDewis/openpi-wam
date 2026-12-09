"""UDP receiver for the WAM recorder/controller packet."""

import socket
import struct
import time


class RecorderReceiver:
    def __init__(self, ip, recv_port, dof=7):
        """
        :param recv_port: The port THIS Python code listens on.
        :param dof: Degrees of freedom (default 7).
        """
        self.dof = dof
        self.recv_port = recv_port

        # Extended payload (base policy + residual policy):
        #   17 DOF-length arrays:
        #     follower_jp, follower_jv, follower_dyngravcomp_torque,
        #     environment_torque, filtered_environment_torque,
        #     leader_jp, leader_jv, leader_dyngravcomp_torque,
        #     human_torque, filtered_human_torque,
        #     policy_jp, policy_jt, policy_torque_scale,
        #     res_policy_jp, res_policy_jt,
        #     ref_policy_torque, ref_torque_policy_jt
        #   follower(cart_pos 3 + quat 4) + leader(cart_pos 3 + quat 4)
        #   gripper_pos, gripper_vel, gripper_torque
        #   'Q' = time_to_chunk_end (ns)
        #   'Q' = res_time_to_chunk_end (ns)
        #   gripper_cmd, manual_gripper_active
        num_doubles = (17 * self.dof) + 17
        self.fmt = f"<{num_doubles}dQQdd"
        self.packet_size = struct.calcsize(self.fmt)

        # Receiver Socket
        self.sock_recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock_recv.bind((ip, self.recv_port))
            self.sock_recv.setblocking(False)  # noqa: FBT003
            print(
                f"UDP [Recorder]: Listening on port {self.recv_port} for "
                f"{self.packet_size}-byte packets"
            )
        except OSError as e:
            print(f"Error binding to port {self.recv_port}: {e}")
            self.sock_recv = None

    def receive_all_new(self):
        """Drain the OS UDP buffer and return every valid packet, in order."""
        if not self.sock_recv:
            return []

        packets = []
        max_size = self.packet_size + 64
        while True:
            try:
                data, _ = self.sock_recv.recvfrom(max_size)
            except BlockingIOError:
                break  # Buffer is empty
            except Exception as e:
                print(f"Receive Error: {e}")
                break
            if len(data) == self.packet_size:
                packets.append(self._unpack(data))
            else:
                print(
                    f"⚠️ Dropping packet! Expected {self.packet_size} bytes, "
                    f"got {len(data)} bytes."
                )
        return packets

    def receive_latest_data(self):
        """
        Drain the OS UDP buffer and return ONLY the most recent packet.

        This ensures Python doesn't fall behind the high-frequency C++ control
        loop.  ``receive_all_new`` is available when every packet is needed.
        """
        packets = self.receive_all_new()
        return packets[-1] if packets else None

    def _unpack(self, data):
        unpacked = struct.unpack(self.fmt, data)
        recv_ts_ns = time.time_ns()  # capture immediately on arrival
        dof = self.dof

        idx_follower_jp = 0
        idx_follower_jv = dof
        idx_follower_dyngravcomp_torque = dof * 2
        idx_environment_torque = dof * 3
        idx_filtered_environment_torque = dof * 4
        idx_leader_jp = dof * 5
        idx_leader_jv = dof * 6
        idx_leader_dyngravcomp_torque = dof * 7
        idx_human_torque = dof * 8
        idx_filtered_human_torque = dof * 9
        idx_policy_jp = dof * 10
        idx_policy_jt = dof * 11
        idx_policy_torque_scale = dof * 12
        idx_res_policy_jp = dof * 13
        idx_res_policy_jt = dof * 14
        idx_ref_policy_torque = dof * 15
        idx_ref_torque_policy_jt = dof * 16
        idx_follower_cart_pos = dof * 17
        idx_follower_quat = dof * 17 + 3
        idx_leader_cart_pos = dof * 17 + 7
        idx_leader_quat = dof * 17 + 10
        idx_gripper_pos = dof * 17 + 14
        idx_gripper_vel = dof * 17 + 15
        idx_gripper_torque = dof * 17 + 16
        idx_time_to_chunk_end = dof * 17 + 17
        idx_res_time_to_chunk_end = dof * 17 + 18
        idx_gripper_cmd = dof * 17 + 19
        idx_manual_gripper_active = dof * 17 + 20

        follower_quat_wxyz = list(unpacked[idx_follower_quat:idx_leader_cart_pos])
        leader_quat_wxyz = list(unpacked[idx_leader_quat:idx_gripper_pos])
        filtered_environment_torque = list(unpacked[idx_filtered_environment_torque:idx_leader_jp])
        filtered_human_torque = list(unpacked[idx_filtered_human_torque:idx_policy_jp])

        return {
            "follower_jp": list(unpacked[idx_follower_jp:idx_follower_jv]),
            "follower_jv": list(unpacked[idx_follower_jv:idx_follower_dyngravcomp_torque]),
            "follower_dyngravcomp_torque": list(unpacked[idx_follower_dyngravcomp_torque:idx_environment_torque]),
            "environment_torque": list(unpacked[idx_environment_torque:idx_filtered_environment_torque]),
            "filtered_environment_torque": filtered_environment_torque,
            "leader_jp": list(unpacked[idx_leader_jp:idx_leader_jv]),
            "leader_jv": list(unpacked[idx_leader_jv:idx_leader_dyngravcomp_torque]),
            "leader_dyngravcomp_torque": list(unpacked[idx_leader_dyngravcomp_torque:idx_human_torque]),
            "human_torque": list(unpacked[idx_human_torque:idx_filtered_human_torque]),
            "filtered_human_torque": filtered_human_torque,
            "policy_jp": list(unpacked[idx_policy_jp:idx_policy_jt]),
            "policy_jt": list(unpacked[idx_policy_jt:idx_policy_torque_scale]),
            "policy_torque_scale": list(unpacked[idx_policy_torque_scale:idx_res_policy_jp]),
            "res_policy_jp": list(unpacked[idx_res_policy_jp:idx_res_policy_jt]),
            "res_policy_jt": list(unpacked[idx_res_policy_jt:idx_ref_policy_torque]),
            "ref_policy_torque": list(unpacked[idx_ref_policy_torque:idx_ref_torque_policy_jt]),
            "ref_torque_policy_jt": list(unpacked[idx_ref_torque_policy_jt:idx_follower_cart_pos]),
            "follower_cart_pos": list(unpacked[idx_follower_cart_pos:idx_follower_quat]),
            "follower_quat_wxyz": follower_quat_wxyz,
            "leader_cart_pos": list(unpacked[idx_leader_cart_pos:idx_leader_quat]),
            "leader_quat_wxyz": leader_quat_wxyz,
            "gripper_pos": unpacked[idx_gripper_pos],
            "gripper_vel": unpacked[idx_gripper_vel],
            "gripper_torque": unpacked[idx_gripper_torque],
            "gripper_cmd": unpacked[idx_gripper_cmd],
            "manual_gripper_active": unpacked[idx_manual_gripper_active],
            "time_to_chunk_end_ns": unpacked[idx_time_to_chunk_end],
            "res_time_to_chunk_end_ns": unpacked[idx_res_time_to_chunk_end],
            "timestamp_ns": recv_ts_ns,
            # Compatibility aliases for the original consumer in main.py.
            "follower_ext_torque": filtered_environment_torque,
            "leader_ext_torque": filtered_human_torque,
            "follower_cart_rot": follower_quat_wxyz,
            "leader_cart_rot": leader_quat_wxyz,
        }

    def close(self):
        if self.sock_recv:
            self.sock_recv.close()
