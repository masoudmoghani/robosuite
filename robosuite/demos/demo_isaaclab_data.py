"""
OSC-based Absolute Cartesian Control for Robosuite
Loads end-effector positions, quaternions, and actions from HDF5 files.
"""

import numpy as np
import robosuite as suite
import h5py
import time
import argparse
from robosuite.controllers.composite.composite_controller_factory import refactor_composite_controller_config
import robosuite.utils.transform_utils as T

def create_osc_env(robot_name="Panda"):
    """Create environment with OSC_POSE controller."""
    controller_config = suite.load_part_controller_config(default_controller="OSC_POSE")
    controller_configs = refactor_composite_controller_config(controller_config, robot_name, ["right"])

    return suite.make(
        env_name="Lift",
        robots=robot_name,
        controller_configs=controller_configs,
        has_renderer=True,
        has_offscreen_renderer=False,
        ignore_done=True,
        use_camera_obs=False,
        control_freq=20,
        horizon=1000,
    )


def load_hdf5_data(hdf5_path, demo_idx=0):
    """Load end-effector positions, quaternions, and actions from HDF5."""
    with h5py.File(hdf5_path, 'r') as f:
        # Use the correct key structure
        ee_pos_key = f'data/demo_{demo_idx}/obs/eef_pos'
        ee_quat_key = f'data/demo_{demo_idx}/obs/eef_quat'
        actions_key = f'data/demo_{demo_idx}/actions'

        # Load the data
        ee_positions = f[ee_pos_key][:]
        ee_quaternions = f[ee_quat_key][:]
        actions = f[actions_key][:]

        # Extract gripper actions (last dimension of actions)
        gripper_actions = actions[:, -1]

        # Combine positions and quaternions into poses
        ee_poses = np.concatenate([ee_positions, ee_quaternions], axis=1)

        return ee_poses, gripper_actions, actions


def pose_to_osc_action(target_pose, gripper_action, current_pos, current_rot):
    """Convert target pose to OSC relative action."""
    target_pos = target_pose[:3]
    target_quat = target_pose[3:]

    target_rot = T.quat2mat(T.convert_quat(target_quat, to="xyzw"))

    # TODO: remove hardcode
    max_dpos = np.array([0.08, 0.08, 0.08])
    max_drot = np.array([0.5, 0.5, 0.5])

    delta_position = target_pos - current_pos
    delta_position = np.clip(delta_position / max_dpos, -1., 1.)

    delta_rot_mat = target_rot.dot(current_rot.T)
    delta_rot_quat = T.mat2quat(delta_rot_mat)
    delta_rotation = T.quat2axisangle(delta_rot_quat)
    delta_rotation = np.clip(delta_rotation / max_drot, -1., 1.)

    # Flip gripper action
    flipped_gripper = -gripper_action

    return np.concatenate([delta_position, delta_rotation, [flipped_gripper]])


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='OSC-based Cartesian Control for Isaac Lab data in HDF5')
    parser.add_argument('--hdf5_path', default='demo.hdf5')
    parser.add_argument('--demo-idx', type=int, default=0)
    parser.add_argument('--robot', default='Panda')

    args = parser.parse_args()

    # Load data
    try:
        ee_poses, gripper_actions, actions = load_hdf5_data(args.hdf5_path, args.demo_idx)
        print(f"Loaded {len(ee_poses)} poses from demo {args.demo_idx}")
        print(f"Data shape - poses: {ee_poses.shape}, gripper actions: {gripper_actions.shape}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Setup environment
    decimation = 5

    env = create_osc_env(args.robot)
    env.reset()
    env.render()

    current_pos = env.robots[0]._hand_pos["right"].copy()
    current_quat = env.robots[0]._hand_quat["right"].copy()
    current_rot = T.quat2mat(current_quat)

    # Execute poses
    for i, (ee_pose, gripper_action) in enumerate(zip(ee_poses, gripper_actions)):

        osc_action = pose_to_osc_action(ee_pose, gripper_action, current_pos, current_rot)
        print(f"Step {i+1}/{len(ee_poses)}: Target pose = {ee_pose[:3]}, Current pos = {current_pos}")

        # Step the environment multiple times to let the action complete
        for step_count in range(decimation):
            # env.step(np.concatenate([osc_action[:3], np.zeros(3), [osc_action[-1]]])) # position only
            env.step(osc_action)
            if step_count == 0:  # Only render on first step to avoid flickering
                env.render()

        # Update current state
        current_pos = env.robots[0]._hand_pos["right"]
        current_quat = env.robots[0]._hand_quat["right"]
        current_rot = T.quat2mat(current_quat)

        time.sleep(0.01)

    print("Playback completed!")
    env.close()


if __name__ == "__main__":
    main()
