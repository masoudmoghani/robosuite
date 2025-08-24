"""
OSC-based Absolute Cartesian Control for Robosuite
Loads end-effector poses and gripper actions from HDF5 files.
"""

import numpy as np
import robosuite as suite
import h5py
import time
import argparse
from robosuite.controllers.composite.composite_controller_factory import refactor_composite_controller_config
from robosuite.utils import transform_utils as T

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
    """Load end-effector poses and gripper actions from HDF5."""
    with h5py.File(hdf5_path, 'r') as f:
        ee_poses = f[f'data/demo_{demo_idx}/obs/ee_pose'][:]
        actions = f[f'data/demo_{demo_idx}/actions'][:]
        gripper_actions = actions[:, -1]
        return ee_poses, gripper_actions

def pose_to_osc_action(target_pose, gripper_action, current_pos, current_rot):
    """Convert target pose to OSC relative action."""
    target_pos = target_pose[:3]
    target_quat = target_pose[3:]

    target_rot = T.quat2mat(target_quat)

    # TODO: remove hardcode
    max_dpos = np.array([0.08, 0.08, 0.08])
    max_drot = np.array([0.5, 0.5, 0.5])

    delta_position = target_pos - current_pos
    delta_position = np.clip(delta_position / max_dpos, -1., 1.)

    delta_rot_mat = target_rot.dot(current_rot.T)
    delta_rot_quat = T.mat2quat(delta_rot_mat)
    delta_rotation = T.quat2axisangle(delta_rot_quat)
    delta_rotation = np.clip(delta_rotation / max_drot, -1., 1.)

    return np.concatenate([delta_position, delta_rotation, [gripper_action]])

def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='OSC-based Cartesian Control for real data in HDF5')
    parser.add_argument('--hdf5_path', default='demo.hdf5')
    parser.add_argument('--demo-idx', type=int, default=0)
    parser.add_argument('--robot', default='Panda')

    args = parser.parse_args()

    # Load data
    try:
        ee_poses, gripper_actions = load_hdf5_data(args.hdf5_path, args.demo_idx)
        print(f"Loaded {len(ee_poses)} poses from demo {args.demo_idx}")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Setup environment
    env = create_osc_env(args.robot)
    env.reset()
    env.render()

    current_pos = env.robots[0]._hand_pos["right"].copy()
    current_quat = env.robots[0]._hand_quat["right"].copy()
    current_rot = T.quat2mat(current_quat)

    print(f"Starting playback of {len(ee_poses)} poses...")

    # Execute poses
    for i, (ee_pose, gripper_action) in enumerate(zip(ee_poses, gripper_actions)):
        print(f"Step {i+1}/{len(ee_poses)}: Target pose = {ee_pose[:3]}, Current pos = {current_pos}")
        
        osc_action = pose_to_osc_action(ee_pose, gripper_action, current_pos, current_rot)

        env.step(osc_action)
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
