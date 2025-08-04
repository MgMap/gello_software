#!/usr/bin/env python3
"""
View and analyze saved NPZ data from GELLO data collection.
Displays images, robot states, and episode information.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
import json
import fire
from typing import Optional

def view_episode_data(npz_file: str, output_dir: Optional[str] = None):
    """
    View data from a saved NPZ episode file.
    
    Args:
        npz_file: Path to the NPZ file
        output_dir: Directory to save visualizations (default: same as NPZ file)
    """
    
    npz_path = Path(npz_file)
    if not npz_path.exists():
        print(f"❌ File not found: {npz_file}")
        return
    
    # Load the NPZ data
    print(f"📂 Loading data from: {npz_path}")
    data = np.load(npz_path, allow_pickle=True)
    
    # Show complete data structure
    print(f"\n📋 Complete Data Structure:")
    print(f"   NPZ file keys: {list(data.keys())}")
    
    for key in sorted(data.keys()):
        value = data[key]
        if isinstance(value, np.ndarray):
            print(f"   {key}:")
            print(f"     - Type: {type(value).__name__}")
            print(f"     - Shape: {value.shape}")
            print(f"     - Dtype: {value.dtype}")
            
            # Handle different array dimensions
            if value.ndim == 0:  # Scalar (0-dimensional)
                print(f"     - Value: {value.item()}")
            elif value.ndim == 1:  # 1D array
                if len(value) <= 5:
                    print(f"     - Values: {value}")
                else:
                    print(f"     - First 3: {value[:3]}")
                    print(f"     - Last 3: {value[-3:]}")
            elif value.ndim == 2:  # 2D array
                print(f"     - First element shape: {value[0].shape if len(value) > 0 else 'N/A'}")
                print(f"     - Sample (first): {value[0] if len(value) > 0 else 'N/A'}")
            elif value.ndim >= 3:  # 3D+ array
                print(f"     - Element shape: {value[0].shape if len(value) > 0 else 'N/A'}")
                print(f"     - Sample stats: min={value.min():.3f}, max={value.max():.3f}")
        else:
            print(f"   {key}: {value} (type: {type(value).__name__})")
    
    print(f"\n" + "="*50)
    
    # Print episode info
    print(f"\n📊 Episode Information:")
    print(f"   Episode ID: {data.get('episode_id', 'N/A')}")
    
    # Get language instruction from episode level, not from steps
    episode_instruction = data.get('language_instruction', 'N/A')
    if isinstance(episode_instruction, np.ndarray):
        # If it's an array, take the first element (they should all be the same)
        if episode_instruction.ndim == 0:
            # Scalar array
            episode_instruction = episode_instruction.item()
        elif len(episode_instruction) > 0:
            episode_instruction = episode_instruction[0]
        else:
            episode_instruction = 'N/A'
    
    print(f"   Language Instruction: {episode_instruction}")
    print(f"   Robot Type: {data.get('robot_type', 'N/A')}")
    
    # Detect storage format and handle accordingly
    if 'steps' in data and isinstance(data['steps'], np.ndarray) and len(data['steps']) > 0:
        # RLDS-compatible nested steps format
        print(f"   Storage Format: RLDS-compatible nested steps")
        steps_list = data['steps']
        
        # Extract arrays from nested steps for analysis
        if len(steps_list) > 0:
            # Handle numpy object arrays properly
            images = []
            actions = []
            joint_positions = []
            robot_poses = []
            timestamps = []
            is_terminal = []
            is_first = []
            
            for step in steps_list:
                # Extract step data (handle numpy scalar objects)
                if hasattr(step, 'item'):
                    step_dict = step.item()  # Extract from numpy scalar
                else:
                    step_dict = step
                
                images.append(step_dict['image'])
                actions.append(step_dict['action'])
                joint_positions.append(step_dict['joint_positions'])
                robot_poses.append(step_dict['robot_pose'])
                timestamps.append(step_dict['timestamp'])
                is_terminal.append(step_dict['is_terminal'])
                is_first.append(step_dict['is_first'])
            
            # Convert to numpy arrays for analysis
            images = np.array(images)
            actions = np.array(actions)
            joint_positions = np.array(joint_positions)
            robot_poses = np.array(robot_poses)
            timestamps = np.array(timestamps)
            is_terminal = np.array(is_terminal)
            is_first = np.array(is_first)
        else:
            print("❌ No steps found in nested format")
            return
    else:
        # Original step-wise arrays format
        print(f"   Storage Format: Step-wise arrays (legacy)")
        # Get arrays from the data
        images = data['image']
        joint_positions = data['joint_positions']
        robot_poses = data['robot_pose']
        actions = data['action']
        timestamps = data['timestamp']
        is_terminal = data['is_terminal']
        is_first = data['is_first']
    
    num_steps = len(images)
    print(f"   Number of steps: {num_steps}")
    print(f"   Duration: {timestamps[-1] - timestamps[0]:.1f} seconds")
    
    # Analyze action format
    print(f"\n🎯 Action Analysis:")
    print(f"   Action shape: {np.array(actions).shape}")
    
    # Try to detect if actions are delta or absolute based on metadata or heuristics
    action_format = "delta_end_effector_pose_and_gripper"  # Default assumption for new format
    if 'action_format' in data:
        action_format = str(data['action_format'])
    elif 'steps' in data and isinstance(data['steps'], np.ndarray):
        # New nested format - likely delta actions if first action is near zero
        first_action = np.array(actions[0])
        if np.allclose(first_action, 0.0, atol=1e-6):
            action_format = "delta_end_effector_pose_and_gripper"
        else:
            action_format = "end_effector_pose_and_gripper"
    else:
        # Legacy step-wise arrays format - likely absolute actions
        action_format = "end_effector_pose_and_gripper"
    
    if "delta" in action_format.lower():
        print(f"   Action format: [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, delta_gripper]")
        print(f"   Note: Actions represent CHANGES from previous state")
    else:
        print(f"   Action format: [x, y, z, roll, pitch, yaw, gripper]")
        print(f"   Note: Actions represent ABSOLUTE positions")
    
    # Show first few actions
    print(f"   First 3 actions:")
    for i in range(min(3, len(actions))):
        action = np.array(actions[i])
        print(f"     Step {i}: [{', '.join(f'{a:+.4f}' for a in action)}]")
        if len(action) >= 7:
            if "delta" in action_format.lower():
                print(f"              Δx={action[0]:+.4f}m, Δy={action[1]:+.4f}m, Δz={action[2]:+.4f}m")
                print(f"              Δroll={action[3]:+.4f}rad, Δpitch={action[4]:+.4f}rad, Δyaw={action[5]:+.4f}rad")
                print(f"              Δgripper={action[6]:+.4f}")
            else:
                print(f"              x={action[0]:+.4f}m, y={action[1]:+.4f}m, z={action[2]:+.4f}m")
                print(f"              roll={action[3]:+.4f}rad, pitch={action[4]:+.4f}rad, yaw={action[5]:+.4f}rad")
                print(f"              gripper={action[6]:+.4f}")
    
    # Show last few actions  
    print(f"   Last 3 actions:")
    for i in range(max(0, len(actions)-3), len(actions)):
        action = np.array(actions[i])
        is_terminal_step = is_terminal[i] if i < len(is_terminal) else False
        terminal_marker = " (TERMINAL)" if is_terminal_step else ""
        print(f"     Step {i}: [{', '.join(f'{a:+.4f}' for a in action)}]{terminal_marker}")
        if len(action) >= 7:
            if "delta" in action_format.lower():
                print(f"              Δx={action[0]:+.4f}m, Δy={action[1]:+.4f}m, Δz={action[2]:+.4f}m")
                print(f"              Δroll={action[3]:+.4f}rad, Δpitch={action[4]:+.4f}rad, Δyaw={action[5]:+.4f}rad")
                print(f"              Δgripper={action[6]:+.4f}")
            else:
                print(f"              x={action[0]:+.4f}m, y={action[1]:+.4f}m, z={action[2]:+.4f}m")
                print(f"              roll={action[3]:+.4f}rad, pitch={action[4]:+.4f}rad, yaw={action[5]:+.4f}rad")
                print(f"              gripper={action[6]:+.4f}")
    
    # Show terminal step analysis
    terminal_steps = [i for i, term in enumerate(is_terminal) if term]
    first_steps = [i for i, first in enumerate(is_first) if first]
    print(f"   Episode flags:")
    print(f"     Terminal steps: {terminal_steps}")
    print(f"     First steps: {first_steps}")
    print(f"     is_terminal final value: {is_terminal[-1] if len(is_terminal) > 0 else 'N/A'}")
    print(f"     is_first initial value: {is_first[0] if len(is_first) > 0 else 'N/A'}")
    
    # Action statistics
    actions_array = np.array(actions)
    print(f"   Action statistics:")
    if "delta" in action_format.lower():
        print(f"     Position deltas (Δx,Δy,Δz) range: [{actions_array[:,:3].min():.4f}, {actions_array[:,:3].max():.4f}] meters")
        print(f"     Rotation deltas range: [{actions_array[:,3:6].min():.4f}, {actions_array[:,3:6].max():.4f}] radians")
        if actions_array.shape[1] >= 7:
            print(f"     Gripper delta range: [{actions_array[:,6].min():.4f}, {actions_array[:,6].max():.4f}]")
        print(f"     Movement magnitude (avg): {np.mean(np.linalg.norm(actions_array[:,:3], axis=1)):.4f}m per step")
        print(f"     Rotation magnitude (avg): {np.mean(np.linalg.norm(actions_array[:,3:6], axis=1)):.4f}rad per step")
    else:
        print(f"     Position (x,y,z) range: [{actions_array[:,:3].min():.4f}, {actions_array[:,:3].max():.4f}] meters")
        print(f"     Rotation range: [{actions_array[:,3:6].min():.4f}, {actions_array[:,3:6].max():.4f}] radians")
        if actions_array.shape[1] >= 7:
            print(f"     Gripper range: [{actions_array[:,6].min():.4f}, {actions_array[:,6].max():.4f}]")
    
    # Set output directory
    if output_dir is None:
        output_dir = npz_path.parent / f"visualizations_{npz_path.stem}"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    print(f"📁 Saving visualizations to: {output_dir}")
    
    # Save all images
    print(f"\n🖼️  Saving {num_steps} images...")
    for i, img in enumerate(images):
        img_array = np.array(img, dtype=np.uint8)
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.imshow(img_array)
        ax.set_title(f"Step {i:03d} - {episode_instruction}")
        ax.axis('off')
        
        # Add robot state info
        joints = joint_positions[i][:7]  # First 7 DOF
        gripper = joint_positions[i][-1] if len(joint_positions[i]) > 7 else 0
        ee_pos = robot_poses[i][:3]
        
        info_text = f"Joints: [{', '.join(f'{j:.2f}' for j in joints)}]\n"
        info_text += f"EE Pos: [{ee_pos[0]:.3f}, {ee_pos[1]:.3f}, {ee_pos[2]:.3f}]\n"
        info_text += f"Gripper: {gripper:.3f}"
        
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, 
                verticalalignment='top', fontsize=8, 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Save image
        img_file = output_dir / f"step_{i:03d}.png"
        plt.savefig(img_file, dpi=150, bbox_inches='tight')
        plt.close()
        
        if i % 10 == 0:
            print(f"   Saved {i+1}/{num_steps} images...")
    
    print(f"✅ All images saved!")
    
    # Create trajectory plot
    print(f"\n📈 Creating trajectory plots...")
    
    # Joint trajectory plot
    fig, axes = plt.subplots(4, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i in range(min(7, len(axes)-1)):  # First 7 joints
        joint_traj = [jp[i] for jp in joint_positions]
        axes[i].plot(joint_traj, 'b-', linewidth=2)
        axes[i].set_title(f'Joint {i+1}')
        axes[i].set_ylabel('Angle (rad)')
        axes[i].grid(True)
    
    # Gripper trajectory
    if len(joint_positions[0]) > 7:
        gripper_traj = [jp[-1] for jp in joint_positions]
        axes[7].plot(gripper_traj, 'r-', linewidth=2)
        axes[7].set_title('Gripper')
        axes[7].set_ylabel('Position')
        axes[7].set_xlabel('Step')
        axes[7].grid(True)
    
    plt.tight_layout()
    traj_file = output_dir / "joint_trajectories.png"
    plt.savefig(traj_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    # End-effector trajectory plot
    fig = plt.figure(figsize=(12, 4))
    
    # XYZ positions
    ee_positions = np.array(robot_poses)[:, :3]
    
    plt.subplot(131)
    plt.plot(ee_positions[:, 0], 'r-', linewidth=2, label='X')
    plt.plot(ee_positions[:, 1], 'g-', linewidth=2, label='Y')
    plt.plot(ee_positions[:, 2], 'b-', linewidth=2, label='Z')
    plt.title('End-Effector Position')
    plt.ylabel('Position (m)')
    plt.xlabel('Step')
    plt.legend()
    plt.grid(True)
    
    # 3D trajectory
    ax = fig.add_subplot(132, projection='3d')
    ax.plot(ee_positions[:, 0], ee_positions[:, 1], ee_positions[:, 2], 'b-', linewidth=2)
    ax.scatter(ee_positions[0, 0], ee_positions[0, 1], ee_positions[0, 2], 
               c='green', s=100, label='Start')
    ax.scatter(ee_positions[-1, 0], ee_positions[-1, 1], ee_positions[-1, 2], 
               c='red', s=100, label='End')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('3D Trajectory')
    ax.legend()
    
    # Movement velocity
    plt.subplot(133)
    if len(ee_positions) > 1:
        velocities = np.linalg.norm(np.diff(ee_positions, axis=0), axis=1)
        plt.plot(velocities, 'purple', linewidth=2)
    plt.title('Movement Speed')
    plt.ylabel('Velocity (m/step)')
    plt.xlabel('Step')
    plt.grid(True)
    
    plt.tight_layout()
    ee_traj_file = output_dir / "ee_trajectory.png"
    plt.savefig(ee_traj_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create action analysis plot
    print(f"\n🎯 Creating action analysis plots...")
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.flatten()
    
    actions_array = np.array(actions)
    if "delta" in action_format.lower():
        action_labels = ['ΔX (m)', 'ΔY (m)', 'ΔZ (m)', 'ΔRoll (rad)', 'ΔPitch (rad)', 'ΔYaw (rad)', 'ΔGripper']
        plot_title = f'Delta Action Trajectories - {episode_instruction}'
    else:
        action_labels = ['X (m)', 'Y (m)', 'Z (m)', 'Roll (rad)', 'Pitch (rad)', 'Yaw (rad)', 'Gripper']
        plot_title = f'Action Trajectories - {episode_instruction}'
    
    for i in range(min(7, len(axes))):
        if i < actions_array.shape[1]:
            axes[i].plot(actions_array[:, i], 'b-', linewidth=2)
            axes[i].set_title(f'Action {i}: {action_labels[i]}')
            axes[i].set_ylabel(action_labels[i])
            axes[i].set_xlabel('Step')
            axes[i].grid(True)
            
            # Add statistics
            mean_val = np.mean(actions_array[:, i])
            std_val = np.std(actions_array[:, i])
            axes[i].axhline(mean_val, color='red', linestyle='--', alpha=0.7, label=f'Mean: {mean_val:.3f}')
            axes[i].legend()
    
    # Hide unused subplots
    for i in range(7, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(plot_title, fontsize=14)
    plt.tight_layout()
    action_file = output_dir / "action_analysis.png"
    plt.savefig(action_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    # Create summary
    summary = {
        "episode_id": int(data.get('episode_id', 0)),
        "language_instruction": str(episode_instruction),
        "robot_type": str(data.get('robot_type', '')),
        "num_steps": int(num_steps),
        "duration_seconds": float(timestamps[-1] - timestamps[0]),
        "image_shape": images[0].shape,
        "joint_dofs": len(joint_positions[0]),
        "files_created": {
            "images": f"step_000.png to step_{num_steps-1:03d}.png",
            "joint_trajectories": "joint_trajectories.png",
            "ee_trajectory": "ee_trajectory.png",
            "action_analysis": "action_analysis.png"
        },
        "action_info": {
            "format": "[delta_x_m, delta_y_m, delta_z_m, delta_roll_rad, delta_pitch_rad, delta_yaw_rad, delta_gripper]" if "delta" in action_format.lower() else "[x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, gripper]",
            "shape": actions_array.shape,
            "position_range_m": [float(actions_array[:,:3].min()), float(actions_array[:,:3].max())],
            "rotation_range_rad": [float(actions_array[:,3:6].min()), float(actions_array[:,3:6].max())],
            "gripper_range": [float(actions_array[:,6].min()), float(actions_array[:,6].max())] if actions_array.shape[1] >= 7 else None,
            "action_type": "delta" if "delta" in action_format.lower() else "absolute"
        }
    }
    
    summary_file = output_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"""
✅ Visualization complete!

📊 Summary:
   - Episode: {summary['episode_id']}
   - Task: "{summary['language_instruction']}"
   - Steps: {summary['num_steps']}
   - Duration: {summary['duration_seconds']:.1f}s
   - Image size: {summary['image_shape']}
   - Joint DOFs: {summary['joint_dofs']}

📁 Files created in {output_dir}:
   - {num_steps} step images (step_000.png, step_001.png, ...)
   - joint_trajectories.png (joint angle plots)
   - ee_trajectory.png (end-effector trajectory)
   - summary.json (episode metadata)

🔍 To view images:
   ls {output_dir}/*.png
   
🖼️  To open first image:
   xdg-open {output_dir}/step_000.png
    """)

def view_dataset(dataset_dir: str):
    """
    View all episodes in a dataset directory.
    
    Args:
        dataset_dir: Path to dataset directory containing NPZ files
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print(f"❌ Dataset directory not found: {dataset_dir}")
        return
    
    # Find all NPZ files
    npz_files = list(dataset_path.glob("episode_*.npz"))
    if not npz_files:
        print(f"❌ No episode NPZ files found in: {dataset_dir}")
        return
    
    print(f"📂 Found {len(npz_files)} episodes in {dataset_dir}")
    
    # Process each episode
    for npz_file in sorted(npz_files):
        print(f"\n{'='*50}")
        view_episode_data(str(npz_file))

def main(
    npz_file: Optional[str] = None,
    dataset_dir: Optional[str] = None,
    output_dir: Optional[str] = None
):
    """
    View NPZ data from GELLO data collection.
    
    Args:
        npz_file: Path to specific NPZ file to view
        dataset_dir: Path to dataset directory (views all episodes)
        output_dir: Directory to save visualizations
    """
    
    if npz_file:
        view_episode_data(npz_file, output_dir)
    elif dataset_dir:
        view_dataset(dataset_dir)
    else:
        # Auto-detect recent dataset
        gello_data_path = Path("./gello_data")
        if gello_data_path.exists():
            datasets = [d for d in gello_data_path.iterdir() if d.is_dir()]
            if datasets:
                latest_dataset = max(datasets, key=lambda d: d.stat().st_mtime)
                print(f"🔍 Auto-detected latest dataset: {latest_dataset}")
                view_dataset(str(latest_dataset))
            else:
                print("❌ No datasets found in ./gello_data/")
        else:
            print("❌ No gello_data directory found. Please specify npz_file or dataset_dir.")

if __name__ == "__main__":
    fire.Fire(main)
