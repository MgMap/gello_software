#!/usr/bin/env python3
"""
Collect GELLO tele-operated trajectories for OpenVLA training.

This script adapts the RLDS data collection pattern for GELLO hardware,
collecting vision-language-action data compatible with OpenVLA training.
ONLY SAVES SU                    # Non-blocking key check with minimal wait time
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("🛑 Episode terminated by user (q key)")
                        break

                # Get robot's current state (no GELLO needed - robot is controlled externally)DES.
"""

from datetime import datetime
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt
from PIL import Image
import fire
import json
import cv2
from typing import Dict, Optional, Any
from scipy.spatial.transform import Rotation as R

from gello.env import RobotEnv
from gello.zmq_core.robot_node import ZMQClientRobot
from gello.zmq_core.camera_node import ZMQClientCamera


class GelloDataCollector:
    def __init__(
        self,
        robot_type: str = "xarm",
        robot_hostname: str = "127.0.0.1",
        robot_port: int = 6001,
        camera_port: int = 6000,  # Changed to use camera node port
        control_frequency: float = 5.0,  # 5Hz as recommended by OpenVLA
        use_camera_nodes: bool = True,  # New option to use camera nodes
    ):
        """Initialize data collector for recording external teleoperation.
        
        Args:
            robot_type: Type of robot (sim_xarm, xarm, sim_panda, etc.)
            robot_hostname: Robot server hostname
            robot_port: Robot server port
            camera_port: Camera port (if use_camera_nodes=True) or camera index (if False)
            control_frequency: Control frequency in Hz (OpenVLA recommends 5-10Hz)
            use_camera_nodes: If True, use ZMQ camera nodes (faster), if False use direct OpenCV
        """
        self.robot_type = robot_type
        self.control_frequency = control_frequency
        self.control_dt = 1.0 / control_frequency
        self.use_camera_nodes = use_camera_nodes
        
        # Initialize robot client
        self.robot_client = ZMQClientRobot(
            port=robot_port, 
            host=robot_hostname
        )
        
        # Initialize camera - either ZMQ camera node or direct OpenCV
        self.camera = None
        self.zmq_camera = None
        
        if use_camera_nodes:
            # Use ZMQ camera nodes (recommended for better performance)
            try:
                self.zmq_camera = ZMQClientCamera(port=camera_port, host=robot_hostname)
                print(f"✅ ZMQ Camera node connected at port {camera_port}")
            except Exception as e:
                print(f"⚠️  ZMQ Camera node connection failed: {e}")
                print(f"⚠️  Will use dummy images for data collection")
                self.zmq_camera = None
        else:
            # Use direct OpenCV (legacy, slower)
            self.camera_index = camera_port  # Use camera_port as camera index
            try:
                # Use GStreamer backend if available for lower latency
                backends_to_try = [
                    cv2.CAP_GSTREAMER,  # Best for low latency
                    cv2.CAP_V4L2,       # Good for Linux USB cameras
                    cv2.CAP_ANY         # Fallback
                ]
                
                self.camera = None
                for backend in backends_to_try:
                    try:
                        self.camera = cv2.VideoCapture(self.camera_index, backend)
                        if self.camera.isOpened():
                            print(f"✅ OpenCV Camera connected at index {self.camera_index} using backend {backend}")
                            break
                        else:
                            self.camera.release()
                            self.camera = None
                    except:
                        continue
                        
                if self.camera is None or not self.camera.isOpened():
                    # Final fallback
                    self.camera = cv2.VideoCapture(self.camera_index)
                    
                if self.camera.isOpened():
                    print(f"✅ OpenCV Camera connected at index {self.camera_index}")
                    
                    # Aggressive latency optimization
                    self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self.camera.set(cv2.CAP_PROP_FPS, 30)  # More reasonable FPS for stability
                    self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer
                    
                    # Additional latency reduction settings
                    self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))  # Use MJPEG
                    
                    # More aggressive settings to reduce latency
                    try:
                        # Disable auto settings for consistent timing
                        self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure
                        self.camera.set(cv2.CAP_PROP_EXPOSURE, -4)  # Faster exposure
                        self.camera.set(cv2.CAP_PROP_AUTO_WB, 0)  # Disable auto white balance
                        self.camera.set(cv2.CAP_PROP_BRIGHTNESS, 128)  # Fixed brightness
                        self.camera.set(cv2.CAP_PROP_CONTRAST, 128)  # Fixed contrast
                        
                        # Reduce quality for speed
                        self.camera.set(cv2.CAP_PROP_CONVERT_RGB, 1)  # Direct RGB conversion
                    except:
                        pass  # Some cameras don't support these settings
                    
                    # Get actual camera settings
                    actual_fps = self.camera.get(cv2.CAP_PROP_FPS)
                    actual_width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    buffer_size = int(self.camera.get(cv2.CAP_PROP_BUFFERSIZE))
                    fourcc = int(self.camera.get(cv2.CAP_PROP_FOURCC))
                    
                    print(f"📺 OpenCV Camera settings: {actual_width}x{actual_height} @ {actual_fps:.1f}FPS")
                    print(f"📺 Buffer size: {buffer_size}, FOURCC: {fourcc}")
                    
                    # Warm up camera - capture and discard frames aggressively to clear buffers
                    print("🔥 Warming up OpenCV camera and clearing buffers...")
                    warmup_start = time.time()
                    successful_reads = 0
                    
                    # More aggressive warmup - clear any initial buffer backlog
                    for warmup_i in range(20):  # Try more frames
                        ret, _ = self.camera.read()
                        if ret:
                            successful_reads += 1
                        # Small delay to let camera stabilize
                        time.sleep(0.01)
                    
                    warmup_time = time.time() - warmup_start
                    print(f"✅ OpenCV Camera warmed up: {successful_reads}/20 frames in {warmup_time:.2f}s")
                    
                    # Final test read to check timing
                    test_start = time.time()
                    test_ret, _ = self.camera.read()
                    test_time = time.time() - test_start
                    print(f"📊 Test read timing: {test_time:.3f}s (should be < 0.1s)")
                    
                    if test_time > 0.5:
                        print(f"⚠️  WARNING: Camera read is very slow ({test_time:.3f}s) - expect frequency issues")
                    
                    if actual_fps < 15:
                        print(f"⚠️  Low camera FPS ({actual_fps:.1f}) may cause delay")
                else:
                    raise Exception(f"Failed to open camera at index {self.camera_index}")
            except Exception as e:
                print(f"⚠️  OpenCV Camera connection failed: {e}")
                print(f"⚠️  Will use dummy images for data collection")
                if self.camera:
                    self.camera.release()
                    self.camera = None
        
        # Note: GELLO control should be handled externally (e.g., via run_env.py)
        # This script just records robot states as they change
        print("� Data collection mode: Recording robot states during external teleoperation")
        print("🎮 Make sure to run your teleoperation controller separately!")
        print("   Example: python experiments/run_env.py agent=gello")
        
        # Initialize environment - no cameras in env since we handle camera separately
        self.env = RobotEnv(self.robot_client, control_rate_hz=control_frequency)
        print(f"✅ Robot environment ready")
        print(f"🎛️  Control frequency set to {control_frequency}Hz (OpenVLA recommended)")

    def get_manual_task_instruction(self) -> str:
        """Get task instruction manually from user input."""
        print("\n📝 Enter the task instruction for this demonstration:")
        print("💡 Examples:")
        print("   - 'pick up the red block'")
        print("   - 'place the cup on the table'")
        print("   - 'open the top drawer'")
        print("   - 'stack the blue block on the green block'")
        print("\n🎯 OpenVLA Best Practices:")
        print("   - Be specific and descriptive")
        print("   - Use consistent language across similar tasks")
        print("   - Mention object colors, shapes, or locations if relevant")
        
        while True:
            instruction = input("\n📋 Task instruction: ").strip()
            if instruction:
                print(f"✅ Task set: '{instruction}'")
                return instruction
            else:
                print("❌ Please enter a non-empty instruction")

    def collect_episode_data(
        self, 
        episode_id: int,
        instruction: str,
        max_episode_length: int = 1000
    ) -> Optional[Dict[str, Any]]:
        """Collect a single episode using GELLO control."""
        
        print(f"\n📋 TASK FOR THIS EPISODE:")
        print(f"   {instruction}")
        print("=" * (len(instruction) + 6))
        print("🎮 Start demonstrating with your GELLO setup!")
        print("⚠️  IMPORTANT: Make sure run_env.py agent=gello is running in another terminal")
        print("⚠️  This script will record robot states as you teleoperate")
        print("⚠️  Press Ctrl+C to complete episode\n")
        
        episode_data = {
            'episode_id': episode_id,
            'language_instruction': instruction,
            'robot_type': self.robot_type,
            'steps': []
        }

        obs = self.env.get_obs()
        step_count = 0
        last_action_time = time.time()
        loop_start_time = time.time()
        
        try:
            while step_count < max_episode_length:
                loop_iteration_start = time.time()
                current_time = time.time()
                
                # Get camera image - use ZMQ camera nodes if available, fallback to OpenCV
                img_array = np.zeros((480, 640, 3), dtype=np.uint8)  # Default fallback
                camera_elapsed = 0.0
                
                if self.use_camera_nodes and self.zmq_camera is not None:
                    # Use ZMQ camera nodes (fast, recommended)
                    camera_start = time.time()
                    try:
                        image, depth = self.zmq_camera.read()
                        camera_elapsed = time.time() - camera_start
                        
                        if image is not None:
                            # ZMQ camera already returns RGB format
                            img_array = image
                            
                            if step_count % 20 == 0:  # Debug every 20 steps
                                print(f"\n📸 ZMQ camera read: {camera_elapsed:.3f}s, shape: {image.shape}")
                        else:
                            if step_count % 20 == 0:
                                print(f"\n⚠️  ZMQ camera returned None at step {step_count}")
                    except Exception as e:
                        camera_elapsed = time.time() - camera_start
                        if step_count % 20 == 0:
                            print(f"\n⚠️  ZMQ camera error: {e} (took {camera_elapsed:.3f}s)")
                
                elif not self.use_camera_nodes and self.camera is not None and self.camera.isOpened():
                    # Use direct OpenCV (legacy, slower)
                    camera_start = time.time()
                    try:
                        ret, frame = self.camera.read()
                        camera_elapsed = time.time() - camera_start
                        
                        if ret and frame is not None:
                            # Convert BGR to RGB for consistency
                            img_array = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            if camera_elapsed > 0.1:
                                print(f"\n⚠️  SLOW OpenCV camera read: {camera_elapsed:.3f}s at step {step_count}")
                        else:
                            if step_count % 20 == 0:
                                print(f"\n⚠️  OpenCV camera read failed at step {step_count}")
                    except Exception as e:
                        camera_elapsed = time.time() - camera_start
                        if step_count % 20 == 0:
                            print(f"\n⚠️  OpenCV camera error: {e} (took {camera_elapsed:.3f}s)")
                
                else:
                    # No camera available - using dummy black images
                    if step_count % 50 == 0:  # Less frequent warnings for dummy mode
                        print(f"\n⚠️  No camera available - using dummy black images")
                
                # Preprocess image to 224x224 for OpenVLA (more efficient with cv2)
                image_start = time.time()
                resized = self.preprocess_image(img_array)
                image_elapsed = time.time() - image_start

                # Get robot's current state (no GELLO needed - robot is controlled externally)
                robot_start = time.time()
                obs = self.env.get_obs()
                robot_elapsed = time.time() - robot_start
                
                # Get current robot state
                joint_positions = obs.get("joint_positions", np.zeros(7))
                ee_pose = obs.get("ee_pos_quat", np.zeros(7))  # [x, y, z, qx, qy, qz, qw]
                gripper_position = obs.get("gripper_position", 0.0)
                
                # Convert quaternion to euler angles (roll, pitch, yaw)
                if len(ee_pose) >= 7:
                    position = ee_pose[:3]  # x, y, z (already in meters from robot)
                    quaternion = ee_pose[3:7]  # qx, qy, qz, qw
                    
                    # Convert quaternion to euler angles
                    rotation = R.from_quat(quaternion)
                    euler_angles = rotation.as_euler('xyz', degrees=False)  # roll, pitch, yaw in radians
                    
                    # Current state vector: [x_m, y_m, z_m, roll, pitch, yaw, gripper]
                    current_state = np.concatenate([position, euler_angles, [gripper_position]])
                    
                    # Calculate delta action (change from previous state)
                    if step_count == 0:
                        # First step: store current state as previous, action is zero
                        self.prev_state = current_state.copy()
                        action = np.zeros(7)  # No action on first step
                    else:
                        # Delta action = current_state - previous_state
                        action = current_state - self.prev_state
                        self.prev_state = current_state.copy()
                        
                else:
                    # Fallback if ee_pose is incomplete
                    current_state = np.zeros(7)  # [x_m, y_m, z_m, roll, pitch, yaw, gripper]
                    if step_count == 0:
                        self.prev_state = current_state.copy()
                        action = np.zeros(7)
                    else:
                        action = current_state - self.prev_state
                        self.prev_state = current_state.copy()
                
                # Check for significant movement (avoid storing idle actions)
                if step_count == 0:
                    self.prev_joint_positions = joint_positions.copy()
                
                joint_diff = np.linalg.norm(joint_positions - self.prev_joint_positions)
                min_movement_threshold = 0.005  # Threshold for "significant" movement
                
                if joint_diff > min_movement_threshold or step_count == 0:
                    elapsed_since_start = current_time - loop_start_time
                    actual_frequency = step_count / elapsed_since_start if elapsed_since_start > 0 else 0
                    
                    print(
                        f"\rStep {step_count:3d} | Joint diff: {joint_diff:.3f} | Freq: {actual_frequency:.1f}Hz | "
                        + " | ".join(f"{j:+.02f}" for j in joint_positions[:7])  # Show first 7 DOF
                        + f" | EE: {ee_pose[0]:+.02f},{ee_pose[1]:+.02f},{ee_pose[2]:+.02f}m | Grip: {gripper_position:.2f}"
                        + f" | Delta: [{', '.join(f'{a:+.03f}' for a in action[:3])}]",  # Show position deltas
                        end="",
                        flush=True,
                    )
                    
                    # Store step data with preprocessed 224x224 image  
                    step_data = {
                        'image': resized,  # Already 224x224 and uint8
                        'robot_pose': ee_pose.tolist() if hasattr(ee_pose, 'tolist') else list(ee_pose),
                        'joint_positions': joint_positions.tolist() if hasattr(joint_positions, 'tolist') else list(joint_positions),
                        'language_instruction': instruction,
                        'action': action.tolist() if hasattr(action, 'tolist') else list(action),  # Delta Action = [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, delta_gripper]
                        'is_terminal': False,
                        'is_first': step_count == 0,
                        'timestamp': current_time,
                    }
                    
                    episode_data['steps'].append(step_data)
                    step_count += 1
                    self.prev_joint_positions = joint_positions.copy()
                    last_action_time = current_time
                
                # Control frequency - sleep to maintain 5Hz (every iteration, not just on movement)
                loop_elapsed = time.time() - loop_iteration_start
                sleep_time = max(0, self.control_dt - loop_elapsed)
                
                # Performance debugging every 10 steps
                if step_count % 10 == 0 and step_count > 0:
                    actual_freq = step_count / (time.time() - loop_start_time)
                    print(f"\n🔧 Step {step_count} performance:")
                    print(f"   Camera: {camera_elapsed:.3f}s | Image: {image_elapsed:.3f}s | Robot: {robot_elapsed:.3f}s")
                    print(f"   Loop: {loop_elapsed:.3f}s | Sleep: {sleep_time:.3f}s | Actual freq: {actual_freq:.1f}Hz")
                    
                    # Warn about major bottlenecks
                    if camera_elapsed > 0.1:
                        print(f"   ⚠️  Camera is bottleneck ({camera_elapsed:.3f}s)")
                    if robot_elapsed > 0.05:
                        print(f"   ⚠️  Robot obs is slow ({robot_elapsed:.3f}s)")
                    if actual_freq < 3.0:
                        print(f"   ⚠️  Frequency too low! Target: 5Hz, Actual: {actual_freq:.1f}Hz")
                
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            print(f"\n🛑 Episode manually terminated at step {step_count}")
            
            if step_count == 0:
                print("❌ No steps recorded - episode will not be saved")
                return None
            
            # Ask if episode was successful
            while True:
                actual_duration = time.time() - loop_start_time
                print(f"\n📊 Episode summary:")
                print(f"   - Steps recorded: {step_count}")
                print(f"   - Theoretical duration: {step_count * self.control_dt:.1f} seconds")
                print(f"   - Actual duration: {actual_duration:.1f} seconds") 
                print(f"   - Actual frequency: {step_count / actual_duration:.1f}Hz")
                print(f"   - Task: {instruction}")
                
                response = input("\nWas this episode successful? (y/n): ").lower().strip()
                if response in ['y', 'yes']:
                    # Mark final step as terminal
                    if episode_data['steps']:
                        episode_data['steps'][-1]['is_terminal'] = True
                    print(f"✅ Episode marked as successful!")
                    return episode_data
                elif response in ['n', 'no']:
                    print(f"❌ Episode marked as failed - not saving")
                    return None
                else:
                    print("Please enter 'y' or 'n'")
        
        # If we reached here, episode ended normally
        if step_count > 0:
            # Ask if episode was successful
            while True:
                actual_duration = time.time() - loop_start_time
                print(f"\n📊 Episode summary:")
                print(f"   - Steps recorded: {step_count}")
                print(f"   - Theoretical duration: {step_count * self.control_dt:.1f} seconds")
                print(f"   - Actual duration: {actual_duration:.1f} seconds") 
                print(f"   - Actual frequency: {step_count / actual_duration:.1f}Hz")
                print(f"   - Task: {instruction}")
                
                response = input("\nWas this episode successful? (y/n): ").lower().strip()
                if response in ['y', 'yes']:
                    # Mark final step as terminal
                    if episode_data['steps']:
                        episode_data['steps'][-1]['is_terminal'] = True
                    print(f"✅ Episode marked as successful!")
                    return episode_data
                elif response in ['n', 'no']:
                    print(f"❌ Episode marked as failed - not saving")
                    return None
                else:
                    print("Please enter 'y' or 'n'")
        
        return None

    def save_episode_to_file(self, episode_data: Dict[str, Any], output_dir: Path) -> Path:
        """Save episode data to individual file in RLDS-compatible nested format."""
        output_dir.mkdir(parents=True, exist_ok=True)
        episode_file = output_dir / f"episode_{episode_data['episode_id']:06d}.npz"
        
        # Save in RLDS-compatible nested steps format (easier to convert later)
        # This keeps the original structure: episode metadata + steps list
        save_data = {
            'episode_id': episode_data['episode_id'],
            'language_instruction': episode_data['language_instruction'],
            'robot_type': episode_data['robot_type'],
            'steps': episode_data['steps']  # Keep as nested list of step dictionaries
        }
        
        np.savez_compressed(episode_file, **save_data)
        print(f"💾 SUCCESS: Episode {episode_data['episode_id']} saved to {episode_file} (RLDS-compatible format)")
        return episode_file

    def collect_dataset(self, num_episodes: int):
        """Collect a dataset of episodes with manual instruction input."""
        
        # Create output directory with timestamp
        timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
        dataset_name = f"gello_dataset_{num_episodes}eps_{timestamp}_success_only"
        output_dir = Path(f"./gello_data/{dataset_name}")
        
        print(f"🤖 Collecting GELLO dataset with manual instructions")
        print(f"📁 Saving to: {output_dir}")
        print(f"🎯 Target episodes: {num_episodes}")
        print(f"🎯 SUCCESS-ONLY MODE: Only successful episodes will be saved")
        print(f"🎛️  Control frequency: {self.control_frequency}Hz (OpenVLA optimized)")
        print("\n🎮 Controls: Use GELLO arm to demonstrate. Press Ctrl+C to end each episode.")
        print("📝 You'll be asked if each episode was successful after termination.")
        print("\n🔥 OpenVLA Best Practices:")
        print("   ✓ Move slowly and continuously (avoid pauses)")
        print("   ✓ Use consistent demonstration strategies")
        print("   ✓ Ensure sufficient data coverage and diversity")
        print("   ✓ Be specific with task instructions\n")

        collected_episodes = []
        attempted_episodes = 0
        all_instructions = []
        
        episode_id = 1
        while len(collected_episodes) < num_episodes:
            attempted_episodes += 1
            print(f"\n🎬 Episode {episode_id} (Success {len(collected_episodes)}/{num_episodes}) - Attempt {attempted_episodes}")
            
            # Get manual instruction for this episode
            instruction = self.get_manual_task_instruction()
            all_instructions.append(instruction)
            
            input("Press Enter when ready to start demonstration...")
            
            episode_data = self.collect_episode_data(episode_id, instruction)
            
            if episode_data:
                episode_file = self.save_episode_to_file(episode_data, output_dir)
                collected_episodes.append(episode_file)
                episode_id += 1
                print(f"✅ Success {len(collected_episodes)}/{num_episodes} collected")
            else:
                print("⚠️  Episode failed or was quit - trying again")

        # Analyze instruction diversity
        unique_instructions = list(set(all_instructions))
        
        # Save dataset metadata
        metadata = {
            'dataset_name': dataset_name,
            'robot_type': self.robot_type,
            'control_frequency': self.control_frequency,
            'num_episodes': len(collected_episodes),
            'attempted_episodes': attempted_episodes,
            'success_rate': len(collected_episodes) / attempted_episodes,
            'all_instructions': all_instructions,
            'unique_instructions': unique_instructions,
            'instruction_diversity': len(unique_instructions),
            'episode_files': [str(f) for f in collected_episodes],
            'timestamp': timestamp,
            'collection_mode': 'gello_manual_instructions_success_only',
            'storage_format': 'rlds_compatible_nested_steps',  # Updated format description
            'openvla_optimized': True,
            'action_format': 'delta_end_effector_pose_and_gripper',  # [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, delta_gripper]
            'action_description': {
                'delta_x': 'Change in end-effector x position (meters)',
                'delta_y': 'Change in end-effector y position (meters)', 
                'delta_z': 'Change in end-effector z position (meters)',
                'delta_roll': 'Change in end-effector roll rotation (radians)',
                'delta_pitch': 'Change in end-effector pitch rotation (radians)',
                'delta_yaw': 'Change in end-effector yaw rotation (radians)',
                'delta_gripper': 'Change in gripper position/state'
            }
        }
        
        metadata_file = output_dir / "metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"""
✅ GELLO dataset collection complete!

📊 Results:
  - Dataset: {dataset_name}
  - Successful episodes: {len(collected_episodes)}
  - Total attempts: {attempted_episodes}
  - Success rate: {len(collected_episodes)/attempted_episodes:.1%}
  - Control frequency: {self.control_frequency}Hz
  - Instruction diversity: {len(unique_instructions)} unique instructions
  - Data location: {output_dir}

📝 Instructions used:
{chr(10).join(f"  • {instr}" for instr in unique_instructions)}

🔄 Next steps for OpenVLA training:
1. Verify data quality: python replay_gello_data.py {output_dir}
2. Convert to RLDS format using kpertsch/rlds_dataset_builder
3. Register dataset with OpenVLA data loader
4. Add transform function for OpenVLA compatibility
5. Start finetuning with your collected data

📚 See: https://github.com/kpertsch/rlds_dataset_builder for RLDS conversion
📚 See: OpenVLA documentation for training setup
        """)

    def preprocess_image(self, img_array: np.ndarray) -> np.ndarray:
        """
        Preprocess camera image for OpenVLA training.
        
        Args:
            img_array: Raw camera image (H, W, 3) in RGB format
            
        Returns:
            Processed image (224, 224, 3) ready for OpenVLA
        """
        # Resize to 224x224 using OpenCV for efficiency
        resized = cv2.resize(img_array, (224, 224), interpolation=cv2.INTER_LINEAR)
        
        # Ensure uint8 format
        resized = resized.astype(np.uint8)
        
        # Optional: Add normalization if needed for your specific setup
        # resized = resized / 255.0  # Normalize to [0, 1] if required
        
        return resized


def main(
    num_episodes: int = 10,
    robot_type: str = "xarm",
    robot_hostname: str = "127.0.0.1",
    robot_port: int = 6001,
    camera_port: int = 6000,  # Changed to camera_port (ZMQ port) instead of camera_index
    control_frequency: float = 5.0,
    use_camera_nodes: bool = True,  # New parameter to choose camera method
):
    """
    Record demonstration data during external teleoperation for OpenVLA training.
    
    Args:
        num_episodes: Number of successful episodes to collect
        robot_type: Type of robot (sim_xarm, xarm, sim_panda, etc.)
        robot_hostname: Robot server hostname
        robot_port: Robot server port
        camera_port: Camera port (ZMQ port if use_camera_nodes=True, camera index if False)
        control_frequency: Control frequency in Hz (OpenVLA recommends 5-10Hz)
        use_camera_nodes: If True, use ZMQ camera nodes (faster), if False use direct OpenCV
    """
    
    print("🚀 Data Collection for OpenVLA Training (External Teleoperation Mode)")
    print("=" * 70)
    print(f"📊 Target episodes: {num_episodes}")
    print(f"🤖 Robot type: {robot_type}")
    print(f"🎛️  Control frequency: {control_frequency}Hz")
    print(f"📷 Camera: {'ZMQ node port ' + str(camera_port) if use_camera_nodes else 'OpenCV index ' + str(camera_port)}")
    print("⚠️  IMPORTANT: Make sure to run 'python experiments/run_env.py agent=gello' first!")
    if use_camera_nodes:
        print("⚠️  IMPORTANT: Make sure to run 'python experiments/launch_camera_nodes.py' first!")
    print("=" * 70)
    
    collector = GelloDataCollector(
        robot_type=robot_type,
        robot_hostname=robot_hostname,
        robot_port=robot_port,
        camera_port=camera_port,
        control_frequency=control_frequency,
        use_camera_nodes=use_camera_nodes,
    )
    
    collector.collect_dataset(num_episodes)


if __name__ == "__main__":
    fire.Fire(main)
