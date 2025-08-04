#!/usr/bin/env python3
"""
Test script to demonstrate the difference between GELLO and RLDS storage formats.
"""

import numpy as np
from pathlib import Path
import tempfile

def create_gello_format_npz():
    """Create NPZ file in GELLO format (step-by-step arrays)."""
    
    # Simulate 5 steps of data
    num_steps = 5
    
    # Create step-wise arrays (each step is a row)
    images = np.random.randint(0, 255, (num_steps, 224, 224, 3), dtype=np.uint8)
    actions = np.random.randn(num_steps, 7).astype(np.float32)
    robot_poses = np.random.randn(num_steps, 7).astype(np.float32)
    is_terminal = np.array([False, False, False, False, True])
    is_first = np.array([True, False, False, False, False])
    timestamps = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    language_instruction = np.array(['pick up red block'] * num_steps)
    
    # Save in GELLO format (arrays with steps as first dimension)
    gello_data = {
        'episode_id': 1,
        'robot_type': 'xarm',
        'language_instruction': language_instruction,
        'image': images,
        'action': actions,
        'robot_pose': robot_poses,
        'is_terminal': is_terminal,
        'is_first': is_first,
        'timestamp': timestamps
    }
    
    return gello_data

def create_rlds_format_npz():
    """Create NPZ file in RLDS format (nested steps structure)."""
    
    # Create steps as list of dictionaries
    steps = []
    for i in range(5):
        step_data = {
            'image': np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8),
            'action': np.random.randn(7).astype(np.float32),
            'robot_pose': np.random.randn(7).astype(np.float32),
            'language_instruction': 'pick up red block',
            'reward': 0.0 if i < 4 else 1.0,
            'is_terminal': i == 4,
            'is_first': i == 0,
        }
        steps.append(step_data)
    
    # Save in RLDS format (episode metadata + steps list)
    rlds_data = {
        'episode_id': 1,
        'language_instruction': 'pick up red block',
        'environment_name': 'test_env',
        'steps': steps
    }
    
    return rlds_data

def demonstrate_storage_difference():
    """Show the key difference between storage formats."""
    
    print("🔍 STORAGE FORMAT COMPARISON\n")
    
    # Create sample data
    gello_data = create_gello_format_npz()
    rlds_data = create_rlds_format_npz()
    
    print("📊 GELLO FORMAT (step-by-step arrays):")
    print("   Structure: Arrays with steps as first dimension")
    print(f"   - image: {gello_data['image'].shape}")
    print(f"   - action: {gello_data['action'].shape}")
    print(f"   - robot_pose: {gello_data['robot_pose'].shape}")
    print(f"   - is_terminal: {gello_data['is_terminal'].shape}")
    print(f"   - is_first: {gello_data['is_first'].shape}")
    print(f"   - Access step 2: action[2] = {gello_data['action'][2]}")
    print(f"   - Access all step 2 data: image[2], action[2], robot_pose[2], etc.")
    
    print(f"\n📊 RLDS FORMAT (nested steps structure):")
    print("   Structure: Episode metadata + list of step dictionaries")
    print(f"   - episode_id: {rlds_data['episode_id']}")
    print(f"   - language_instruction: {rlds_data['language_instruction']}")
    print(f"   - steps: list of {len(rlds_data['steps'])} step dictionaries")
    print(f"   - Step 2 image shape: {rlds_data['steps'][2]['image'].shape}")
    print(f"   - Step 2 action: {rlds_data['steps'][2]['action']}")
    print(f"   - Access step 2: steps[2]['action'], steps[2]['image'], etc.")
    
    print(f"\n🔄 CONVERSION:")
    print("   RLDS → GELLO: Convert steps list to step-wise arrays")
    print("   GELLO → RLDS: Convert step-wise arrays to steps list")
    
    print(f"\n📈 STORAGE EFFICIENCY:")
    print("   GELLO: More efficient for ML training (direct array access)")
    print("   RLDS: More structured for metadata and episode organization")
    
    # Test with temporary files
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        
        # Save GELLO format
        gello_file = temp_path / "gello_format.npz"
        np.savez_compressed(gello_file, **gello_data)
        
        # Convert RLDS format to GELLO-style for saving
        rlds_converted = convert_rlds_to_gello_format(rlds_data)
        rlds_file = temp_path / "rlds_format.npz"
        np.savez_compressed(rlds_file, **rlds_converted)
        
        # Check file sizes
        gello_size = gello_file.stat().st_size
        rlds_size = rlds_file.stat().st_size
        
        print(f"\n💾 FILE SIZES:")
        print(f"   GELLO format: {gello_size} bytes")
        print(f"   RLDS→GELLO converted: {rlds_size} bytes")
        print(f"   Difference: {abs(gello_size - rlds_size)} bytes")

def convert_rlds_to_gello_format(rlds_data):
    """Convert RLDS format to GELLO format for NPZ storage."""
    
    # Extract episode metadata
    gello_format = {
        'episode_id': rlds_data['episode_id'],
        'language_instruction': rlds_data['language_instruction'],
        'environment_name': rlds_data.get('environment_name', 'unknown')
    }
    
    # Convert steps list to step-wise arrays
    if rlds_data['steps']:
        # Get all keys from first step
        step_keys = rlds_data['steps'][0].keys()
        
        for key in step_keys:
            # Collect all values for this key across steps
            values = [step[key] for step in rlds_data['steps']]
            
            # Convert to numpy array
            if key == 'language_instruction':
                # String arrays
                gello_format[key] = np.array(values)
            else:
                # Numeric arrays
                gello_format[key] = np.array(values)
    
    return gello_format

if __name__ == "__main__":
    demonstrate_storage_difference()
