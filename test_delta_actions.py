#!/usr/bin/env python3
"""
Test delta action collection by simulating robot state changes.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

def test_delta_action_calculation():
    """Test the delta action calculation logic."""
    
    print("🧪 Testing Delta Action Calculation\n")
    
    # Simulate robot states
    states = [
        # [x, y, z, roll, pitch, yaw, gripper]
        [0.5, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0],      # Initial position
        [0.51, 0.01, 0.31, 0.1, 0.0, 0.0, 0.0],   # Small movement
        [0.52, 0.02, 0.32, 0.2, 0.1, 0.0, 0.5],   # Larger movement + gripper
        [0.52, 0.02, 0.32, 0.2, 0.1, 0.0, 1.0],   # Only gripper change
        [0.50, 0.00, 0.30, 0.0, 0.0, 0.0, 1.0],   # Move back to start
    ]
    
    prev_state = None
    
    print("Step | Current State                              | Delta Action")
    print("-" * 80)
    
    for step, current_state in enumerate(states):
        current_state = np.array(current_state)
        
        if step == 0:
            # First step: no action
            action = np.zeros(7)
            prev_state = current_state.copy()
        else:
            # Calculate delta action
            action = current_state - prev_state
            prev_state = current_state.copy()
        
        # Format current state
        state_str = f"[{', '.join(f'{s:+.2f}' for s in current_state)}]"
        action_str = f"[{', '.join(f'{a:+.3f}' for a in action)}]"
        
        print(f"{step:4d} | {state_str:42s} | {action_str}")
        
        # Explain the action
        if step == 0:
            print(f"     | Initial position - no action")
        else:
            movements = []
            if abs(action[0]) > 0.001: movements.append(f"Δx={action[0]:+.3f}m")
            if abs(action[1]) > 0.001: movements.append(f"Δy={action[1]:+.3f}m")
            if abs(action[2]) > 0.001: movements.append(f"Δz={action[2]:+.3f}m")
            if abs(action[3]) > 0.001: movements.append(f"Δroll={action[3]:+.3f}rad")
            if abs(action[4]) > 0.001: movements.append(f"Δpitch={action[4]:+.3f}rad")
            if abs(action[5]) > 0.001: movements.append(f"Δyaw={action[5]:+.3f}rad")
            if abs(action[6]) > 0.001: movements.append(f"Δgripper={action[6]:+.3f}")
            
            if movements:
                print(f"     | Changes: {', '.join(movements)}")
            else:
                print(f"     | No significant movement")
    
    print(f"\n✅ Delta Action Calculation Test Complete")
    print(f"\n📊 Key Benefits of Delta Actions:")
    print(f"   - Represent relative changes instead of absolute positions")
    print(f"   - More stable for learning (less dependent on workspace coordinates)")
    print(f"   - Better generalization across different starting positions")
    print(f"   - Smoother action distributions (centered around zero)")
    print(f"   - Compatible with many robot learning algorithms")

def test_quaternion_to_euler_delta():
    """Test quaternion to euler conversion for delta calculation."""
    
    print(f"\n🔄 Testing Quaternion to Euler Delta Calculation\n")
    
    # Test quaternions (w, x, y, z format from robot)
    quaternions = [
        [1.0, 0.0, 0.0, 0.0],      # Identity (no rotation)
        [0.966, 0.0, 0.0, 0.259],  # 30 degrees around Z
        [0.933, 0.0, 0.067, 0.354], # Small rotation change
    ]
    
    prev_euler = None
    
    print("Step | Quaternion [w,x,y,z]      | Euler [r,p,y] (rad)      | Delta [Δr,Δp,Δy] (rad)")
    print("-" * 85)
    
    for step, quat in enumerate(quaternions):
        # Convert quaternion to scipy format (x, y, z, w)
        scipy_quat = [quat[1], quat[2], quat[3], quat[0]]
        
        # Convert to euler angles
        rotation = R.from_quat(scipy_quat)
        euler = rotation.as_euler('xyz', degrees=False)
        
        if step == 0:
            delta_euler = np.zeros(3)
            prev_euler = euler.copy()
        else:
            delta_euler = euler - prev_euler
            prev_euler = euler.copy()
        
        quat_str = f"[{', '.join(f'{q:+.3f}' for q in quat)}]"
        euler_str = f"[{', '.join(f'{e:+.3f}' for e in euler)}]"
        delta_str = f"[{', '.join(f'{d:+.3f}' for d in delta_euler)}]"
        
        print(f"{step:4d} | {quat_str:25s} | {euler_str:25s} | {delta_str}")
    
    print(f"\n✅ Quaternion to Euler Delta Test Complete")

if __name__ == "__main__":
    test_delta_action_calculation()
    test_quaternion_to_euler_delta()
