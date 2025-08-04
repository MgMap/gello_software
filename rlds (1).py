#!/usr/bin/env python3
"""
Collect tele-operated trajectories in SimplerEnv with a Nintendo Switch
controller and save to RLDS format for OpenVLA training.

This script follows the kpertsch/rlds_dataset_builder pattern for proper OpenVLA compatibility.
MODIFIED: Only saves successful episodes as per PI guidance.
"""

from datetime import datetime
from pathlib import Path
import time
import socket
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import fire
import simpler_env
from simpler_env.utils.env.observation_utils import (
    get_image_from_maniskill2_obs_dict,
)

# ── TCP receiver (connect-once, non-blocking reads) ────────────────────
TCP_PORT = 5555
_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
_sock.bind(("0.0.0.0", TCP_PORT))
_sock.listen(1)
print("Waiting for controller stream on TCP 5555 …")
_conn, _ = _sock.accept()                 # blocks until the Mac connects
_conn.setblocking(False)

_last = np.zeros(9, dtype=np.float32)     # [action(7), quit flag, start flag]

# ── Episode-level language helper ──────────────────────────────────────
def episode_instruction(env, info, env_name: str) -> str:
    if "target_drawer" in info:                     # any drawer task
        drawer = info["target_drawer"]
        obj = info.get("object_name")

        # recognise **all** place-drawer envs, even custom names
        if obj is None and "place" in env_name.lower():
            if getattr(env, "model_id", None):
                obj = env._get_instruction_obj_name(env.model_id)

        if obj:                                     # place-drawer
            return f"place {obj} into {drawer} drawer"

        # open-drawer / close-drawer
        return env.get_language_instruction()

    # pick / move-near / …
    return env.get_language_instruction()

def get_switch_action() -> np.ndarray:
    """Return the latest 7-float action vector (dx … gripper)."""
    global _last
    try:
        data = _conn.recv(36)             # exactly 9 floats = 36 bytes
        if data:                          # ignore empty packets
            _last = np.frombuffer(data, dtype=np.float32).copy()  # Make writable copy
    except BlockingIOError:
        pass                              # nothing arrived this frame
    return _last[:7]                      # first 7 floats = action

def wants_quit() -> bool:
    """PLUS button flag sent as the 8th float."""
    return bool(_last[7])

def wants_start() -> bool:
    """PLUS button flag sent as the 8th float (same as quit)."""
    return bool(_last[7])

def clear_start_flag():
    """Clear the start flag after episode begins."""
    global _last
    _last[7] = 0.0

# ── matplotlib defaults (prevent key clashes) ──────────────────────────
plt.rcParams["keymap.quit"].remove("q")
plt.rcParams["keymap.save"].remove("s")

# ── Episode Data Collection and Storage ─────────────────────────────────
def collect_episode_data(env, env_name: str, episode_id: int, ignore_quit_for: int):
    """Collect a single episode and return the raw data ONLY if successful."""
    
    obs, info = env.reset()
    instruction = episode_instruction(env, info, env_name)   # ← pass env_name

    
    # Show the task instruction prominently
    print(f"\n📋 TASK FOR THIS EPISODE:")
    print(f"   {instruction}")
    print("=" * (len(instruction) + 6))
    print("🎮 Start demonstrating! (+ button to quit if needed)\n")
    
    episode_data = {
        'episode_id': episode_id,
        'language_instruction': instruction,  # ← Now episode-specific
        'environment_name': env_name,
        'steps': []
    }

    step_count = 0
    
    while True:
        # Show RGB observation
        img = Image.fromarray(get_image_from_maniskill2_obs_dict(env, obs))
        resized = np.array(img.resize((224, 224), Image.BILINEAR))
        plt.imshow(img)
        plt.axis("off")
        plt.draw()
        plt.pause(0.001)
        plt.cla()

        # Check for quit button
        if ignore_quit_for > 0:          # still in debounce window
            ignore_quit_for -= 1
        elif wants_quit():               # only allowed after window expires
            print(f"\nEpisode ended by + button (step {step_count})")
            print("❌ Episode manually terminated - not saving")
            return None

        action = get_switch_action()
        
        print(
            f"\rStep {step_count:3d} | Action: "
            + " | ".join(f"{a:+.02f}" for a in action),
            end="",
            flush=True,
        )

        # Step only if something changed
        if np.any(np.abs(action) > 1e-3):
            obs, reward, success, truncated, _ = env.step(action)
            done = success or truncated
            step_count += 1

            # Store step data with episode-specific instruction
            step_data = {
                'image': resized.astype(np.uint8),
                'robot_pose': obs["agent"]["base_pose"].tolist(),
                'language_instruction': instruction,  # ← Episode-specific instruction
                'action': action.tolist(),
                'reward': reward,
                'is_terminal': done,
                'is_first': step_count == 1,
            }
            
            episode_data['steps'].append(step_data)

            if done:
                if success:
                    print(f"\n🎉 Episode completed successfully! (step {step_count})")
                    print(f"   Task: {instruction}")  # ← Show what task was completed
                    print(f"   Final reward: {reward:.3f}")
                    return episode_data
                else:
                    print(f"\n❌ Episode truncated/failed (step {step_count}) - not saving")
                    print(f"   Task was: {instruction}")
                    print(f"   Final reward: {reward:.3f}")
                    return None
        else:
            time.sleep(0.01)

    return None

def save_episode_to_file(episode_data, output_dir: Path):
    """Save episode data to individual file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    episode_file = output_dir / f"episode_{episode_data['episode_id']:06d}.npz"
    np.savez_compressed(episode_file, **episode_data)
    print(f"💾 SUCCESS: Episode {episode_data['episode_id']} saved to {episode_file}")
    return episode_file

# ── MAIN TRAJECTORY COLLECTION LOGIC ───────────────────────────────────
def collect_trajectory(env_name: str, num_trajs: int):
    """
    Collect `num_trajs` Switch-tele-operated demos in SimplerEnv `env_name`.
    Saves episodes as individual files for later RLDS conversion.
    ONLY SAVES SUCCESSFUL EPISODES.
    """
    
    # Create output directory with timestamp
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    dataset_name = f"{env_name}_{num_trajs}trajs_switch_{timestamp}_success_only"
    output_dir = Path(f"./collected_data/{dataset_name}")
    
    plt.figure()
    env = simpler_env.make(env_name)

    print(f"Collecting trajectories in {env_name}")
    print(f"Saving to: {output_dir}")
    print("🎯 SUCCESS-ONLY MODE: Only successful episodes will be saved")
    print("📝 ADAPTIVE MODE: Instructions captured per episode for randomized tasks")
    print(
        "Controls: Left hand (L-stick, L/ZL) = translation, "
        "Right hand (R-stick, R/ZR) = rotation, A/B = gripper, + = start/quit"
    )

    collected_episodes = []
    attempted_episodes = 0
    unique_instructions = set()

    ep_i = 1
    while len(collected_episodes) < num_trajs:
        attempted_episodes += 1
        print(f"\nAttempt {attempted_episodes} (Target: {len(collected_episodes) + 1}/{num_trajs} successes) – press + button to start…")
        
        # Wait for + button to be released first
        while wants_start():
            time.sleep(0.1)
            get_switch_action()
        
        # Now wait for + button press to start episode
        while not wants_start():
            time.sleep(0.1)
            get_switch_action()
        
        print("Episode starting...")
        clear_start_flag()
        
        ignore_quit_for = 10                # ≈ 10 * 0.03 s  ➜  0.3 s debounce
        episode_data = collect_episode_data(env, env_name, ep_i, ignore_quit_for) # Collect episode data (now captures instruction per episode)
        
        if episode_data:
            unique_instructions.add(episode_data['language_instruction'])
            episode_file = save_episode_to_file(episode_data, output_dir)
            collected_episodes.append(episode_file)
            ep_i += 1
            print(f"✅ Success {len(collected_episodes)}/{num_trajs} collected")
        else:
            print("⚠️  Episode failed or was quit - trying again")

    # Save metadata with instruction diversity info
    metadata = {
        'dataset_name': dataset_name,
        'environment_name': env_name,
        'num_episodes': len(collected_episodes),
        'attempted_episodes': attempted_episodes,
        'success_rate': len(collected_episodes) / attempted_episodes,
        'unique_instructions': list(unique_instructions),
        'instruction_diversity': len(unique_instructions),
        'episode_files': [str(f) for f in collected_episodes],
        'timestamp': timestamp,
        'collection_mode': 'success_only_adaptive_instructions'
    }
    
    metadata_file = output_dir / "metadata.json"
    import json
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"""
✅ Collection complete! {len(collected_episodes)} successful episodes saved.

Data location: {output_dir}
Success episodes: {len(collected_episodes)}
Total attempts: {attempted_episodes}
Success rate: {len(collected_episodes)/attempted_episodes:.1%}
Unique instructions: {len(unique_instructions)}

📝 Instructions captured:
{chr(10).join(f"  • {instr}" for instr in sorted(unique_instructions))}

🔄 Next steps:
1. Create RLDS dataset builder following kpertsch/rlds_dataset_builder
2. Copy your data to the appropriate dataset folder
3. Run 'tfds build' to create the RLDS dataset
4. Register dataset with OpenVLA data loader
5. Add transform function for OpenVLA compatibility

📚 See: https://github.com/kpertsch/rlds_dataset_builder for RLDS conversion
📚 See: OpenVLA docs for dataset registration
    """)

# ── entry-point ────────────────────────────────────────────────────────
if __name__ == "__main__":
    fire.Fire(collect_trajectory)
    
# python rlds.py google_robot_pick_standing_coke_can 3