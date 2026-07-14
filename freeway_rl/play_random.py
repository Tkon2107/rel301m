import os
import sys

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import argparse
import numpy as np
import gymnasium as gym

# Add the parent directory of freeway_rl to sys.path to enable absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeway_rl.environments import make_freeway_env

def play_random(episodes: int, record: bool, video_dir: str) -> None:
    """
    Run a random agent in the Freeway environment.
    
    Args:
        episodes: Number of episodes to play.
        record: Whether to record video.
        video_dir: Directory to save the video.
    """
    print(f"Bắt đầu chạy Random Agent trong {episodes} episode...")
    
    # 1. Initialize environment
    render_mode = "rgb_array" if record else None
    env = make_freeway_env(env_id="ALE/Freeway-v5", render_mode=render_mode)
    
    if record:
        os.makedirs(video_dir, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=lambda ep: True,  # Record all episodes
            name_prefix="random-agent"
        )
        print(f"-> Chế độ quay video đã được bật. Video sẽ được lưu vào: {video_dir}")
        
    scores = []
    episode_lengths = []
    
    # Action space details
    # 0: NOOP, 1: UP, 2: DOWN
    action_space = env.action_space
    
    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        
        while not done:
            action = action_space.sample()  # Random action
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated
            
        scores.append(total_reward)
        episode_lengths.append(steps)
        print(f"Episode {ep + 1}: Score = {total_reward}, Length = {steps} steps")
        
    env.close()
    
    # 2. Statistics
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    min_score = np.min(scores)
    max_score = np.max(scores)
    median_score = np.median(scores)
    avg_length = np.mean(episode_lengths)
    
    print("\n" + "=" * 50)
    print("THỐNG KÊ HIỆU NĂNG - RANDOM AGENT (BASELINE)")
    print("=" * 50)
    print(f"Số lượng episode đã chơi : {episodes}")
    print(f"Mean Score (Điểm TB)    : {mean_score:.2f}")
    print(f"Standard Deviation      : {std_score:.2f}")
    print(f"Minimum Score           : {min_score:.2f}")
    print(f"Maximum Score           : {max_score:.2f}")
    print(f"Median Score            : {median_score:.2f}")
    print(f"Average Episode Length  : {avg_length:.1f} steps")
    print("=" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy Random Agent làm baseline cho game Freeway")
    parser.add_argument("--episodes", type=int, default=10, help="Số lượng episode cần chạy")
    parser.add_argument("--record", action="store_true", help="Có quay video lại hay không")
    parser.add_argument("--video-dir", type=str, default="videos", help="Thư mục lưu video")
    args = parser.parse_args()
    
    play_random(args.episodes, args.record, args.video_dir)
