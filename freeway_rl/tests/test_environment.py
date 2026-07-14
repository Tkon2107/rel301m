import os
import sys
import numpy as np
import gymnasium as gym
import pytest

# Add the parent directory of freeway_rl to sys.path to enable absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeway_rl.environments import make_freeway_env

def test_environment_initialization():
    """Test that the environment initializes and has correct properties."""
    try:
        env = make_freeway_env(env_id="ALE/Freeway-v5", frame_stack=4, frame_size=84)
    except Exception as e:
        pytest.skip(f"Arcade Learning Environment (ALE) or ROM is not installed: {e}")
        
    # Check action space
    assert isinstance(env.action_space, gym.spaces.Discrete)
    assert env.action_space.n == 3  # NOOP, UP, DOWN
    
    # Check observation space
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert env.observation_space.shape == (4, 84, 84)
    assert env.observation_space.dtype == np.uint8
    
    env.close()

def test_environment_reset_and_step():
    """Test environment reset behavior and step outputs."""
    try:
        env = make_freeway_env(env_id="ALE/Freeway-v5", frame_stack=4, frame_size=84)
    except Exception as e:
        pytest.skip(f"Arcade Learning Environment (ALE) or ROM is not installed: {e}")
        
    obs, info = env.reset(seed=42)
    
    # After reset, the frame stack should replicate the first frame 4 times
    assert obs.shape == (4, 84, 84)
    assert np.all(obs[0] == obs[1])
    assert np.all(obs[1] == obs[2])
    assert np.all(obs[2] == obs[3])
    
    # Take a step
    action = 1  # UP action
    next_obs, reward, terminated, truncated, info = env.step(action)
    
    assert next_obs.shape == (4, 84, 84)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    
    # Check stacking behavior: last frame of next_obs should be the new observation,
    # and first three frames should be the last three frames of the previous observation
    assert np.all(next_obs[0] == obs[1])
    assert np.all(next_obs[1] == obs[2])
    assert np.all(next_obs[2] == obs[3])
    
    env.close()
