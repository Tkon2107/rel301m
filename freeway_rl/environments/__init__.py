import ale_py
import gymnasium as gym
from freeway_rl.environments.freeway_wrappers import FreewayPreprocessObservation, FreewayFrameStack

def make_freeway_env(
    env_id: str = "ALE/Freeway-v5", 
    frame_stack: int = 4, 
    frame_size: int = 84,
    render_mode: str = None
) -> gym.Env:
    """
    Create a preprocessed and stacked Gymnasium environment for Atari Freeway.
    
    Args:
        env_id: Arcade Learning Environment ID.
        frame_stack: Number of frames to stack.
        frame_size: Height/Width size to resize.
        render_mode: Render mode for Gymnasium.
        
    Returns:
        The preprocessed, wrapped Gymnasium environment.
    """
    env = gym.make(
        env_id,
        obs_type="rgb",
        frameskip=4,
        repeat_action_probability=0.25,
        render_mode=render_mode
    )
    
    # 1. Preprocess: RGB -> Grayscale, Resize to frame_size x frame_size, dtype uint8
    env = FreewayPreprocessObservation(env, width=frame_size, height=frame_size)
    
    # 2. Stack frames: Stack 4 consecutive frames
    env = FreewayFrameStack(env, num_stack=frame_stack)
    
    return env
