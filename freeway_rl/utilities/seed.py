import random
import numpy as np
import torch
import gymnasium as gym

def set_seed(seed: int, env: gym.Env = None) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: The seed integer.
        env: The Gymnasium environment to seed, if provided.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
    # Note on reproducibility trade-offs:
    # Enabling deterministic mode in PyTorch ensures exact reproducibility but significantly decreases performance.
    # We do not enforce torch.backends.cudnn.deterministic = True by default, but user can set it if required.
    # torch.backends.cudnn.deterministic = False
    # torch.backends.cudnn.benchmark = True
    
    if env is not None:
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
