import os
import sys
import numpy as np
import torch

# Add the parent directory of freeway_rl to sys.path to enable absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeway_rl.agents.replay_buffer import ReplayBuffer

def test_replay_buffer():
    """Test Replay Buffer insertion and sampling mechanics."""
    capacity = 100
    input_shape = (4, 84, 84)
    batch_size = 8
    device = torch.device("cpu")
    
    buffer = ReplayBuffer(capacity=capacity, input_shape=input_shape)
    
    # Check initial properties
    assert len(buffer) == 0
    
    # Create fake transition data
    state = np.ones(input_shape, dtype=np.uint8) * 5
    action = 1
    reward = 1.0
    next_state = np.ones(input_shape, dtype=np.uint8) * 10
    terminated = False
    truncated = False
    
    # Insert transitions
    for i in range(10):
        buffer.add(state + i, action, reward, next_state + i, terminated, truncated)
        
    assert len(buffer) == 10
    
    # Sample batch
    states, actions, rewards, next_states, terminated_tensor, truncated_tensor = buffer.sample(batch_size, device)
    
    # Test tensor shapes
    assert states.shape == (batch_size, *input_shape)
    assert next_states.shape == (batch_size, *input_shape)
    assert actions.shape == (batch_size,)
    assert rewards.shape == (batch_size,)
    assert terminated_tensor.shape == (batch_size,)
    assert truncated_tensor.shape == (batch_size,)
    
    # Test types and value range (states scaled to [0.0, 1.0])
    assert states.dtype == torch.float32
    assert next_states.dtype == torch.float32
    assert actions.dtype == torch.int64
    assert rewards.dtype == torch.float32
    
    assert torch.max(states) <= 1.0
    assert torch.min(states) >= 0.0
    
    # Test buffer capacity limit (wrap-around)
    small_buffer = ReplayBuffer(capacity=5, input_shape=input_shape)
    for i in range(7):
        small_buffer.add(state, action, reward, next_state, terminated, truncated)
    assert len(small_buffer) == 5
    
    print("Replay buffer test passed!")
