import os
import sys
import torch
import numpy as np

# Add the parent directory of freeway_rl to sys.path to enable absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeway_rl.agents.dueling_network import DuelingQNetwork

def test_dueling_network():
    """Test the Dueling Q-Network architecture and forward/backward passes."""
    batch_size = 4
    input_shape = (4, 84, 84)
    num_actions = 3
    
    # Initialize network
    net = DuelingQNetwork(input_shape, num_actions)
    
    # Create random batch of shape (batch_size, channels, height, width)
    x = torch.randn(batch_size, *input_shape)
    
    # Forward pass
    q_values = net(x)
    
    # Test output dimensions: shape must be (batch_size, num_actions)
    assert q_values.shape == (batch_size, num_actions)
    
    # Check for NaN or Inf
    assert not torch.isnan(q_values).any()
    assert not torch.isinf(q_values).any()
    
    # Verify backward pass and gradient tracking
    loss = q_values.sum()
    loss.backward()
    
    # Ensure gradients are calculated for parameters in both streams and feature extractor
    for name, param in net.named_parameters():
        assert param.grad is not None, f"Parameter {name} did not receive gradients"
        assert not torch.isnan(param.grad).any(), f"Gradient of {name} is NaN"
        assert not torch.isinf(param.grad).any(), f"Gradient of {name} is Inf"
        
    print("Network test passed!")
