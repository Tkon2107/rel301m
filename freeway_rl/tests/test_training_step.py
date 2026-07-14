import os
import sys
import copy
import torch

# Add the parent directory of freeway_rl to sys.path to enable absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freeway_rl.agents.dqn_agent import DQNAgent

def test_training_step():
    """Verify that a single training update modifies the online network but leaves the target network unchanged."""
    input_shape = (4, 84, 84)
    num_actions = 3
    device = torch.device("cpu")
    
    agent = DQNAgent(
        input_shape=input_shape,
        num_actions=num_actions,
        learning_rate=0.001,
        gamma=0.99,
        target_update_interval=10,
        device=device
    )
    
    # Capture weights of both networks before updates
    online_params_before = copy.deepcopy(list(agent.online_net.parameters()))
    target_params_before = copy.deepcopy(list(agent.target_net.parameters()))
    
    # Create fake training batch
    batch_size = 2
    states = torch.randn(batch_size, *input_shape, device=device)
    actions = torch.randint(0, num_actions, (batch_size,), device=device)
    rewards = torch.randn(batch_size, device=device)
    next_states = torch.randn(batch_size, *input_shape, device=device)
    terminated = torch.zeros(batch_size, device=device)
    truncated = torch.zeros(batch_size, device=device)
    
    batch = (states, actions, rewards, next_states, terminated, truncated)
    
    # Execute train step
    metrics = agent.train_step(batch)
    
    # Check loss
    loss = metrics["loss"]
    assert isinstance(loss, float)
    assert not torch.isnan(torch.tensor(loss))
    
    # Check online parameters changed
    online_changed = False
    for p_before, p_after in zip(online_params_before, agent.online_net.parameters()):
        if not torch.equal(p_before, p_after):
            online_changed = True
            break
    assert online_changed, "Online network parameters did not change after optimizer step"
    
    # Check target parameters stayed the same (since update count = 1 < target_update_interval = 10)
    for p_before, p_after in zip(target_params_before, agent.target_net.parameters()):
        assert torch.equal(p_before, p_after), "Target network parameters changed prematurely"
        
    print("Training step test passed!")
