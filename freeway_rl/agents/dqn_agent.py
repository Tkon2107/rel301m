import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Dict, Any
from freeway_rl.agents.dueling_network import DuelingQNetwork

class DQNAgent:
    def __init__(
        self,
        input_shape: tuple,
        num_actions: int,
        learning_rate: float = 0.0001,
        gamma: float = 0.99,
        target_update_interval: int = 10000,
        max_grad_norm: float = 10.0,
        device: torch.device = torch.device("cpu"),
        amp: bool = False
    ):
        """
        Dueling Double DQN (D3QN) Agent.
        
        Args:
            input_shape: Shape of stacked state, e.g., (4, 84, 84).
            num_actions: Number of output actions.
            learning_rate: Optimizer learning rate.
            gamma: Discount factor.
            target_update_interval: Steps between target network synchronizations.
            max_grad_norm: Maximum gradient norm for clipping.
            device: PyTorch device (cuda or cpu).
            amp: Whether to use Automatic Mixed Precision (AMP).
        """
        self.input_shape = input_shape
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.target_update_interval = target_update_interval
        self.max_grad_norm = max_grad_norm
        self.device = device
        self.amp = amp

        # Define networks
        self.online_net = DuelingQNetwork(input_shape, num_actions).to(device)
        self.target_net = DuelingQNetwork(input_shape, num_actions).to(device)
        
        # Initialize target network with online network's weights
        self.update_target_network()
        self.target_net.eval()  # Target network is always in eval mode

        # Optimizer
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=learning_rate)
        
        # Huber Loss (Smooth L1 Loss in PyTorch defaults to Huber behaviour)
        self.loss_fn = nn.SmoothL1Loss()

        # AMP GradScaler
        self.scaler = torch.amp.GradScaler("cuda", enabled=amp)

        # Step counters
        self.update_count = 0

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        """
        Select action using Epsilon-Greedy strategy.
        
        Args:
            state: Array of shape (4, 84, 84) representing the stacked state.
            epsilon: Current exploration rate.
            
        Returns:
            The selected action (int).
        """
        if random.random() < epsilon:
            return random.randint(0, self.num_actions - 1)
        
        # Greedy action
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0).div_(255.0)
        with torch.no_grad():
            q_values = self.online_net(state_tensor)
            action = q_values.argmax(dim=1).item()
        return action

    def update_target_network(self) -> None:
        """Hard update: copy weights from Online Network to Target Network."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def train_step(self, batch: Tuple[torch.Tensor, ...]) -> Dict[str, float]:
        """
        Perform a single training step on a batch of transitions.
        
        Formula for Double DQN target calculation:
        next_action = argmax OnlineNetwork(next_state)
        target = reward + gamma * TargetNetwork(next_state, next_action) * (1 - terminated)
        
        Args:
            batch: Tuple of tensors (states, actions, rewards, next_states, terminated, truncated).
            
        Returns:
            Dictionary containing loss and statistics.
        """
        states, actions, rewards, next_states, terminated, truncated = batch

        # Enable autocast for AMP if enabled
        with torch.amp.autocast("cuda", enabled=self.amp):
            # 1. Get current Q-values from Online Network
            # Shape: (batch_size, num_actions)
            q_values = self.online_net(states)
            # Select Q-value corresponding to the taken action: Q(s, a)
            # Shape: (batch_size, 1) -> squeeze to (batch_size,)
            state_action_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

            # 2. Double DQN target calculation
            with torch.no_grad():
                # a) Choose actions from Online Network: next_action = argmax_a Q_online(s', a)
                next_state_online_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                # b) Evaluate actions with Target Network: Q_target(s', next_action)
                next_state_target_q_values = self.target_net(next_states).gather(1, next_state_online_actions).squeeze(1)
                
                # Double DQN target formula:
                # target = reward + gamma * TargetNetwork(next_state, next_action) * (1 - terminated)
                # Note: We use terminated, not truncated, to avoid invalid bootstrapping at timeout.
                expected_state_action_values = rewards + self.gamma * next_state_target_q_values * (1.0 - terminated)

            # 3. Calculate loss (Huber Loss / Smooth L1 Loss)
            loss = self.loss_fn(state_action_values, expected_state_action_values)

        # 4. Backward pass & optimization step
        self.optimizer.zero_grad()
        
        # Scale loss if using AMP
        self.scaler.scale(loss).backward()
        
        # Unscale gradients before clipping (if using AMP)
        self.scaler.unscale_(self.optimizer)
        
        # Gradient clipping
        grad_norm = nn.utils.clip_grad_norm_(self.online_net.parameters(), self.max_grad_norm)
        
        # Check if loss or gradient is NaN/Inf
        loss_val = loss.item()
        if not np.isfinite(loss_val) or not np.isfinite(grad_norm.item()):
            # Raise exception to be caught in training loop to trigger safe save
            raise ValueError(f"Training step exploded: loss={loss_val}, grad_norm={grad_norm.item()}")

        # Optimizer step
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # Update step counters
        self.update_count += 1
        
        # Periodically synchronize target network
        if self.update_count % self.target_update_interval == 0:
            self.update_target_network()

        # Log some statistics
        with torch.no_grad():
            mean_q = state_action_values.mean().item()
            max_q = state_action_values.max().item()
            mean_target = expected_state_action_values.mean().item()

        return {
            "loss": loss_val,
            "grad_norm": grad_norm.item(),
            "mean_q_value": mean_q,
            "maximum_q_value": max_q,
            "mean_target_value": mean_target
        }

    def save(self, path: str, global_step: int, episode_number: int, epsilon: float, best_eval_score: float) -> None:
        """
        Save agent checkpoint.
        
        Args:
            path: Path to save the checkpoint file.
            global_step: Current global timestep.
            episode_number: Current training episode count.
            epsilon: Current exploration rate.
            best_eval_score: Best evaluation score recorded.
        """
        checkpoint = {
            "online_network_state_dict": self.online_net.state_dict(),
            "target_network_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": global_step,
            "episode_number": episode_number,
            "epsilon": epsilon,
            "best_evaluation_score": best_eval_score,
            "random_state": random.getstate(),
            "np_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            checkpoint["torch_cuda_random_state"] = torch.cuda.get_rng_state_all()
            
        torch.save(checkpoint, path)

    def load(self, path: str) -> dict:
        """
        Load agent checkpoint.
        
        Args:
            path: Path to the checkpoint file.
            
        Returns:
            Dictionary containing metadata (global_step, episode_number, epsilon, best_evaluation_score).
        """
        checkpoint = torch.load(
  	  path,
  	  map_location=self.device,
  	  weights_only=False
	)
        self.online_net.load_state_dict(checkpoint["online_network_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_network_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # Restore random states
        if "random_state" in checkpoint:
            random.setstate(checkpoint["random_state"])
        if "np_random_state" in checkpoint:
            np.random.set_state(checkpoint["np_random_state"])
        if "torch_random_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_random_state"].cpu())
        if "torch_cuda_random_state" in checkpoint and torch.cuda.is_available():
            # filter cuda device indices
            torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint["torch_cuda_random_state"]])

        return {
            "global_step": checkpoint.get("global_step", 0),
            "episode_number": checkpoint.get("episode_number", 0),
            "epsilon": checkpoint.get("epsilon", 1.0),
            "best_evaluation_score": checkpoint.get("best_evaluation_score", -9999.0)
        }
