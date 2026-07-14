import numpy as np
import torch
from typing import Tuple, Dict, Any

class ReplayBuffer:
    def __init__(self, capacity: int, input_shape: tuple = (4, 84, 84)):
        """
        Memory-efficient Replay Buffer storing only the current state as uint8.
        The next_state is retrieved as the state at index (idx + 1) % capacity.
        
        Args:
            capacity: Maximum number of transitions to store.
            input_shape: Shape of stacked state, e.g., (4, 84, 84).
        """
        self.capacity = capacity
        self.input_shape = input_shape
        
        # Pre-allocate numpy arrays to avoid memory fragmentation
        self.states = np.zeros((capacity, *input_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.bool_)
        self.truncated = np.zeros(capacity, dtype=np.bool_)
        
        self.pos = 0
        self.size = 0

    def add(
        self, 
        state: np.ndarray, 
        action: int, 
        reward: float, 
        next_state: np.ndarray, 
        terminated: bool, 
        truncated: bool
    ) -> None:
        """
        Store a transition in the buffer.
        
        Args:
            state: Current state of shape (4, 84, 84).
            action: Action taken.
            reward: Reward received.
            next_state: Next state of shape (4, 84, 84) (stored implicitly at next index).
            terminated: Whether the episode terminated.
            truncated: Whether the episode was truncated.
        """
        self.states[self.pos] = state.astype(np.uint8)
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.terminated[self.pos] = terminated
        self.truncated[self.pos] = truncated
        
        # If this step is terminal (terminated or truncated), we also store the next_state
        # at the subsequent index to allow retrieving it, even though we won't sample across episodes.
        # This keeps the next-state indexing consistent.
        next_pos = (self.pos + 1) % self.capacity
        self.states[next_pos] = next_state.astype(np.uint8)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample.
            device: PyTorch device to move the batch to.
            
        Returns:
            Tuple of tensors: (states, actions, rewards, next_states, terminated, truncated).
        """
        # We sample indices from 0 to self.size - 1.
        # To avoid boundary errors where next_state points to an overwritten index or the next write pointer,
        # we exclude the current write pointer (pos) and its predecessor from being sampled.
        valid_indices = np.arange(self.size)
        
        # Exclude the transition currently being pointed to by self.pos, since it has not been written yet
        # or represents the oldest transition that is about to be overwritten.
        # Also exclude (pos - 1) % capacity if we are retrieving next_state from (idx + 1) % capacity,
        # to ensure next_state is valid.
        exclude = {self.pos}
        if self.size > 1:
            exclude.add((self.pos - 1) % self.capacity)
            
        mask = np.isin(valid_indices, list(exclude), invert=True)
        sampleable_indices = valid_indices[mask]
        
        if len(sampleable_indices) < batch_size:
            # Fallback if the buffer is not full enough to exclude boundary indices safely
            indices = np.random.choice(self.size, batch_size, replace=True)
        else:
            indices = np.random.choice(sampleable_indices, batch_size, replace=False)
            
        next_indices = (indices + 1) % self.capacity

        # Load samples and convert to torch tensors
        states_raw = self.states[indices]
        next_states_raw = self.states[next_indices]
        
        # Convert to float32 and scale to [0, 1] on CPU first, then transfer to GPU
        states = torch.as_tensor(states_raw, dtype=torch.float32, device=device).div_(255.0)
        next_states = torch.as_tensor(next_states_raw, dtype=torch.float32, device=device).div_(255.0)
        
        actions = torch.as_tensor(self.actions[indices], dtype=torch.int64, device=device)
        rewards = torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=device)
        terminated = torch.as_tensor(self.terminated[indices], dtype=torch.float32, device=device)
        truncated = torch.as_tensor(self.truncated[indices], dtype=torch.float32, device=device)

        return states, actions, rewards, next_states, terminated, truncated

    def __len__(self) -> int:
        return self.size
