import torch
import torch.nn as nn
import numpy as np

class DuelingQNetwork(nn.Module):
    def __init__(self, input_shape: tuple, num_actions: int):
        """
        Dueling Q-Network Architecture.
        
        Args:
            input_shape: Shape of the input tensor (Channels, Height, Width), e.g., (4, 84, 84).
            num_actions: Number of output actions.
        """
        super().__init__()
        self.input_shape = input_shape
        self.num_actions = num_actions

        # Feature extractor using standard Atari CNN architecture
        self.features = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        # Compute CNN output feature dimension dynamically using a dummy tensor
        dummy_input = torch.zeros(1, *input_shape)
        dummy_output = self.features(dummy_input)
        self.cnn_output_dim = int(np.prod(dummy_output.shape))

        # Dueling streams: Value stream and Advantage stream
        self.value_stream = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.cnn_output_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )

        self.advantage_stream = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.cnn_output_dim, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

        # Initialize network weights
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Apply Kaiming/He initialization for Conv and Linear layers with ReLU activation."""
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # He initialization
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (Batch, Channels, Height, Width).
            
        Returns:
            Q-values tensor of shape (Batch, num_actions).
        """
        # Feature extraction
        features = self.features(x)
        
        # Stream separation
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Combine using the dueling formula
        # Q(s, a) = V(s) + A(s, a) - Mean(A(s, a'))
        q_values = values + advantages - advantages.mean(dim=1, keepdim=True)
        
        return q_values
