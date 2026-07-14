import collections
import cv2
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

class FreewayPreprocessObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, width: int = 84, height: int = 84):
        """
        Preprocess Atari RGB frames to Grayscale and resize them.
        
        Args:
            env: The Gymnasium environment.
            width: Target width.
            height: Target height.
        """
        super().__init__(env)
        self.width = width
        self.height = height
        
        # New observation space: grayscale (1 channel) of width x height
        self.observation_space = Box(
            low=0, 
            high=255, 
            shape=(self.height, self.width), 
            dtype=np.uint8
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        """
        Convert RGB image to Grayscale and resize to 84x84.
        
        Args:
            obs: RGB image from Atari environment.
            
        Returns:
            Grayscale, resized image of shape (84, 84) and type uint8.
        """
        # Convert RGB to Grayscale
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        
        # Resize to 84x84
        resized = cv2.resize(
            gray, 
            (self.width, self.height), 
            interpolation=cv2.INTER_AREA
        )
        
        return resized.astype(np.uint8)


class FreewayFrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, num_stack: int = 4):
        """
        Stack num_stack consecutive frames to represent a single state.
        
        Args:
            env: The Gymnasium environment.
            num_stack: Number of frames to stack.
        """
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)
        
        # Original observation space height & width
        low = env.observation_space.low
        high = env.observation_space.high
        dtype = env.observation_space.dtype
        
        # Stacked shape: (num_stack, Height, Width)
        stacked_shape = (num_stack,) + env.observation_space.shape
        self.observation_space = Box(
            low=np.min(low), 
            high=np.max(high), 
            shape=stacked_shape, 
            dtype=dtype
        )

    def reset(self, **kwargs):
        """
        Reset the environment, fill the deque with the initial frame, and return the stack.
        """
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        
        # Repeat the initial frame num_stack times
        for _ in range(self.num_stack):
            self.frames.append(obs)
            
        return self._get_ob(), info

    def step(self, action):
        """
        Step the environment, append the new frame to the stack, and return.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_ob(), reward, terminated, truncated, info

    def _get_ob(self) -> np.ndarray:
        """
        Convert the deque of frames to a numpy array.
        
        Returns:
            Numpy array of shape (num_stack, Height, Width).
        """
        assert len(self.frames) == self.num_stack
        return np.array(self.frames, dtype=self.observation_space.dtype)
