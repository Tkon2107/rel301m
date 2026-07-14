class LinearSchedule:
    def __init__(self, initial_value: float, final_value: float, decay_steps: int):
        """
        Linear schedule that interpolates between initial_value and final_value.
        
        Args:
            initial_value: The starting value.
            final_value: The ending value.
            decay_steps: The number of steps to transition.
        """
        self.initial_value = initial_value
        self.final_value = final_value
        self.decay_steps = decay_steps

    def value(self, step: int) -> float:
        """
        Get the schedule value for a given step.
        
        Args:
            step: The current timestep.
            
        Returns:
            The interpolated value (e.g., epsilon).
        """
        if self.decay_steps <= 0:
            return self.final_value
            
        fraction = min(float(step) / float(self.decay_steps), 1.0)
        return self.initial_value + fraction * (self.final_value - self.initial_value)
