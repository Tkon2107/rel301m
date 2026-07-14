import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend, perfect for headless training
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any

class RLTraceLogger:
    def __init__(self, log_dir: str):
        """
        Logger for recording reinforcement learning training metrics.
        
        Args:
            log_dir: Path to logging directory.
        """
        self.log_dir = log_dir
        self.csv_path = os.path.join(log_dir, "metrics.csv")
        self.plots_dir = os.path.join(log_dir, "plots")
        
        os.makedirs(self.plots_dir, exist_ok=True)
        
        # Initialize TensorBoard SummaryWriter
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Keep track of metrics in memory to write to CSV
        self.metrics_history = []

    def log_step(self, step: int, metrics: Dict[str, Any]) -> None:
        """
        Log metrics at a specific environment step.
        
        Args:
            step: Current environment step.
            metrics: Dictionary of metric name -> value.
        """
        # Log to TensorBoard
        for name, val in metrics.items():
            if val is not None:
                self.writer.add_scalar(name, val, step)
                
        # Append to CSV history
        row = {"step": step}
        row.update(metrics)
        self.metrics_history.append(row)
        
        # Periodically write to CSV to avoid losing data
        if len(self.metrics_history) % 100 == 0:
            self.write_csv()

    def write_csv(self) -> None:
        """Write all logged metrics in memory to the CSV file."""
        if not self.metrics_history:
            return
        df = pd.DataFrame(self.metrics_history)
        df.to_csv(self.csv_path, index=False)

    def close(self) -> None:
        """Close resources and save final logs."""
        self.write_csv()
        self.writer.close()
        self.plot_metrics()

    def plot_metrics(self) -> None:
        """Generate and save training progress plots from the logged CSV metrics."""
        self.write_csv()
        if not os.path.exists(self.csv_path):
            return
            
        try:
            df = pd.read_csv(self.csv_path)
            if df.empty:
                return
                
            # Helper to plot a specific column
            def save_plot(x_col: str, y_col: str, title: str, filename: str, color: str = 'b', smooth: bool = False):
                if y_col not in df.columns:
                    return
                # Filter out rows where y_col is NaN
                plot_df = df[[x_col, y_col]].dropna()
                if plot_df.empty:
                    return
                
                plt.figure(figsize=(10, 5))
                plt.plot(plot_df[x_col], plot_df[y_col], alpha=0.3 if smooth else 1.0, color=color)
                
                if smooth and len(plot_df) >= 10:
                    # Apply moving average smoothing
                    smoothed = plot_df[y_col].rolling(window=min(50, len(plot_df)//5), min_periods=1).mean()
                    plt.plot(plot_df[x_col], smoothed, label="Smoothed", color=color, linewidth=2)
                    plt.legend()
                    
                plt.title(title)
                plt.xlabel(x_col.capitalize())
                plt.ylabel(y_col.replace('_', ' ').capitalize())
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, filename))
                plt.close()

            # Plot rewards
            save_plot("step", "episode_reward", "Episode Reward over Steps", "reward_vs_steps.png", color='g', smooth=True)
            save_plot("step", "moving_average_reward", "Moving Average Reward over Steps", "moving_avg_reward.png", color='forestgreen')
            
            # Plot loss
            save_plot("step", "loss", "Training Loss over Steps", "loss_vs_steps.png", color='r', smooth=True)
            
            # Plot Q-values
            save_plot("step", "mean_q_value", "Mean Q-value over Steps", "mean_q_vs_steps.png", color='purple', smooth=True)
            
            # Plot Epsilon
            save_plot("step", "epsilon", "Epsilon Exploration Decay", "epsilon_decay.png", color='orange')
            
            # Plot Evaluation Reward
            save_plot("step", "evaluation_mean_reward", "Evaluation Mean Reward over Steps", "eval_reward.png", color='darkblue')

        except Exception as e:
            print(f"Warning: Failed to generate plots: {e}")
