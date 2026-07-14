import argparse
import os
from freeway_rl.utilities.paths import PROJECT_ROOT

def parse_args():
    parser = argparse.ArgumentParser(description="Dueling Double DQN (D3QN) for Atari Freeway-v5")

    # General configuration
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use for training (cuda or cpu)")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow training on CPU if CUDA is not available")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    
    # Environment configuration
    parser.add_argument("--env-id", type=str, default="ALE/Freeway-v5", help="Gymnasium Atari environment ID")
    parser.add_argument("--frame-stack", type=int, default=4, help="Number of frames to stack as state input")
    parser.add_argument("--frame-size", type=int, default=84, help="Target height and width of resized frames")
    
    # DQN Agent / Algorithm hyperparameters
    parser.add_argument("--learning-rate", type=float, default=0.0001, help="Optimizer learning rate (alpha)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor (gamma)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--buffer-size", type=int, default=500000, help="Maximum capacity of Experience Replay Buffer")
    parser.add_argument("--learning-starts", type=int, default=50000, help="Steps to collect transitions before starting updates")
    parser.add_argument("--train-frequency", type=int, default=4, help="Update network every train-frequency environment steps")
    parser.add_argument("--gradient-steps", type=int, default=1, help="Number of gradient steps to perform per update")
    parser.add_argument("--target-update-interval", type=int, default=10000, help="Sync target network every N steps")
    parser.add_argument("--max-grad-norm", type=float, default=10.0, help="Maximum gradient norm for gradient clipping")
    
    # Exploration parameters
    parser.add_argument("--initial-epsilon", type=float, default=1.0, help="Initial exploration rate (epsilon)")
    parser.add_argument("--final-epsilon", type=float, default=0.01, help="Final exploration rate (epsilon)")
    parser.add_argument("--exploration-fraction", type=float, default=0.20, help="Fraction of total timesteps to decay epsilon")

    # Training schedule
    parser.add_argument("--total-timesteps", type=int, default=5000000, help="Total environment steps to run training")
    parser.add_argument("--evaluation-frequency", type=int, default=100000, help="Evaluate the agent every N steps")
    parser.add_argument("--checkpoint-frequency", type=int, default=250000, help="Save a checkpoint every N steps")
    parser.add_argument("--evaluation-episodes", type=int, default=20, help="Number of episodes to run during evaluation")

    # Paths
    parser.add_argument("--model-dir", type=str, default=str(PROJECT_ROOT / "models"), help="Directory to save the best model")
    parser.add_argument("--log-dir", type=str, default=str(PROJECT_ROOT / "logs"), help="Directory to save TensorBoard logs and CSV logs")
    parser.add_argument("--checkpoint-dir", type=str, default=str(PROJECT_ROOT / "checkpoints"), help="Directory to save training checkpoints")
    parser.add_argument("--video-dir", type=str, default=str(PROJECT_ROOT / "videos"), help="Directory to save recorded videos")

    # Features
    parser.add_argument("--clip-rewards", action="store_true", help="Clip rewards to -1, 0, 1 during training")
    parser.add_argument("--amp", action="store_true", help="Use Automatic Mixed Precision (AMP) for training")

    # For evaluation and recording scripts
    parser.add_argument("--model-path", type=str, default=None, help="Path to loaded model for evaluation or recording")
    parser.add_argument("--eval-episodes", type=int, default=30, help="Number of evaluation episodes in evaluate.py")
    parser.add_argument("--record-episodes", type=int, default=5, help="Number of episodes to record in record.py")

    args = parser.parse_args()

    # Create directories if they do not exist
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.video_dir, exist_ok=True)
    os.makedirs(os.path.join(args.log_dir, "plots"), exist_ok=True)

    return args
