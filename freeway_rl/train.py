import os
import sys

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

import time
import traceback
import numpy as np
import torch
from collections import deque

# Add the parent directory of freeway_rl to sys.path to enable absolute imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
from freeway_rl.config import parse_args
from freeway_rl.environments import make_freeway_env
from freeway_rl.agents import DQNAgent, ReplayBuffer
from freeway_rl.utilities.seed import set_seed
from freeway_rl.utilities.schedules import LinearSchedule
from freeway_rl.utilities.logger import RLTraceLogger
from freeway_rl.utilities.paths import resolve_checkpoint_path

def run_hardware_diagnostics(device_str: str, allow_cpu: bool) -> torch.device:
    """
    Perform hardware checks. Print PyTorch, CUDA details.
    Raise error and exit if CUDA is not available or not functioning,
    and CPU is not explicitly allowed.
    """
    print("=" * 60)
    print("CHẨN ĐOÁN HỆ THỐNG TRƯỚC KHI HUẤN LUYỆN")
    print("=" * 60)
    print(f"Phiên bản PyTorch: {torch.__version__}")
    cuda_ver = torch.version.cuda
    print(f"Phiên bản CUDA PyTorch: {cuda_ver if cuda_ver else 'N/A'}")
    cuda_available = torch.cuda.is_available()
    print(f"CUDA khả dụng: {cuda_available}")
    
    cuda_functional = False
    
    if cuda_available:
        gpu_id = torch.cuda.current_device()
        gpu_name = torch.cuda.get_device_name(gpu_id)
        total_mem = torch.cuda.get_device_properties(gpu_id).total_memory / (1024 ** 3)
        compute_cap = torch.cuda.get_device_capability(gpu_id)
        print(f"Tên GPU: {gpu_name}")
        print(f"Compute Capability: {compute_cap[0]}.{compute_cap[1]}")
        print(f"VRAM: {total_mem:.2f} GB")
        
        # Test physical tensor calculation on GPU to detect sm_120 Blackwell incompatibility
        try:
            test_device = torch.device("cuda")
            a = torch.randn(10, 10, device=test_device)
            b = torch.randn(10, 10, device=test_device)
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
            cuda_functional = True
            print("Chạy thử phép tính trên GPU: THÀNH CÔNG")
        except Exception as e:
            print(f"\n[CẢNH BÁO] Phát hiện lỗi khi chạy tính toán trên GPU: {e}")
            print("Nguyên nhân có thể do card đồ họa mới (như RTX 50-series Blackwell sm_120) chưa được hỗ trợ hoàn toàn bởi phiên bản PyTorch pre-built hiện tại.")
            cuda_functional = False
            
    if device_str == "cuda":
        if not cuda_available or not cuda_functional:
            if not allow_cpu:
                print("\n[LỖI] CUDA không hoạt động hoặc không tương thích thực tế!")
                print("Chương trình dừng lại vì thiết bị yêu cầu là 'cuda' nhưng GPU không thể thực hiện tính toán.")
                print("Đảm bảo bạn cài đúng driver NVIDIA và phiên bản PyTorch tương thích với GPU mới này.")
                print("Để khắc phục tạm thời và chạy bằng CPU, hãy thêm tham số: --allow-cpu")
                print("=" * 60)
                sys.exit(1)
            else:
                print("\n[CẢNH BÁO] Chuyển sang chạy bằng CPU do CUDA không hoạt động thực tế.")
                device = torch.device("cpu")
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    print(f"Thiết bị huấn luyện được chọn: {device}")
    print("=" * 60)
    return device

def evaluate_agent(agent: DQNAgent, env: gym.Env, num_episodes: int, device: torch.device) -> tuple:
    """
    Run evaluation on a separate environment. Epsilon is fixed to a low value (0.001).
    Returns (mean_reward, std_reward).
    """
    scores = []
    epsilon = 0.001  # Fixed low epsilon for evaluation
    
    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        
        while not done:
            action = agent.select_action(obs, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            
        scores.append(total_reward)
        
    return float(np.mean(scores)), float(np.std(scores))

def train() -> None:
    # 1. Parse arguments and configuration
    args = parse_args()
    
    # 2. Check and assign hardware
    device = run_hardware_diagnostics(args.device, args.allow_cpu)
    
    # 3. Set seeds
    set_seed(args.seed)
    
    # 4. Create Environments (separate environments for training and evaluation)
    print("Khởi tạo môi trường...")
    train_env = make_freeway_env(env_id=args.env_id)
    eval_env = make_freeway_env(env_id=args.env_id)
    
    # Seed environments
    set_seed(args.seed, train_env)
    set_seed(args.seed + 1000, eval_env)
    
    # 5. Initialize Agent, Buffer, Schedule, Logger
    input_shape = train_env.observation_space.shape
    num_actions = train_env.action_space.n
    
    print(f"State Input Shape: {input_shape}")
    print(f"Số lượng hành động: {num_actions}")
    
    agent = DQNAgent(
        input_shape=input_shape,
        num_actions=num_actions,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        target_update_interval=args.target_update_interval,
        max_grad_norm=args.max_grad_norm,
        device=device,
        amp=args.amp
    )
    
    replay_buffer = ReplayBuffer(capacity=args.buffer_size, input_shape=input_shape)
    
    # Epsilon decay schedule (exploration fraction of total timesteps)
    decay_steps = int(args.exploration_fraction * args.total_timesteps)
    epsilon_schedule = LinearSchedule(
        initial_value=args.initial_epsilon,
        final_value=args.final_epsilon,
        decay_steps=decay_steps
    )
    
    logger = RLTraceLogger(log_dir=args.log_dir)
    
    # Training state variables
    global_step = 0
    episode_number = 0
    best_eval_score = -9999.0
    

    # Resume checkpoint if requested
    if args.resume:
        try:
            resolved_chk_path = resolve_checkpoint_path(args.resume)
            print(f"Đường dẫn checkpoint đầu vào: {args.resume}")
            print(f"Đã tìm thấy checkpoint tại: {resolved_chk_path}")
            meta = agent.load(str(resolved_chk_path))
            global_step = meta["global_step"]
            episode_number = meta["episode_number"]
            best_eval_score = meta["best_evaluation_score"]
            print(f"-> Khôi phục tại: Step={global_step}, Episode={episode_number}, Best Eval Score={best_eval_score:.2f}")
        except FileNotFoundError as e:
            print(f"[CẢNH BÁO] {e}")
            print("Bắt đầu huấn luyện mới hoàn toàn.")
            
    # Metrics tracking in memory
    episode_rewards_window = deque(maxlen=100)
    
    # Reset train environment
    obs, info = train_env.reset()
    episode_reward = 0.0
    episode_length = 0
    start_time = time.time()
    
    last_loss = None
    last_grad_norm = None
    last_mean_q = None
    last_max_q = None
    last_mean_target = None
    
    print("\nBắt đầu huấn luyện...")
    try:
        while global_step < args.total_timesteps:
            # 1. Select action using epsilon-greedy
            epsilon = epsilon_schedule.value(global_step)
            action = agent.select_action(obs, epsilon)
            
            # 2. Interact with environment
            next_obs, reward, terminated, truncated, info = train_env.step(action)
            global_step += 1
            episode_length += 1
            
            # Freeway reward shaping is not allowed. We use raw rewards.
            # Clip rewards during training ONLY if option is enabled
            clipped_reward = np.clip(reward, -1.0, 1.0) if args.clip_rewards else reward
            
            # 3. Save transition
            replay_buffer.add(obs, action, clipped_reward, next_obs, terminated, truncated)
            obs = next_obs
            episode_reward += reward
            
            # 4. Perform training step
            if global_step >= args.learning_starts and global_step % args.train_frequency == 0:
                for _ in range(args.gradient_steps):
                    batch = replay_buffer.sample(args.batch_size, device)
                    try:
                        metrics = agent.train_step(batch)
                        last_loss = metrics["loss"]
                        last_grad_norm = metrics["grad_norm"]
                        last_mean_q = metrics["mean_q_value"]
                        last_max_q = metrics["maximum_q_value"]
                        last_mean_target = metrics["mean_target_value"]
                    except ValueError as e:
                        # Catch NaN/Inf exception
                        print(f"\n[LỖI NGHIÊM TRỌNG] {e}")
                        nan_path = os.path.join(args.checkpoint_dir, "nan_checkpoint.pt")
                        agent.save(nan_path, global_step, episode_number, epsilon, best_eval_score)
                        print(f"Đã lưu checkpoint chẩn đoán lỗi tại: {nan_path}")
                        traceback.print_exc()
                        sys.exit(1)
            
            # 5. Handle episode completion
            if terminated or truncated:
                episode_number += 1
                episode_rewards_window.append(episode_reward)
                moving_avg_reward = np.mean(episode_rewards_window)
                
                # Calculate FPS
                end_time = time.time()
                elapsed = end_time - start_time
                fps = episode_length / elapsed if elapsed > 0 else 0.0
                
                # Print progress
                print(
                    f"Ep {episode_number:4d} | "
                    f"Step {global_step:7d}/{args.total_timesteps:7d} | "
                    f"Reward {episode_reward:5.1f} | "
                    f"Avg100 {moving_avg_reward:5.2f} | "
                    f"Len {episode_length:4d} | "
                    f"Eps {epsilon:.3f} | "
                    f"Loss {last_loss if last_loss is not None else 0.0:.4f} | "
                    f"FPS {fps:.1f}"
                )
                
                # Log episode metrics
                logger.log_step(global_step, {
                    "episodes": episode_number,
                    "episode_reward": episode_reward,
                    "episode_length": episode_length,
                    "moving_average_reward": moving_avg_reward,
                    "epsilon": epsilon,
                    "loss": last_loss,
                    "mean_q_value": last_mean_q,
                    "maximum_q_value": last_max_q,
                    "mean_target_value": last_mean_target,
                    "learning_rate": args.learning_rate,
                    "frames_per_second": fps,
                    "replay_buffer_size": len(replay_buffer)
                })
                
                # Reset environment for next episode
                obs, info = train_env.reset()
                episode_reward = 0.0
                episode_length = 0
                start_time = time.time()
                
            # 6. Periodic Evaluation
            if global_step % args.evaluation_frequency == 0:
                print(f"\n--- ĐANG ĐÁNH GIÁ ĐỘC LẬP TẠI BƯỚC {global_step} ---")
                eval_mean, eval_std = evaluate_agent(agent, eval_env, args.evaluation_episodes, device)
                print(f"Evaluation: Mean Reward = {eval_mean:.2f} +/- {eval_std:.2f}")
                
                logger.log_step(global_step, {
                    "evaluation_mean_reward": eval_mean,
                    "evaluation_standard_deviation": eval_std
                })
                
                # Save best model
                if eval_mean >= best_eval_score:
                    best_eval_score = eval_mean
                    best_model_path = os.path.join(args.model_dir, "best_model.pt")
                    agent.save(best_model_path, global_step, episode_number, epsilon, best_eval_score)
                    print(f"-> Đã lưu BEST model mới với score={best_eval_score:.2f} tại: {best_model_path}")
                print("-" * 50 + "\n")
                
            # 7. Periodic Checkpoint
            if global_step % args.checkpoint_frequency == 0:
                chk_path = os.path.join(args.checkpoint_dir, f"checkpoint_{global_step}.pt")
                agent.save(chk_path, global_step, episode_number, epsilon, best_eval_score)
                # Keep latest pointer updated
                latest_path = os.path.join(args.checkpoint_dir, "latest.pt")
                agent.save(latest_path, global_step, episode_number, epsilon, best_eval_score)
                print(f"-> Đã lưu checkpoint định kỳ tại: {chk_path}")

    except KeyboardInterrupt:
        print("\n[THÔNG BÁO] Phát hiện ngắt từ bàn phím (Ctrl+C). Đang dừng huấn luyện an toàn...")
        latest_path = os.path.join(args.checkpoint_dir, "latest.pt")
        agent.save(latest_path, global_step, episode_number, epsilon_schedule.value(global_step), best_eval_score)
        print(f"-> Đã lưu checkpoint cuối tại: {latest_path}")
        
    finally:
        print("Đang dọn dẹp tài nguyên...")
        train_env.close()
        eval_env.close()
        logger.close()
        print("Huấn luyện hoàn tất!")

if __name__ == "__main__":
    train()
