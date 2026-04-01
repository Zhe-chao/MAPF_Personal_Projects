import argparse
import numpy as np
import torch
import os
import random
import time
from datetime import datetime
import wandb

from env.mapf_env import LifelongMAPFEnv
from env.env_wrappers import MultiAgentEnvWrapper
from algorithms.maddpg import MADDPG, CurriculumMADDPG

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser("MADDPG for Lifelong MAPF")
    
    # 环境参数
    parser.add_argument("--map_size", type=int, default=20, help="Size of the map")
    parser.add_argument("--num_agents", type=int, default=10, help="Number of agents")
    parser.add_argument("--obstacle_density", type=float, default=0.3, help="Density of obstacles")
    parser.add_argument("--sensor_range", type=int, default=5, help="Sensor range of agents")
    parser.add_argument("--max_episode_steps", type=int, default=500, help="Maximum steps per episode")
    parser.add_argument("--difficulty_level", type=int, default=1, help="Initial difficulty level (1-5)")
    
    # 训练参数
    parser.add_argument("--train_episodes", type=int, default=10000, help="Number of training episodes")
    parser.add_argument("--batch_size", type=int, default=1024, help="Batch size for training")
    parser.add_argument("--buffer_size", type=int, default=1000000, help="Replay buffer size")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--tau", type=float, default=0.01, help="Soft update parameter")
    parser.add_argument("--actor_lr", type=float, default=1e-4, help="Actor learning rate")
    parser.add_argument("--critic_lr", type=float, default=1e-3, help="Critic learning rate")
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[256, 256], help="Hidden dims for networks")
    
    # 特性开关
    parser.add_argument("--use_priority", action="store_true", default=True, help="Use prioritized replay")
    parser.add_argument("--use_attention", action="store_true", default=True, help="Use attention mechanism")
    parser.add_argument("--use_hierarchical", action="store_true", default=True, help="Use hierarchical decision making")
    
    # 课程学习参数
    parser.add_argument("--use_curriculum", action="store_true", default=False, help="Use curriculum learning")
    parser.add_argument("--min_difficulty", type=float, default=1, help="Minimum difficulty level")
    parser.add_argument("--max_difficulty", type=float, default=5, help="Maximum difficulty level")
    parser.add_argument("--difficulty_step", type=float, default=0.2, help="Difficulty increment step")
    parser.add_argument("--difficulty_threshold", type=float, default=0.7, help="Performance threshold to increase difficulty")
    parser.add_argument("--episodes_per_level", type=int, default=2000, help="Episodes per difficulty level")
    
    # 其他参数
    parser.add_argument("--eval_interval", type=int, default=100, help="Interval between evaluations")
    parser.add_argument("--save_interval", type=int, default=1000, help="Interval between model saves")
    parser.add_argument("--use_wandb", action="store_true", default=False, help="Use Weights & Biases for logging")
    parser.add_argument("--use_gpu", action="store_true", default=True, help="Use GPU if available")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--models_dir", type=str, default="./models", help="Directory to save models")
    parser.add_argument("--logs_dir", type=str, default="./logs", help="Directory to save logs")
    parser.add_argument("--run_name", type=str, default=None, help="Name for the run")
    
    return parser.parse_args()

def set_seed(seed):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def setup_wandb(args):
    """设置Weights & Biases"""
    run_name = args.run_name or f"MADDPG_MAPF_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    config = {
        # 环境参数
        "map_size": args.map_size,
        "num_agents": args.num_agents,
        "obstacle_density": args.obstacle_density,
        "sensor_range": args.sensor_range,
        "max_episode_steps": args.max_episode_steps,
        "difficulty_level": args.difficulty_level,
        
        # 训练参数
        "train_episodes": args.train_episodes,
        "batch_size": args.batch_size,
        "buffer_size": args.buffer_size,
        "gamma": args.gamma,
        "tau": args.tau,
        "actor_lr": args.actor_lr,
        "critic_lr": args.critic_lr,
        "hidden_dims": args.hidden_dims,
        
        # 特性开关
        "use_priority": args.use_priority,
        "use_attention": args.use_attention,
        "use_hierarchical": args.use_hierarchical,
        
        # 课程学习参数
        "use_curriculum": args.use_curriculum,
        "min_difficulty": args.min_difficulty,
        "max_difficulty": args.max_difficulty,
        "difficulty_step": args.difficulty_step,
        "difficulty_threshold": args.difficulty_threshold,
        "episodes_per_level": args.episodes_per_level,
    }
    
    wandb.init(project="lifelong-mapf", name=run_name, config=config)

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建日志和模型目录
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_gpu else "cpu")
    print(f"Using device: {device}")
    
    # 设置Weights & Biases
    if args.use_wandb:
        setup_wandb(args)
    
    # 创建环境
    env = LifelongMAPFEnv(
        map_size=args.map_size,
        num_agents=args.num_agents,
        obstacle_density=args.obstacle_density,
        sensor_range=args.sensor_range,
        max_episode_steps=args.max_episode_steps,
        difficulty_level=args.difficulty_level
    )
    
    # 包装环境
    env = MultiAgentEnvWrapper(env)
    
    # 获取环境信息
    env_info = env.get_env_info()
    print(f"Environment info: {env_info}")
    
    # 创建MADDPG智能体
    if args.use_curriculum:
        agent = CurriculumMADDPG(
            env_info=env_info,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            gamma=args.gamma,
            tau=args.tau,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            use_priority=args.use_priority,
            use_attention=args.use_attention,
            use_hierarchical=args.use_hierarchical,
            hidden_dims=args.hidden_dims,
            device=device,
            models_dir=args.models_dir,
            min_difficulty=args.min_difficulty,
            max_difficulty=args.max_difficulty,
            difficulty_step=args.difficulty_step,
            difficulty_threshold=args.difficulty_threshold,
            eval_episodes=5
        )
    else:
        agent = MADDPG(
            env_info=env_info,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            gamma=args.gamma,
            tau=args.tau,
            batch_size=args.batch_size,
            buffer_size=args.buffer_size,
            use_priority=args.use_priority,
            use_attention=args.use_attention,
            use_hierarchical=args.use_hierarchical,
            hidden_dims=args.hidden_dims,
            device=device,
            models_dir=args.models_dir
        )
    
    # 训练智能体
    start_time = time.time()
    
    if args.use_curriculum:
        print("\n=== Starting curriculum training ===")
        train_info = agent.train_curriculum(
            env=env,
            n_episodes_per_level=args.episodes_per_level,
            max_steps=args.max_episode_steps,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval
        )
    else:
        print("\n=== Starting standard training ===")
        train_info = agent.train(
            env=env,
            n_episodes=args.train_episodes,
            max_steps=args.max_episode_steps,
            eval_interval=args.eval_interval,
            save_interval=args.save_interval
        )
    
    end_time = time.time()
    training_time = end_time - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")
    
    # 最终评估
    print("\n=== Final evaluation ===")
    eval_reward = agent.evaluate(env, n_episodes=10)
    print(f"Final evaluation reward: {eval_reward:.2f}")
    
    # 保存训练信息
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"run_{timestamp}"
    
    if args.use_wandb:
        wandb.finish()
    
    # 关闭环境
    env.close()
    
    print("\n=== Training completed successfully! ===")

if __name__ == "__main__":
    main() 