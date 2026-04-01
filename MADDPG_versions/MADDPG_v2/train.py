import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt

# 将项目根目录添加到系统路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.env.lmapf_env import LMAPFEnv
from src.maddpg.maddpg import MADDPG
from src.configs.default_config import ENV_CONFIG, AGENT_CONFIG, TRAIN_CONFIG, DIR_CONFIG


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='MADDPG for LMAPF')
    
    # 环境参数
    parser.add_argument('--grid_size', type=int, default=ENV_CONFIG['grid_size'], 
                        help='网格大小')
    parser.add_argument('--num_agents', type=int, default=ENV_CONFIG['num_agents'], 
                        help='智能体数量')
    parser.add_argument('--max_steps', type=int, default=ENV_CONFIG['max_steps'], 
                        help='每个episode的最大步数')
    parser.add_argument('--obstacle_density', type=float, default=ENV_CONFIG['obstacle_density'], 
                        help='障碍物密度')
    parser.add_argument('--sensing_range', type=int, default=ENV_CONFIG['sensing_range'], 
                        help='智能体的感知范围')
    
    # 训练参数
    parser.add_argument('--num_episodes', type=int, default=TRAIN_CONFIG['num_episodes'], 
                        help='训练回合数')
    parser.add_argument('--batch_size', type=int, default=TRAIN_CONFIG['batch_size'], 
                        help='批量大小')
    parser.add_argument('--buffer_size', type=int, default=TRAIN_CONFIG['buffer_size'], 
                        help='回放缓冲区大小')
    parser.add_argument('--prioritized_replay', action='store_true', 
                        default=TRAIN_CONFIG['use_prioritized_replay'], 
                        help='是否使用优先级回放')
    parser.add_argument('--curriculum', action='store_true', 
                        default=TRAIN_CONFIG['curriculum_learning'], 
                        help='是否使用课程学习')
    parser.add_argument('--no_curriculum', action='store_false', dest='curriculum', 
                        help='禁用课程学习')
    parser.add_argument('--curriculum_phases', type=int, 
                        default=TRAIN_CONFIG['curriculum_phases'], 
                        help='课程学习的阶段数')
    parser.add_argument('--seed', type=int, default=TRAIN_CONFIG['seed'], 
                        help='随机种子')
    parser.add_argument('--gpu', action='store_true', default=torch.cuda.is_available(), 
                        help='是否使用GPU')
    parser.add_argument('--eval_interval', type=int, default=TRAIN_CONFIG['eval_interval'], 
                        help='评估间隔')
    
    # 智能体参数
    parser.add_argument('--actor_lr', type=float, default=AGENT_CONFIG['actor_lr'], 
                        help='Actor网络学习率')
    parser.add_argument('--critic_lr', type=float, default=AGENT_CONFIG['critic_lr'], 
                        help='Critic网络学习率')
    parser.add_argument('--gamma', type=float, default=AGENT_CONFIG['gamma'], 
                        help='折扣因子')
    parser.add_argument('--tau', type=float, default=AGENT_CONFIG['tau'], 
                        help='软更新系数')
    parser.add_argument('--attention', action='store_true', 
                        default=AGENT_CONFIG['use_attention'], 
                        help='是否使用注意力机制')
    
    # 输出参数
    parser.add_argument('--log_dir', type=str, default=DIR_CONFIG['log_dir'], 
                        help='日志目录')
    parser.add_argument('--model_dir', type=str, default=DIR_CONFIG['model_dir'], 
                        help='模型保存目录')
    parser.add_argument('--results_dir', type=str, default=DIR_CONFIG['results_dir'], 
                        help='结果图表保存目录')
    
    return parser.parse_args()


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 设置计算设备
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 创建环境
    env = LMAPFEnv(
        grid_size=args.grid_size,
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        obstacle_density=args.obstacle_density,
        sensing_range=args.sensing_range
    )
    
    # 获取环境信息
    num_agents = env.num_agents
    state_dim = env.state_dim
    action_dim = env.action_space
    
    print("环境信息:")
    print(f"- 网格大小: {args.grid_size}x{args.grid_size}")
    print(f"- 智能体数量: {num_agents}")
    print(f"- 状态维度: {state_dim}")
    print(f"- 动作维度: {action_dim}")
    print(f"- 最大步数: {args.max_steps}")
    print(f"- 障碍物密度: {args.obstacle_density}")
    print(f"- 感知范围: {args.sensing_range}")
    
    # 创建MADDPG训练器
    maddpg = MADDPG(
        env=env,
        num_agents=num_agents,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=AGENT_CONFIG['hidden_dims'],
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        gamma=args.gamma,
        tau=args.tau,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        use_prioritized_replay=args.prioritized_replay,
        prioritized_replay_alpha=TRAIN_CONFIG['prioritized_replay_alpha'],
        prioritized_replay_beta=TRAIN_CONFIG['prioritized_replay_beta'],
        device=device,
        log_dir=args.log_dir,
        model_dir=args.model_dir,
        results_dir=args.results_dir
    )
    
    # 训练模型
    maddpg.train(
        num_episodes=args.num_episodes,
        max_steps_per_episode=args.max_steps,
        print_interval=TRAIN_CONFIG['print_interval'],
        save_interval=TRAIN_CONFIG['save_interval'],
        eval_interval=args.eval_interval,
        curriculum_learning=args.curriculum,
        curriculum_phases=args.curriculum_phases,
        seed=args.seed
    )
    
    # 最终评估
    print("\n开始最终评估...")
    maddpg.evaluate(10, render=True, save_render_path=os.path.join(args.results_dir, 'final_eval'))
    
    print("\n训练完成!")
    print(f"模型已保存至: {args.model_dir}")
    print(f"训练结果图表已保存至: {args.results_dir}")


if __name__ == "__main__":
    main() 