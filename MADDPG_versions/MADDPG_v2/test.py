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
    parser = argparse.ArgumentParser(description='测试MADDPG模型在LMAPF问题上的表现')
    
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
    
    # 模型参数
    parser.add_argument('--model_path', type=str, default='final', 
                        help='模型路径后缀，如final, phase_1, episode_100等')
    parser.add_argument('--model_dir', type=str, default=DIR_CONFIG['model_dir'], 
                        help='模型目录')
    parser.add_argument('--render', action='store_true', default=True, 
                        help='是否渲染环境')
    parser.add_argument('--save_render', action='store_true', default=False, 
                        help='是否保存渲染图像')
    parser.add_argument('--num_episodes', type=int, default=5, 
                        help='测试回合数')
    parser.add_argument('--seed', type=int, default=TRAIN_CONFIG['seed'], 
                        help='随机种子')
    parser.add_argument('--gpu', action='store_true', default=torch.cuda.is_available(), 
                        help='是否使用GPU')
    parser.add_argument('--results_dir', type=str, default=DIR_CONFIG['results_dir'] + '/test', 
                        help='结果保存目录')
    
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
    
    # 创建MADDPG
    maddpg = MADDPG(
        env=env,
        num_agents=num_agents,
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dims=AGENT_CONFIG['hidden_dims'],
        actor_lr=AGENT_CONFIG['actor_lr'],
        critic_lr=AGENT_CONFIG['critic_lr'],
        gamma=AGENT_CONFIG['gamma'],
        tau=AGENT_CONFIG['tau'],
        batch_size=TRAIN_CONFIG['batch_size'],
        buffer_size=TRAIN_CONFIG['buffer_size'],
        use_prioritized_replay=TRAIN_CONFIG['use_prioritized_replay'],
        device=device,
        log_dir=DIR_CONFIG['log_dir'],
        model_dir=args.model_dir,
        results_dir=args.results_dir
    )
    
    # 加载模型
    print(f"加载模型: {args.model_path}")
    maddpg.load_models(args.model_path)
    
    # 创建结果目录
    if args.save_render:
        os.makedirs(args.results_dir, exist_ok=True)
        render_path = os.path.join(args.results_dir, f"test_{args.model_path}")
    else:
        render_path = None
    
    # 测试模型
    print(f"开始测试 ({args.num_episodes} 回合)...")
    results = maddpg.evaluate(
        num_episodes=args.num_episodes,
        render=args.render,
        save_render_path=render_path
    )
    
    # 打印测试结果
    print("\n测试结果:")
    print(f"- 平均奖励: {results['reward']:.2f}")
    print(f"- 平均成功率: {results['success_rate']:.2f}")
    print(f"- 平均步数: {results['steps']:.1f}")
    print(f"- 平均碰撞: {results['collisions']:.1f}")


if __name__ == "__main__":
    main() 