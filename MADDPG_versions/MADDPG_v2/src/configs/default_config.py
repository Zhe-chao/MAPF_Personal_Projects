"""
MADDPG默认配置文件
包含环境和训练的所有默认参数
"""

import torch

# 环境配置
ENV_CONFIG = {
    'grid_size': 15,                 # 网格大小
    'num_agents': 8,                 # 智能体数量
    'max_steps': 100,                # 每个episode的最大步数
    'obstacle_density': 0.2,         # 障碍物密度
    'sensing_range': 3,              # 智能体的感知范围
}

# 智能体和网络配置
AGENT_CONFIG = {
    'hidden_dims': (400, 300),       # 隐藏层维度
    'actor_lr': 1e-4,                # Actor学习率
    'critic_lr': 1e-3,               # Critic学习率
    'gamma': 0.99,                   # 折扣因子
    'tau': 0.01,                     # 软更新系数
    'use_attention': False,          # 是否使用注意力机制
}

# 训练配置
TRAIN_CONFIG = {
    'num_episodes': 5000,            # 训练回合数
    'max_steps_per_episode': 100,    # 每回合最大步数
    'batch_size': 128,               # 批量大小
    'buffer_size': 100000,           # 回放缓冲区大小
    'use_prioritized_replay': True,  # 是否使用优先级回放
    'prioritized_replay_alpha': 0.6, # 优先级指数
    'prioritized_replay_beta': 0.4,  # 重要性采样指数
    'print_interval': 10,            # 打印间隔
    'save_interval': 500,            # 保存间隔
    'eval_interval': 100,            # 评估间隔
    'curriculum_learning': True,     # 是否使用课程学习
    'curriculum_phases': 3,          # 课程学习的阶段数
    'seed': 42,                      # 随机种子
    'device': torch.device("cuda" if torch.cuda.is_available() else "cpu"),  # 计算设备
}

# 目录配置
DIR_CONFIG = {
    'log_dir': 'logs/training',      # 日志目录
    'model_dir': 'models',           # 模型保存目录
    'results_dir': 'results/plots',  # 结果图表保存目录
} 