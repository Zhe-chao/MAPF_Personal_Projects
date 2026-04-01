"""
默认配置文件，包含环境和算法的默认参数
"""

# 环境参数
ENV_CONFIG = {
    "map_size": 20,               # 地图大小
    "num_agents": 10,             # 智能体数量
    "obstacle_density": 0.3,      # 障碍物密度
    "sensor_range": 5,            # 感知范围
    "max_episode_steps": 500,     # 每轮最大步数
    "difficulty_level": 1,        # 初始难度级别
    "render_mode": None           # 渲染模式
}

# MADDPG算法参数
MADDPG_CONFIG = {
    "actor_lr": 1e-4,             # Actor学习率
    "critic_lr": 1e-3,            # Critic学习率
    "gamma": 0.99,                # 折扣因子
    "tau": 0.01,                  # 软更新参数
    "batch_size": 1024,           # 批次大小
    "buffer_size": 1_000_000,     # 经验回放缓冲区大小
    "use_priority": True,         # 是否使用优先经验回放
    "use_attention": True,        # 是否使用注意力机制
    "use_hierarchical": True,     # 是否使用层次化决策
    "hidden_dims": [256, 256],    # 隐藏层维度
    "exploration_noise": 0.1      # 探索噪声
}

# 课程学习参数
CURRICULUM_CONFIG = {
    "use_curriculum": False,      # 是否使用课程学习
    "min_difficulty": 1,          # 最小难度
    "max_difficulty": 5,          # 最大难度
    "difficulty_step": 0.2,       # 难度步长
    "difficulty_threshold": 0.7,  # 提高难度的性能阈值
    "episodes_per_level": 2000    # 每个难度级别的训练轮数
}

# 训练参数
TRAIN_CONFIG = {
    "train_episodes": 10000,      # 训练轮数
    "eval_interval": 100,         # 评估间隔
    "save_interval": 1000,        # 保存模型间隔
    "use_wandb": False,           # 是否使用W&B
    "use_tensorboard": True,      # 是否使用TensorBoard
    "models_dir": "./models",     # 模型保存目录
    "logs_dir": "./logs",         # 日志保存目录
    "seed": 42                    # 随机种子
}

# 评估参数
EVAL_CONFIG = {
    "episodes": 10,               # 评估轮数
    "render": True,               # 是否渲染
    "render_delay": 0.1,          # 渲染延迟
    "save_video": False,          # 是否保存视频
    "video_dir": "./videos"       # 视频保存目录
} 