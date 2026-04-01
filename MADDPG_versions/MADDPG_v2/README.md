# MADDPG for LMAPF

本项目实现了使用多智能体深度确定性策略梯度算法（MADDPG）解决大规模多智能体路径规划（LMAPF）问题。

## 项目结构

```
.
├── src/                  # 源代码目录
│   ├── env/              # 环境模块
│   ├── maddpg/           # MADDPG算法主模块
│   ├── models/           # 神经网络模型定义
│   ├── utils/            # 工具函数和类
│   └── configs/          # 配置文件
├── logs/                 # 日志目录
├── models/               # 保存的模型目录
├── results/              # 结果和图表目录
├── train.py              # 训练脚本
└── test.py               # 测试脚本
```

## 特性

- 实现了MADDPG算法（多智能体深度确定性策略梯度）
- 支持优先级经验回放
- 支持注意力机制
- 支持课程学习
- 可视化训练过程
- 全面的评估指标

## 环境要求

- Python 3.6+
- PyTorch 1.7+
- NumPy
- Matplotlib

## 使用方法

### 训练模型

```bash
python train.py --num_agents 8 --grid_size 15 --num_episodes 5000 --curriculum
```

### 测试模型

```bash
python test.py --model_path final --num_episodes 10 --render
```

### 主要参数

- `--num_agents`：智能体数量
- `--grid_size`：网格大小
- `--obstacle_density`：障碍物密度
- `--curriculum`：是否使用课程学习
- `--prioritized_replay`：是否使用优先级回放
- `--num_episodes`：训练回合数

更多参数请查看`train.py`和`test.py`中的参数定义。

## 训练结果可视化

训练过程中会记录以下指标：

- 平均奖励
- 成功率
- 平均步数
- 碰撞次数

这些指标将被保存和可视化在`results/plots/`目录下。 