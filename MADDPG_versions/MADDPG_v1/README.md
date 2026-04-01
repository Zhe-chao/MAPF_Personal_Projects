# MADDPG 终身多智能体寻路解决方案

基于强化学习MADDPG算法的终身多智能体寻路(Lifelong Multi-Agent Pathfinding)问题解决方案。该实现包含注意力机制、层次化决策和课程学习。

## 功能特点

- **终身多智能体寻路环境**：支持动态障碍物和任务，可调整难度级别
- **MADDPG算法实现**：包含标准MADDPG和增强版本
  - 注意力机制：促进智能体间的隐式通信和协作
  - 层次化决策：通过高层和低层策略提高决策效率
  - 优先经验回放：更有效地学习关键经验
- **课程学习**：逐步增加任务难度，提高训练效果
- **完整的训练和评估框架**：
  - 训练脚本支持标准训练和课程训练
  - 评估脚本支持性能测试和可视化
  - 日志和可视化工具便于分析训练过程

## 项目结构

```
├── algorithms/            # 算法实现
│   ├── __init__.py
│   └── maddpg.py          # MADDPG算法实现
├── buffer/                # 经验回放缓冲区
│   ├── __init__.py
│   └── priority_buffer.py # 优先经验回放缓冲区
├── configs/               # 配置文件
│   ├── __init__.py
│   └── default_config.py  # 默认配置
├── env/                   # 环境实现
│   ├── __init__.py
│   ├── mapf_env.py        # 终身多智能体寻路环境
│   └── env_wrappers.py    # 环境包装器
├── models/                # 神经网络模型
│   ├── __init__.py
│   └── networks.py        # Actor-Critic网络
├── utils/                 # 工具函数
│   ├── __init__.py
│   └── logger.py          # 日志工具
├── main.py                # 主入口脚本
├── train.py               # 训练脚本
├── evaluate.py            # 评估脚本
├── visualize.py           # 可视化脚本
├── run_example.sh         # 示例运行脚本
├── requirements.txt       # 依赖项
└── README.md              # 项目说明
```

## 安装指南

1. 克隆仓库：
```bash
git clone https://github.com/yourusername/maddpg-mapf.git
cd maddpg-mapf
```

2. 创建并激活虚拟环境（推荐）：
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

3. 安装依赖：
```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
# 使用默认配置训练
python main.py --mode train

# 指定实验名称和随机种子
python main.py --mode train --exp_name my_experiment --seed 42

# 禁用CUDA
python main.py --mode train --no_cuda
```

### 评估模型

```bash
# 评估模型性能
python main.py --mode evaluate --model_path ./models/my_experiment/model_10000.pt

# 指定模型轮数
python main.py --mode evaluate --model_path ./models/my_experiment/model_10000.pt --model_episode 10000
```

### 可视化训练结果

```bash
# 可视化单次训练
python main.py --mode visualize --log_dir ./logs/my_experiment

# 比较多个训练结果
python main.py --mode visualize --log_dir ./logs --compare

# 调整平滑窗口大小
python main.py --mode visualize --log_dir ./logs/my_experiment --smooth 100
```

### 示例运行

使用提供的示例脚本可以快速体验完整流程：
```bash
chmod +x run_example.sh  # 确保脚本可执行（仅Linux/Mac需要）
./run_example.sh
```

## 配置参数

可以通过修改`configs/default_config.py`来调整默认配置，主要配置包括：

- **ENV_CONFIG**：环境相关配置
- **MADDPG_CONFIG**：算法相关配置
- **CURRICULUM_CONFIG**：课程学习相关配置
- **TRAIN_CONFIG**：训练相关配置
- **EVAL_CONFIG**：评估相关配置

## 自定义

### 创建新环境
继承`LifelongMAPFEnv`并重写相关方法：
```python
from env.mapf_env import LifelongMAPFEnv

class MyCustomEnv(LifelongMAPFEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 自定义初始化
    
    def reset(self):
        # 自定义重置逻辑
        
    def step(self, actions):
        # 自定义步进逻辑
```

### 修改算法
自定义MADDPG算法或修改现有实现：
```python
from algorithms.maddpg import MADDPG

class MyMADDPG(MADDPG):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 自定义初始化
    
    def update(self, *args, **kwargs):
        # 自定义更新逻辑
```

## 引用

如果您在研究中使用了本项目，请引用：

```
@misc{maddpg-mapf,
  author = {Your Name},
  title = {MADDPG for Lifelong Multi-Agent Pathfinding},
  year = {2023},
  publisher = {GitHub},
  url = {https://github.com/yourusername/maddpg-mapf}
}
``` 