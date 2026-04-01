# MADDPG_v3

基于图神经网络和优先经验回放的多智能体深度确定性策略梯度算法(MADDPG)增强实现。

## 概述

MADDPG_v3是对原始[MADDPG算法](https://arxiv.org/pdf/1706.02275.pdf)的增强实现，主要增强点包括：

1. **图神经网络(GNN)增强的Critic**: 使用图注意力网络(GAT)处理多智能体间的关系，更好地捕捉智能体间的交互和协作模式。
2. **优先经验回放(PER)**: 基于TD误差的优先级采样，提高样本效率和训练稳定性。
3. **保持Actor-Critic框架**: 遵循"集中式训练，分散式执行"的范式，Actor网络只使用局部观察。

## 特性

- **GNN增强的Critic网络**:
  - 使用图注意力网络(GAT)建模智能体间的关系
  - 智能体作为节点，观察+动作作为节点特征
  - 支持可配置的邻接矩阵（全连接或基于距离）
  
- **优先经验回放**:
  - 使用SumTree实现高效的优先级采样
  - 考虑多智能体场景的TD误差计算
  - 动态调整重要性采样权重减少偏差
  
- **维持分散式执行**:
  - Actor网络保持独立的MLP结构
  - 执行时只依赖于自身的局部观察
  - 支持在不同场景中灵活配置

## 安装

1. 安装依赖：
   ```bash
   pip install -e .
   ```
   
2. 安装OpenAI多智能体粒子环境：
   ```bash
   git clone https://github.com/openai/multiagent-particle-envs.git
   cd multiagent-particle-envs
   pip install -e .
   ```

## 使用方法

### 训练新的策略

```bash
python experiments/train.py --scenario simple --use-gnn --use-per
```

### 命令行参数

环境相关参数：
- `--scenario`: 场景名称，默认为"simple"
- `--max-episode-len`: 每个episode的最大步数，默认为25
- `--num-episodes`: 训练的总episode数，默认为60000
- `--num-adversaries`: 对抗智能体的数量，默认为0

算法相关参数：
- `--lr`: 学习率，默认为0.01
- `--gamma`: 折扣因子，默认为0.95
- `--batch-size`: 批次大小，默认为1024
- `--buffer-size`: 回放缓冲区大小，默认为1e6
- `--num-units`: 网络隐层单元数，默认为64

MADDPG_v3特有参数：
- `--use-gnn`: 使用GNN作为Critic网络，默认为True
- `--use-per`: 使用优先经验回放，默认为True
- `--per-alpha`: 优先级采样指数，默认为0.6
- `--per-beta`: 重要性采样初始beta值，默认为0.4
- `--threshold-distance`: GNN的距离阈值，默认为None（全连接）

其他参数：
- `--save-dir`: 模型保存路径，默认为"./saved_policy/"
- `--save-rate`: 保存模型的频率，默认为1000个episodes
- `--exp-name`: 实验名称，默认自动生成

## 实现细节

### 图神经网络(GNN)实现

MADDPG_v3使用图注意力网络(GAT)处理多智能体间的关系：

1. **节点表示**: 每个智能体作为图中的一个节点，节点特征为该智能体的观察和动作连接而成
2. **边构建**: 可以是全连接图（所有智能体之间都有连接）或基于距离的连接
3. **注意力机制**: 使用多头注意力机制，自适应地学习不同智能体间的重要性权重
4. **消息传递**: 通过图结构聚合来自其他智能体的信息

### 优先经验回放(PER)实现

优先经验回放通过以下方式提高样本效率：

1. **TD误差计算**: 使用 |r + γQ' - Q| 作为样本优先级指标
2. **SumTree数据结构**: 高效实现O(log n)复杂度的优先级采样
3. **重要性采样**: 使用权重 (N·P(i))^(-β) 校正由优先采样引入的偏差
4. **参数调整**: alpha控制优先级使用程度，beta控制偏差校正程度，随训练逐渐增加到1

## 与原始MADDPG对比

MADDPG_v3相比原始MADDPG的主要优势：

1. **更好的协作能力**: GNN能更好地捕捉智能体间的关系，促进协作
2. **更高的样本效率**: PER聚焦于更有价值的经验，加速收敛
3. **更灵活的配置**: 可以根据任务特点选择是否启用GNN和PER
4. **保持兼容性**: 保留原始MADDPG的核心设计，便于对比实验

## 引用

如果使用了本项目，请引用以下论文：

```
@article{lowe2017multi,
  title={Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments},
  author={Lowe, Ryan and Wu, Yi and Tamar, Aviv and Harb, Jean and Abbeel, Pieter and Mordatch, Igor},
  journal={Neural Information Processing Systems (NIPS)},
  year={2017}
}
```

## 许可证

MIT License 