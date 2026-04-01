# MAPF-Personal-Projects

本仓库围绕多智能体路径规划（MAPF）构建，包含传统搜索与深度强化学习两条技术路线，覆盖算法原型、训练脚本、评测与可视化。

## 目录与方法概览

| 目录 | 方法类型 | 主要算法 | 关键优化 |
|---|---|---|---|
| DL-CBS | 混合 | CBS + A*；Multi-Agent DQN | 冲突约束分裂、曼哈顿启发式、等待动作、经验回放、目标网络、奖励塑形 |
| grid_version | 机器学习 | CNN-DQN（多智能体） | 局部观测卷积编码、独立回放缓冲、目标网络周期更新、Huber 损失、epsilon 衰减 |
| MADDPG_versions | 机器学习 | MADDPG 及其变体 | CTDE、软更新、优先经验回放、注意力机制、课程学习、GNN Critic |
| pgm_tests | 传统搜索测试 | 局部 A* 确定性策略 | 启发式搜索、障碍/他体在线更新、多集成接口验证 |

## MADDPG_versions 子目录说明

| 子目录 | 算法定位 | 主要增强 |
|---|---|---|
| 2maddpg-master | 原始 MADDPG 基线 | 经验回放、目标网络 |
| maddpg-master | 原始 MADDPG 基线 | 与上同类实现 |
| MADDPG_v1 | 面向 LMAPF 的增强 MADDPG | PER、注意力、层次化决策、课程学习 |
| MADDPG_v2 | PyTorch 工程化实现 | Attention Critic、Prioritized Replay、离散动作训练增强 |
| MADDPG_v3 | 结构增强版本 | GAT/GNN Critic、PER 与重要性采样修正 |

## 共性与差异

- 共性：均在网格环境下处理多智能体冲突规避与目标到达问题，包含训练或评测闭环。
- 差异：传统搜索方法强调可解释性与可行性保证；学习方法强调在复杂场景中的策略泛化与协作效率。
- 优化主线：搜索侧以启发式与冲突分解为核心；学习侧以回放机制、目标网络、探索控制及协作建模为核心。

## 使用建议

- 需要稳定、可解释路径解：优先使用 DL-CBS 中的 CBS/A* 路线与 pgm_tests 的搜索基线。
- 需要规模化训练与协作策略：优先使用 MADDPG_versions（尤其 v2/v3）与 grid_version、DL-CO。
