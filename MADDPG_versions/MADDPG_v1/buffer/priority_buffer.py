import numpy as np
import torch
from typing import Dict, List, Tuple, Any, Optional
from collections import deque
import random

class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区
    更关注重要样本，提高学习效率
    
    使用SumTree实现优先级采样，O(log n)复杂度
    """
    
    def __init__(
        self, 
        capacity: int = 1_000_000,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_annealing: float = 0.001,
        epsilon: float = 1e-6
    ):
        """
        初始化优先经验回放缓冲区
        
        参数:
            capacity: 缓冲区容量
            alpha: 优先级指数，决定优先级强度，alpha=0表示均匀采样
            beta: 重要性采样指数，用于修正优先采样带来的偏差，beta=1表示完全修正
            beta_annealing: beta的增长率，随着训练进行beta会逐渐增大
            epsilon: 避免优先级为零的小常数
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_annealing = beta_annealing
        self.epsilon = epsilon
        self.max_priority = 1.0
        
        # 使用SumTree实现优先级采样
        self.tree = SumTree(capacity)
        
        # 经验计数器
        self.experience_count = 0
    
    def add(self, experience: Tuple, error: Optional[float] = None):
        """
        添加经验到缓冲区
        
        参数:
            experience: 经验元组，通常包含(状态, 动作, 奖励, 下一状态, 终止标志)
            error: TD误差，用于计算优先级，如果为None则使用最大优先级
        """
        # 计算优先级
        if error is None:
            priority = self.max_priority
        else:
            priority = min(self.max_priority, (abs(error) + self.epsilon) ** self.alpha)
        
        # 添加到SumTree
        self.tree.add(priority, experience)
        
        # 更新计数
        self.experience_count = min(self.capacity, self.experience_count + 1)
    
    def sample(self, batch_size: int) -> Tuple[List, np.ndarray, np.ndarray]:
        """
        从缓冲区采样一批经验
        
        参数:
            batch_size: 批次大小
            
        返回:
            experiences: 经验批次
            indices: 采样的索引，用于更新优先级
            weights: 重要性采样权重，用于修正偏差
        """
        # 确保缓冲区中有足够的样本
        if self.experience_count < batch_size:
            return None, None, None
        
        # 初始化返回值
        experiences = []
        indices = np.zeros(batch_size, dtype=np.int32)
        weights = np.zeros(batch_size, dtype=np.float32)
        
        # 计算优先级总和
        priority_segment = self.tree.total_priority / batch_size
        
        # 增大beta，随着训练进行逐渐接近1
        self.beta = min(1.0, self.beta + self.beta_annealing)
        
        # 采样
        for i in range(batch_size):
            # 计算优先级范围
            a = priority_segment * i
            b = priority_segment * (i + 1)
            
            # 在范围内随机采样
            value = np.random.uniform(a, b)
            
            # 找到对应的索引和优先级
            index, priority, experience = self.tree.get(value)
            
            # 记录索引和经验
            indices[i] = index
            experiences.append(experience)
            
            # 计算重要性采样权重
            # 权重 = (N * P(i))^(-beta)，其中P(i) = priority / total_priority
            sample_probability = priority / self.tree.total_priority
            weight = (self.experience_count * sample_probability) ** (-self.beta)
            weights[i] = weight
        
        # 归一化权重
        weights = weights / np.max(weights)
        
        return experiences, indices, weights
    
    def update_priorities(self, indices: np.ndarray, errors: np.ndarray):
        """
        更新经验的优先级
        
        参数:
            indices: 经验索引
            errors: 对应的TD误差
        """
        for idx, error in zip(indices, errors):
            priority = min(self.max_priority, (abs(error) + self.epsilon) ** self.alpha)
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)
    
    def __len__(self):
        """返回缓冲区中经验的数量"""
        return self.experience_count


class SumTree:
    """
    SumTree数据结构
    叶节点存储优先级和经验，非叶节点存储子树优先级之和
    """
    
    def __init__(self, capacity: int):
        """
        初始化SumTree
        
        参数:
            capacity: 容量，必须是2的幂
        """
        # 确保容量是2的幂
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity *= 2
        
        # 初始化树
        # 树的大小为2*capacity-1，其中非叶节点数量为capacity-1，叶节点数量为capacity
        self.tree = np.zeros(2 * self.capacity - 1)
        
        # 存储经验
        self.data = [None] * self.capacity
        
        # 当前写入位置
        self.write_index = 0
        
        # 已存储数据数量
        self.n_entries = 0
    
    @property
    def total_priority(self):
        """返回优先级总和"""
        return self.tree[0]
    
    def add(self, priority: float, data: Any):
        """
        添加新的优先级和数据
        
        参数:
            priority: 优先级
            data: 与优先级关联的数据
        """
        # 计算叶节点索引
        tree_index = self.write_index + self.capacity - 1
        
        # 存储数据
        self.data[self.write_index] = data
        
        # 更新树
        self.update_tree(tree_index, priority)
        
        # 更新写入位置
        self.write_index = (self.write_index + 1) % self.capacity
        
        # 更新已存储数量
        self.n_entries = min(self.n_entries + 1, self.capacity)
    
    def update_tree(self, tree_index: int, priority: float):
        """
        更新树的指定节点和所有父节点
        
        参数:
            tree_index: 树中的索引
            priority: 新的优先级
        """
        # 计算变化量
        change = priority - self.tree[tree_index]
        
        # 更新叶节点
        self.tree[tree_index] = priority
        
        # 更新所有父节点
        while tree_index > 0:
            # 找到父节点
            tree_index = (tree_index - 1) // 2
            # 更新父节点
            self.tree[tree_index] += change
    
    def update(self, data_index: int, priority: float):
        """
        更新指定数据索引的优先级
        
        参数:
            data_index: 数据索引
            priority: 新的优先级
        """
        # 计算树中的索引
        tree_index = data_index + self.capacity - 1
        # 更新树
        self.update_tree(tree_index, priority)
    
    def get(self, value: float) -> Tuple[int, float, Any]:
        """
        根据优先级值查找数据
        
        参数:
            value: 优先级值，通常在[0, total_priority]范围内
            
        返回:
            data_index: 数据索引
            priority: 对应的优先级
            data: 存储的数据
        """
        parent_index = 0
        
        # 遍历树，直到找到叶节点
        while True:
            left_child_index = 2 * parent_index + 1
            right_child_index = left_child_index + 1
            
            # 如果是叶节点，则停止
            if left_child_index >= len(self.tree):
                leaf_index = parent_index
                break
                
            # 选择子节点
            if value <= self.tree[left_child_index]:
                parent_index = left_child_index
            else:
                value -= self.tree[left_child_index]
                parent_index = right_child_index
        
        # 计算数据索引
        data_index = leaf_index - self.capacity + 1
        
        return data_index, self.tree[leaf_index], self.data[data_index]


class MultiAgentReplayBuffer:
    """
    多智能体经验回放缓冲区
    存储多个智能体的经验，可以选择是否使用优先级
    """
    
    def __init__(
        self, 
        capacity: int = 1_000_000,
        num_agents: int = 1,
        use_priority: bool = True,
        alpha: float = 0.6,
        beta: float = 0.4
    ):
        """
        初始化多智能体经验回放缓冲区
        
        参数:
            capacity: 缓冲区容量
            num_agents: 智能体数量
            use_priority: 是否使用优先级
            alpha: 优先级指数
            beta: 重要性采样指数
        """
        self.use_priority = use_priority
        self.num_agents = num_agents
        
        if use_priority:
            self.buffer = PrioritizedReplayBuffer(capacity, alpha, beta)
        else:
            self.buffer = deque(maxlen=capacity)
        
        self.capacity = capacity
    
    def add(
        self, 
        obs: List[np.ndarray], 
        global_state: np.ndarray,
        actions: List[np.ndarray], 
        rewards: List[float], 
        next_obs: List[np.ndarray], 
        next_global_state: np.ndarray,
        dones: List[bool],
        errors: Optional[List[float]] = None
    ):
        """
        添加多智能体经验
        
        参数:
            obs: 观察列表，每个智能体一个
            global_state: 全局状态
            actions: 动作列表，每个智能体一个
            rewards: 奖励列表，每个智能体一个
            next_obs: 下一观察列表，每个智能体一个
            next_global_state: 下一全局状态
            dones: 终止标志列表，每个智能体一个
            errors: TD误差列表，用于优先级计算
        """
        experience = (obs, global_state, actions, rewards, next_obs, next_global_state, dones)
        
        if self.use_priority:
            # 使用平均误差作为优先级
            if errors is None:
                self.buffer.add(experience)
            else:
                avg_error = np.mean(errors)
                self.buffer.add(experience, avg_error)
        else:
            self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> Tuple:
        """
        采样一批经验
        
        参数:
            batch_size: 批次大小
            
        返回:
            batch: 经验批次
            indices: 如果使用优先级，则返回采样的索引
            weights: 如果使用优先级，则返回重要性采样权重
        """
        if self.use_priority:
            experiences, indices, weights = self.buffer.sample(batch_size)
            
            if experiences is None:
                return None, None, None
                
            # 将经验分解为各个组件
            obs = []
            global_states = []
            actions = []
            rewards = []
            next_obs = []
            next_global_states = []
            dones = []
            
            for exp in experiences:
                o, g, a, r, no, ng, d = exp
                obs.append(o)
                global_states.append(g)
                actions.append(a)
                rewards.append(r)
                next_obs.append(no)
                next_global_states.append(ng)
                dones.append(d)
            
            # 将列表转换为批次
            batch = (
                obs,
                global_states,
                actions,
                rewards,
                next_obs,
                next_global_states,
                dones
            )
            
            return batch, indices, weights
        else:
            if len(self.buffer) < batch_size:
                return None, None, None
                
            # 随机采样
            indices = np.random.choice(len(self.buffer), batch_size, replace=False)
            experiences = [self.buffer[i] for i in indices]
            
            # 将经验分解为各个组件
            obs = []
            global_states = []
            actions = []
            rewards = []
            next_obs = []
            next_global_states = []
            dones = []
            
            for exp in experiences:
                o, g, a, r, no, ng, d = exp
                obs.append(o)
                global_states.append(g)
                actions.append(a)
                rewards.append(r)
                next_obs.append(no)
                next_global_states.append(ng)
                dones.append(d)
            
            # 将列表转换为批次
            batch = (
                obs,
                global_states,
                actions,
                rewards,
                next_obs,
                next_global_states,
                dones
            )
            
            return batch, indices, None
    
    def update_priorities(self, indices: np.ndarray, errors: List[float]):
        """
        更新优先级
        
        参数:
            indices: 索引
            errors: TD误差列表
        """
        if self.use_priority:
            # 使用平均误差
            avg_errors = np.mean(errors, axis=1)
            self.buffer.update_priorities(indices, avg_errors)
    
    def __len__(self):
        """返回缓冲区中经验的数量"""
        if self.use_priority:
            return len(self.buffer)
        else:
            return len(self.buffer) 