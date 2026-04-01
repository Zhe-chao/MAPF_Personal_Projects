import numpy as np
import random
from collections import deque
import tensorflow as tf

class SumTree:
    """
    二叉树数据结构，用于高效实现优先经验回放的采样操作
    叶节点存储优先级，非叶节点存储子节点优先级之和
    """
    def __init__(self, capacity):
        self.capacity = capacity  # 叶节点数量
        self.tree = np.zeros(2 * capacity - 1)  # 整个树的节点数量
        self.data_pointer = 0  # 指向下一个要被替换的数据位置
        self.size = 0  # 当前存储的样本数量
        
    def add(self, priority, data):
        """添加新的样本及其优先级"""
        # 计算要插入的叶节点索引
        tree_idx = self.data_pointer + self.capacity - 1
        
        # 更新数据存储位置
        self.data_pointer = (self.data_pointer + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1
            
        # 更新叶节点优先级
        self.update(tree_idx, priority)
    
    def update(self, tree_idx, priority):
        """更新节点优先级及其所有父节点"""
        # 计算当前优先级和存储优先级的变化
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        
        # 更新所有父节点
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change
    
    def get_leaf(self, v):
        """
        找到累积优先级大于v的最小索引的叶节点
        返回: (tree_idx, priority, data_idx)
        """
        parent_idx = 0
        
        while True:
            left_idx = 2 * parent_idx + 1
            right_idx = left_idx + 1
            
            # 到达叶节点，返回
            if left_idx >= len(self.tree):
                leaf_idx = parent_idx
                break
                
            # 根据左右子树的优先级总和决定向左还是向右遍历
            if v <= self.tree[left_idx]:
                parent_idx = left_idx
            else:
                v -= self.tree[left_idx]
                parent_idx = right_idx
        
        data_idx = leaf_idx - self.capacity + 1
        return leaf_idx, self.tree[leaf_idx], data_idx
    
    def total_priority(self):
        """返回所有优先级的总和（根节点的值）"""
        return self.tree[0]
    
    def min_priority(self):
        """返回最小优先级"""
        return np.min(self.tree[-self.capacity:])
    
    def max_priority(self):
        """返回最大优先级"""
        return np.max(self.tree[-self.capacity:])


class PrioritizedReplayBuffer:
    """
    优先经验回放缓冲区
    基于TD误差的优先级和重要性采样实现
    """
    def __init__(self, size, alpha=0.6, beta=0.4, beta_increment=0.001, epsilon=1e-6):
        """
        初始化优先经验回放缓冲区
        
        参数:
            size: 缓冲区大小
            alpha: 决定优先级影响采样概率的程度 (0 - 均匀采样，1 - 完全优先级采样)
            beta: 重要性采样的程度 (0 - 无补偿，1 - 完全补偿)
            beta_increment: beta递增量，随着训练进行逐渐增加到1
            epsilon: 添加到TD误差的小常数，确保每个样本都有被采样的机会
        """
        self._storage = []  # 存储经验数据
        self._maxsize = int(size)
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        
        # 创建SumTree数据结构
        self.sum_tree = SumTree(size)
        
        # 记录新样本的最大优先级
        self._max_priority = 1.0
        
    def __len__(self):
        """返回当前缓冲区中样本数量"""
        return self.sum_tree.size
    
    def clear(self):
        """清空缓冲区"""
        self._storage = []
        self.sum_tree = SumTree(self._maxsize)
        self._max_priority = 1.0
        
    def add(self, obs_t, action, reward, obs_tp1, done):
        """
        添加一个新的经验样本到缓冲区
        新样本将以最大优先级添加，确保它们至少被采样一次
        """
        data = (obs_t, action, reward, obs_tp1, done)
        
        # 新样本使用最大优先级
        priority = self._max_priority ** self.alpha
        
        # 同步更新存储和SumTree
        if len(self._storage) < self._maxsize:
            self._storage.append(data)
        else:
            # 替换SumTree指向的样本
            idx = self.sum_tree.data_pointer
            self._storage[idx] = data
        
        # 更新SumTree
        self.sum_tree.add(priority, data)
        
    def _encode_sample(self, idxes, weights):
        """
        编码样本为张量
        
        参数:
            idxes: 采样的索引列表
            weights: 重要性采样权重
            
        返回:
            经验样本的元组和重要性权重
        """
        obses_t, actions, rewards, obses_tp1, dones = [], [], [], [], []
        
        for i in idxes:
            data = self._storage[i]
            obs_t, action, reward, obs_tp1, done = data
            
            obses_t.append(np.array(obs_t, copy=False))
            actions.append(np.array(action, copy=False))
            rewards.append(reward)
            obses_tp1.append(np.array(obs_tp1, copy=False))
            dones.append(done)
            
        return (
            np.array(obses_t),
            np.array(actions),
            np.array(rewards),
            np.array(obses_tp1),
            np.array(dones)
        ), weights
    
    def sample(self, batch_size):
        """
        优先级采样一批经验
        
        参数:
            batch_size: 批次大小
            
        返回:
            经验样本的元组、重要性采样权重和采样索引
        """
        if batch_size <= 0 or len(self._storage) == 0:
            return None, None, None
        
        # 增加beta以减少重要性采样偏差
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # 为批次中的每个样本分配优先级区间
        indices = []
        weights = []
        priorities = []
        
        # 获取优先级总和
        total_priority = self.sum_tree.total_priority()
        if total_priority <= 0:
            # 如果总优先级为0，采用均匀采样
            segment = 1.0
            indices = np.random.choice(len(self._storage), batch_size, replace=True)
            weights = np.ones_like(indices, dtype=np.float32)
        else:
            # 计算每个区间的大小
            segment = total_priority / batch_size
            
            # 在每个区间内采样
            for i in range(batch_size):
                # 在当前区间内均匀采样一个值
                a = segment * i
                b = segment * (i + 1)
                v = np.random.uniform(a, b)
                
                # 获取对应的叶节点
                idx, priority, data_idx = self.sum_tree.get_leaf(v)
                
                indices.append(data_idx)
                priorities.append(priority)
            
            # 计算重要性采样权重
            # 归一化优先级到[0,1]范围 (p(i) / max p(j))
            min_priority = self.sum_tree.min_priority() / total_priority
            max_weight = (min_priority * len(self._storage)) ** (-self.beta)
            
            for priority in priorities:
                # 计算权重 w = (N * P(i))^(-beta) / max_j(w_j)
                sample_prob = priority / total_priority
                weight = (sample_prob * len(self._storage)) ** (-self.beta)
                weight = weight / max_weight  # 归一化权重
                weights.append(weight)
        
        # 返回编码的样本、权重和索引
        batch, weights_arr = self._encode_sample(indices, np.array(weights, dtype=np.float32))
        return batch, weights_arr, np.array(indices)
    
    def update_priorities(self, indices, td_errors):
        """
        更新样本的优先级
        
        参数:
            indices: 样本索引列表
            td_errors: 对应样本的TD误差列表
        """
        for i, td_error in zip(indices, td_errors):
            # 计算新优先级: TD误差加上小常数，防止优先级为0
            priority = (abs(float(td_error)) + self.epsilon) ** self.alpha
            
            # 更新最大优先级
            self._max_priority = max(self._max_priority, priority)
            
            # 计算对应的树索引
            tree_idx = i + self.sum_tree.capacity - 1
            
            # 更新SumTree
            self.sum_tree.update(tree_idx, priority)
    
    def sample_index(self, idxes):
        """
        通过索引获取样本，用于MADDPG算法中的批量更新
        """
        # 这个函数主要是为了兼容原始MADDPG实现
        return self._encode_sample(idxes, np.ones(len(idxes)))[0]
    
    def make_index(self, batch_size):
        """创建一个批次样本的索引"""
        # 使用优先级采样
        batch, _, indices = self.sample(batch_size)
        return indices


class MultiAgentReplayBuffer:
    """
    多智能体环境的回放缓冲区
    包含多个智能体的经验，支持联合采样
    """
    def __init__(self, size, n_agents, prioritized=True, alpha=0.6, beta=0.4):
        """
        初始化多智能体回放缓冲区
        
        参数:
            size: 每个智能体缓冲区的大小
            n_agents: 智能体数量
            prioritized: 是否使用优先经验回放
            alpha: 决定优先级影响采样概率的程度
            beta: 重要性采样的程度
        """
        self.n_agents = n_agents
        self.prioritized = prioritized
        
        # 为每个智能体创建回放缓冲区
        if prioritized:
            self.buffers = [PrioritizedReplayBuffer(size, alpha, beta) for _ in range(n_agents)]
        else:
            # 为了兼容性，如果不使用优先经验回放，就使用简单的缓冲区
            from maddpg.trainer.simple_replay_buffer import ReplayBuffer
            self.buffers = [ReplayBuffer(size) for _ in range(n_agents)]
    
    def __len__(self):
        """返回缓冲区中样本数量 (取所有智能体经验缓冲区的最小值)"""
        return min(len(buffer) for buffer in self.buffers)
    
    def add(self, observations, actions, rewards, next_observations, dones):
        """
        添加一个步骤的经验到所有智能体的缓冲区
        
        参数:
            observations: 所有智能体的观察列表
            actions: 所有智能体的动作列表
            rewards: 所有智能体的奖励列表
            next_observations: 所有智能体的下一步观察列表
            dones: 所有智能体的终止标志列表
        """
        for i in range(self.n_agents):
            self.buffers[i].add(
                observations[i], 
                actions[i], 
                rewards[i], 
                next_observations[i], 
                dones[i]
            )
    
    def sample(self, batch_size):
        """
        从缓冲区采样经验批次
        
        参数:
            batch_size: 采样的批次大小
            
        返回:
            经验批次的元组: (obs_n, act_n, rew_n, next_obs_n, done_n)
        """
        if len(self) < batch_size:
            return None
        
        # 确保所有智能体采样相同的时间步
        idx = None
        if self.prioritized:
            # 使用第一个智能体的索引作为参考
            batch0, weights0, indices = self.buffers[0].sample(batch_size)
            idx = indices
        else:
            # 从第一个缓冲区获取随机索引
            idx = self.buffers[0].make_index(batch_size)
        
        # 从每个智能体的缓冲区采样相同索引的经验
        obs_n, act_n, rew_n, next_obs_n, done_n = [], [], [], [], []
        weights = None
        
        for i, buffer in enumerate(self.buffers):
            if self.prioritized and i == 0:
                # 第一个智能体已经采样过了
                obs, act, rew, next_obs, done = batch0
                weights = weights0
            else:
                # 使用相同的索引从其他智能体的缓冲区采样
                obs, act, rew, next_obs, done = buffer.sample_index(idx)
            
            obs_n.append(obs)
            act_n.append(act)
            rew_n.append(rew)
            next_obs_n.append(next_obs)
            done_n.append(done)
        
        # 返回所有智能体的经验批次、权重和索引
        return (obs_n, act_n, rew_n, next_obs_n, done_n), weights, idx
    
    def update_priorities(self, indices, td_errors_n):
        """
        更新多个智能体缓冲区中样本的优先级
        
        参数:
            indices: 要更新的样本索引
            td_errors_n: 每个智能体的TD误差列表
        """
        if not self.prioritized:
            return
        
        # 更新每个智能体缓冲区中样本的优先级
        for i, td_errors in enumerate(td_errors_n):
            self.buffers[i].update_priorities(indices, td_errors)
    
    def clear(self):
        """清空所有缓冲区"""
        for buffer in self.buffers:
            buffer.clear()

# 为了兼容原始MADDPG实现，保留简单回放缓冲区
class ReplayBuffer:
    """
    简单回放缓冲区 (无优先级)
    保留原始接口以兼容现有代码
    """
    def __init__(self, size):
        self._storage = []
        self._maxsize = int(size)
        self._next_idx = 0

    def __len__(self):
        return len(self._storage)

    def clear(self):
        self._storage = []
        self._next_idx = 0

    def add(self, obs_t, action, reward, obs_tp1, done):
        data = (obs_t, action, reward, obs_tp1, done)

        if self._next_idx >= len(self._storage):
            self._storage.append(data)
        else:
            self._storage[self._next_idx] = data
        self._next_idx = (self._next_idx + 1) % self._maxsize

    def _encode_sample(self, idxes):
        obses_t, actions, rewards, obses_tp1, dones = [], [], [], [], []
        for i in idxes:
            data = self._storage[i]
            obs_t, action, reward, obs_tp1, done = data
            obses_t.append(np.array(obs_t, copy=False))
            actions.append(np.array(action, copy=False))
            rewards.append(reward)
            obses_tp1.append(np.array(obs_tp1, copy=False))
            dones.append(done)
        return np.array(obses_t), np.array(actions), np.array(rewards), np.array(obses_tp1), np.array(dones)

    def make_index(self, batch_size):
        return [random.randint(0, len(self._storage) - 1) for _ in range(batch_size)]

    def make_latest_index(self, batch_size):
        idx = [(self._next_idx - 1 - i) % self._maxsize for i in range(batch_size)]
        np.random.shuffle(idx)
        return idx

    def sample_index(self, idxes):
        return self._encode_sample(idxes)

    def sample(self, batch_size):
        """Sample a batch of experiences.

        Parameters
        ----------
        batch_size: int
            How many transitions to sample.

        Returns
        -------
        obs_batch: np.array
            batch of observations
        act_batch: np.array
            batch of actions executed given obs_batch
        rew_batch: np.array
            rewards received as results of executing act_batch
        next_obs_batch: np.array
            next set of observations seen after executing act_batch
        done_mask: np.array
            done_mask[i] = 1 if executing act_batch[i] resulted in
            the end of an episode and 0 otherwise.
        """
        if batch_size > 0:
            idxes = self.make_index(batch_size)
        else:
            idxes = range(0, len(self._storage))
        return self._encode_sample(idxes), np.ones(len(idxes)), idxes

    def collect(self):
        return self.sample(-1)[0] 