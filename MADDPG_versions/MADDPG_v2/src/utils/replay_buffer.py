import numpy as np
import torch
import random
from typing import List, Tuple, Dict, Any, Optional
from collections import deque


class ReplayBuffer:
    """标准经验回放缓冲区"""
    
    def __init__(self, capacity: int, batch_size: int, device: torch.device):
        """
        初始化缓冲区
        
        参数:
            capacity: 缓冲区容量
            batch_size: 批量大小
            device: 计算设备
        """
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device
        self.buffer = deque(maxlen=capacity)
        self.position = 0
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool):
        """
        添加经验到缓冲区
        
        参数:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否为终止状态
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        从缓冲区采样经验
        
        返回:
            states: 状态批次
            actions: 动作批次
            rewards: 奖励批次
            next_states: 下一状态批次
            dones: 终止标志批次
        """
        batch = random.sample(self.buffer, min(self.batch_size, len(self.buffer)))
        
        # 对批次中的经验进行解压和转换
        states = torch.FloatTensor(np.array([experience[0] for experience in batch])).to(self.device)
        actions = torch.LongTensor(np.array([experience[1] for experience in batch])).to(self.device)
        rewards = torch.FloatTensor(np.array([experience[2] for experience in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([experience[3] for experience in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([experience[4] for experience in batch])).unsqueeze(1).to(self.device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """返回缓冲区中的经验数量"""
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """优先级经验回放缓冲区"""
    
    def __init__(self, capacity: int, batch_size: int, device: torch.device, 
                 alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        """
        初始化优先级缓冲区
        
        参数:
            capacity: 缓冲区容量
            batch_size: 批量大小
            device: 计算设备
            alpha: 优先级指数，控制采样偏向程度，α=0表示均匀采样
            beta: 重要性采样指数，控制偏差修正程度，β=1表示完全修正
            beta_increment: beta增量，随着训练进行逐渐增加beta到1
        """
        self.capacity = capacity
        self.batch_size = batch_size
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.max_priority = 1.0
        
        # 使用numpy数组存储经验和优先级
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.position = 0
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool):
        """
        添加经验到缓冲区
        
        参数:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否为终止状态
        """
        # 设置最大优先级用于新的经验
        priority = self.max_priority
        
        experience = (state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        self.priorities[self.position] = priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor]:
        """
        根据优先级从缓冲区采样经验
        
        返回:
            states: 状态批次
            actions: 动作批次
            rewards: 奖励批次
            next_states: 下一状态批次
            dones: 终止标志批次
            indices: 采样的索引
            weights: 重要性采样权重
        """
        # 获取有效的优先级
        if len(self.buffer) == self.capacity:
            priorities = self.priorities
        else:
            priorities = self.priorities[:self.position]
        
        # 计算采样概率
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # 采样索引
        indices = np.random.choice(len(self.buffer), self.batch_size, p=probabilities)
        
        # 计算重要性采样权重
        weights = (len(self.buffer) * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # 归一化权重
        weights = torch.FloatTensor(weights).unsqueeze(1).to(self.device)
        
        # 增加beta，逐渐接近1
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # 收集样本
        batch = [self.buffer[idx] for idx in indices]
        
        # 解压和转换
        states = torch.FloatTensor(np.array([experience[0] for experience in batch])).to(self.device)
        actions = torch.LongTensor(np.array([experience[1] for experience in batch])).to(self.device)
        rewards = torch.FloatTensor(np.array([experience[2] for experience in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([experience[3] for experience in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([experience[4] for experience in batch])).unsqueeze(1).to(self.device)
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray, epsilon: float = 1e-6):
        """
        更新优先级
        
        参数:
            indices: 经验的索引
            td_errors: 时序差分误差
            epsilon: 添加到TD误差的小常数以确保所有经验都有非零优先级
        """
        priorities = np.abs(td_errors) + epsilon
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, np.max(priorities))
    
    def __len__(self) -> int:
        """返回缓冲区中的经验数量"""
        return len(self.buffer) 