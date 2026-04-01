import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple


class Actor(nn.Module):
    """Actor网络，用于策略函数近似"""
    
    def __init__(self, 
                 state_dim: int, 
                 action_dim: int,
                 hidden_dims: Tuple[int, int] = (400, 300),
                 init_weight_gain: float = 3e-3):
        """
        初始化Actor网络
        
        参数:
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            hidden_dims: 隐藏层维度
            init_weight_gain: 最后一层权重初始化增益
        """
        super(Actor, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc3 = nn.Linear(hidden_dims[1], action_dim)
        
        # 初始化参数
        self._init_weights(init_weight_gain)
    
    def _init_weights(self, init_weight_gain: float):
        """初始化网络权重"""
        torch.nn.init.xavier_uniform_(self.fc1.weight)
        torch.nn.init.xavier_uniform_(self.fc2.weight)
        torch.nn.init.uniform_(self.fc3.weight, -init_weight_gain, init_weight_gain)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            state: 状态张量
            
        返回:
            action_probs: 动作概率分布
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        # 使用softmax将输出转换为概率分布
        action_probs = F.softmax(self.fc3(x), dim=-1)
        
        return action_probs


class Critic(nn.Module):
    """Critic网络，用于值函数近似"""
    
    def __init__(self, 
                 state_dim: int, 
                 action_dim: int,
                 num_agents: int,
                 hidden_dims: Tuple[int, int] = (400, 300),
                 init_weight_gain: float = 3e-3):
        """
        初始化Critic网络
        
        参数:
            state_dim: 每个智能体的状态空间维度
            action_dim: 每个智能体的动作空间维度
            num_agents: 智能体数量
            hidden_dims: 隐藏层维度
            init_weight_gain: 最后一层权重初始化增益
        """
        super(Critic, self).__init__()
        
        # 输入维度：所有智能体的状态和动作拼接
        self.input_dim = state_dim * num_agents + action_dim * num_agents
        
        self.fc1 = nn.Linear(self.input_dim, hidden_dims[0])
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.fc3 = nn.Linear(hidden_dims[1], 1)
        
        # 初始化参数
        self._init_weights(init_weight_gain)
    
    def _init_weights(self, init_weight_gain: float):
        """初始化网络权重"""
        torch.nn.init.xavier_uniform_(self.fc1.weight)
        torch.nn.init.xavier_uniform_(self.fc2.weight)
        torch.nn.init.uniform_(self.fc3.weight, -init_weight_gain, init_weight_gain)
    
    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            states: 所有智能体的状态拼接
            actions: 所有智能体的动作拼接
            
        返回:
            q_value: Q值
        """
        x = torch.cat([states, actions], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q_value = self.fc3(x)
        
        return q_value


class AttentionCritic(nn.Module):
    """使用注意力机制的Critic网络"""
    
    def __init__(self, 
                 state_dim: int, 
                 action_dim: int,
                 num_agents: int,
                 hidden_dims: Tuple[int, int] = (400, 300),
                 init_weight_gain: float = 3e-3):
        """
        初始化带注意力机制的Critic网络
        
        参数:
            state_dim: 每个智能体的状态空间维度
            action_dim: 每个智能体的动作空间维度
            num_agents: 智能体数量
            hidden_dims: 隐藏层维度
            init_weight_gain: 最后一层权重初始化增益
        """
        super(AttentionCritic, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        
        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(state_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # Q网络
        self.q_network = nn.Sequential(
            nn.Linear((state_dim + action_dim) * num_agents, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 1)
        )
        
        # 初始化参数
        self._init_weights(init_weight_gain)
    
    def _init_weights(self, init_weight_gain: float):
        """初始化网络权重"""
        for layer in self.attention:
            if isinstance(layer, nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
        
        for layer in self.q_network:
            if isinstance(layer, nn.Linear):
                torch.nn.init.xavier_uniform_(layer.weight)
        
        # 最后一层使用均匀分布初始化
        q_layers = list(self.q_network.children())
        torch.nn.init.uniform_(q_layers[-1].weight, -init_weight_gain, init_weight_gain)
    
    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            states: 所有智能体的状态 [batch_size, num_agents * state_dim]
            actions: 所有智能体的动作 [batch_size, num_agents * action_dim]
            
        返回:
            q_value: Q值
        """
        batch_size = states.shape[0]
        
        # 将输入重塑为 [batch_size, num_agents, state_dim] 和 [batch_size, num_agents, action_dim]
        states_reshaped = states.view(batch_size, self.num_agents, self.state_dim)
        actions_reshaped = actions.view(batch_size, self.num_agents, self.action_dim)
        
        # 对每个智能体计算注意力权重
        attention_weights = []
        for i in range(self.num_agents):
            agent_input = torch.cat([states_reshaped[:, i], actions_reshaped[:, i]], dim=1)
            weight = self.attention(agent_input)
            attention_weights.append(weight)
        
        # 将注意力权重连接并应用softmax
        attention_weights = torch.cat(attention_weights, dim=1)
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # 将状态和动作连接为智能体输入
        agent_inputs = []
        for i in range(self.num_agents):
            agent_input = torch.cat([states_reshaped[:, i], actions_reshaped[:, i]], dim=1)
            agent_inputs.append(agent_input)
        
        agent_inputs = torch.stack(agent_inputs, dim=1)  # [batch_size, num_agents, state_dim + action_dim]
        
        # 应用注意力权重
        weighted_inputs = agent_inputs * attention_weights.unsqueeze(-1)
        
        # 展平为 [batch_size, num_agents * (state_dim + action_dim)]
        flat_inputs = weighted_inputs.view(batch_size, -1)
        
        # 计算Q值
        q_value = self.q_network(flat_inputs)
        
        return q_value 