import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional, Union

class Actor(nn.Module):
    """
    Actor网络，输出动作
    """
    
    def __init__(
        self, 
        obs_dim: int, 
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: nn.Module = nn.ReLU(),
        output_activation: Optional[nn.Module] = nn.Tanh()
    ):
        """
        初始化Actor网络
        
        参数:
            obs_dim: 观察空间维度
            action_dim: 动作空间维度
            hidden_dims: 隐藏层维度列表
            activation: 激活函数
            output_activation: 输出激活函数，用于连续动作空间，离散动作空间为None
        """
        super(Actor, self).__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # 构建网络层
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            input_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(input_dim, action_dim))
        
        # 如果是连续动作空间，添加输出激活函数
        if output_activation is not None:
            layers.append(output_activation)
        
        # 创建网络
        self.network = nn.Sequential(*layers)
    
    def forward(self, obs):
        """前向传播"""
        return self.network(obs)


class Critic(nn.Module):
    """
    Critic网络，输出Q值
    """
    
    def __init__(
        self, 
        obs_dim: int, 
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        activation: nn.Module = nn.ReLU()
    ):
        """
        初始化Critic网络
        
        参数:
            obs_dim: 观察空间维度
            action_dim: 动作空间维度
            hidden_dims: 隐藏层维度列表
            activation: 激活函数
        """
        super(Critic, self).__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        
        # 构建网络层
        layers = []
        input_dim = obs_dim + action_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            input_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(input_dim, 1))
        
        # 创建网络
        self.network = nn.Sequential(*layers)
    
    def forward(self, obs, action):
        """前向传播"""
        x = torch.cat([obs, action], dim=1)
        return self.network(x)


class AttentionBlock(nn.Module):
    """
    注意力机制模块，用于关注其他智能体
    """
    
    def __init__(
        self, 
        query_dim: int, 
        key_dim: int, 
        value_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4
    ):
        """
        初始化注意力模块
        
        参数:
            query_dim: 查询向量维度
            key_dim: 键向量维度
            value_dim: 值向量维度
            hidden_dim: 注意力隐藏层维度
            num_heads: 多头注意力的头数
        """
        super(AttentionBlock, self).__init__()
        
        self.num_heads = num_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // num_heads
        
        # 确保隐藏层维度能被头数整除
        assert hidden_dim % num_heads == 0
        
        # 线性变换
        self.q_linear = nn.Linear(query_dim, hidden_dim)
        self.k_linear = nn.Linear(key_dim, hidden_dim)
        self.v_linear = nn.Linear(value_dim, hidden_dim)
        
        # 输出投影
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # 缩放因子
        self.scale = 1.0 / np.sqrt(self.head_dim)
    
    def forward(self, query, key, value, mask=None):
        """
        前向传播
        
        参数:
            query: 查询向量 [batch_size, num_agents, query_dim]
            key: 键向量 [batch_size, num_agents, key_dim]
            value: 值向量 [batch_size, num_agents, value_dim]
            mask: 掩码，用于屏蔽某些位置的注意力权重
            
        返回:
            output: 注意力加权后的向量 [batch_size, num_agents, hidden_dim]
        """
        batch_size, num_agents, _ = query.size()
        
        # 线性变换
        q = self.q_linear(query)  # [batch_size, num_agents, hidden_dim]
        k = self.k_linear(key)    # [batch_size, num_agents, hidden_dim]
        v = self.v_linear(value)  # [batch_size, num_agents, hidden_dim]
        
        # 多头分割
        q = q.view(batch_size, num_agents, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(batch_size, num_agents, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(batch_size, num_agents, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # 计算注意力权重
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [batch_size, num_heads, num_agents, num_agents]
        
        # 应用掩码（如果提供）
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 计算注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        
        # 应用注意力权重
        attn_output = torch.matmul(attn_weights, v)  # [batch_size, num_heads, num_agents, head_dim]
        
        # 拼接多头
        attn_output = attn_output.permute(0, 2, 1, 3).contiguous().view(batch_size, num_agents, self.hidden_dim)
        
        # 输出投影
        output = self.out_proj(attn_output)
        
        # 残差连接和层归一化
        output = self.layer_norm(output + query)
        
        return output


class AttentionActor(nn.Module):
    """
    带注意力机制的Actor，能够关注其他智能体的信息
    """
    
    def __init__(
        self, 
        obs_dim: int, 
        action_dim: int,
        num_agents: int,
        agent_info_dim: int = 4,  # (x, y, goal_x, goal_y)
        hidden_dims: List[int] = [256, 256],
        attn_hidden_dim: int = 64,
        num_heads: int = 4,
        activation: nn.Module = nn.ReLU(),
        output_activation: Optional[nn.Module] = nn.Tanh(),
        use_hierarchical: bool = True
    ):
        """
        初始化带注意力机制的Actor
        
        参数:
            obs_dim: 观察空间维度
            action_dim: 动作空间维度
            num_agents: 智能体数量
            agent_info_dim: 每个智能体的信息维度
            hidden_dims: 隐藏层维度列表
            attn_hidden_dim: 注意力隐藏层维度
            num_heads: 多头注意力的头数
            activation: 激活函数
            output_activation: 输出激活函数
            use_hierarchical: 是否使用层次化决策
        """
        super(AttentionActor, self).__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.agent_info_dim = agent_info_dim
        self.use_hierarchical = use_hierarchical
        
        # 计算实际的局部观察维度（不包括智能体信息）
        self.local_obs_dim = 121  # (2*5+1)^2 = 121, 5是sensor_range
        
        # 观察编码器 - 修改为使用实际的局部观察维度
        self.obs_encoder = nn.Sequential(
            nn.Linear(self.local_obs_dim, hidden_dims[0]),
            activation
        )
        
        # 智能体信息编码器
        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_info_dim, hidden_dims[0] // 2),
            activation
        )
        
        # 注意力模块 - 确保注意力隐藏维度与hidden_dims[0]匹配
        self.attention = AttentionBlock(
            query_dim=hidden_dims[0],
            key_dim=hidden_dims[0] // 2,
            value_dim=hidden_dims[0] // 2,
            hidden_dim=hidden_dims[0],  # 使用与obs_encoder输出相同的维度
            num_heads=num_heads
        )
        
        # 如果使用层次化决策，添加全局规划器
        if use_hierarchical:
            # 全局路径规划层（高层控制）
            self.global_planner = nn.Sequential(
                nn.Linear(hidden_dims[0] + attn_hidden_dim, hidden_dims[0]),
                activation,
                nn.Linear(hidden_dims[0], 2)  # 输出目标方向 (dx, dy)
            )
            
            # 局部避障层（低层控制）
            self.local_controller = nn.Sequential(
                nn.Linear(hidden_dims[0] + attn_hidden_dim + 2, hidden_dims[1]),  # +2 是高层输出
                activation,
                nn.Linear(hidden_dims[1], action_dim)
            )
            
            # 输出激活
            if output_activation is not None:
                self.output_activation = output_activation
            else:
                self.output_activation = nn.Identity()
        else:
            # 常规Actor网络
            layers = []
            input_dim = hidden_dims[0] + attn_hidden_dim
            
            for hidden_dim in hidden_dims[1:]:
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(activation)
                input_dim = hidden_dim
            
            # 输出层
            layers.append(nn.Linear(input_dim, action_dim))
            
            # 如果是连续动作空间，添加输出激活函数
            if output_activation is not None:
                layers.append(output_activation)
            
            # 创建网络
            self.policy_network = nn.Sequential(*layers)
    
    def extract_agent_info(self, obs_batch):
        """
        从观察中提取智能体信息
        
        参数:
            obs_batch: 观察批次 [batch_size, obs_dim]
            
        返回:
            agent_info: 所有智能体信息 [batch_size, num_agents, agent_info_dim]
        """
        batch_size = obs_batch.size(0)
        
        # 从观察中提取智能体信息部分
        # 假设智能体信息在观察的最后部分 [agent_1_info, agent_2_info, ..., agent_n_info]
        agent_info_start = self.obs_dim - self.num_agents * self.agent_info_dim
        agent_info_flat = obs_batch[:, agent_info_start:]
        
        # 重塑为 [batch_size, num_agents, agent_info_dim]
        agent_info = agent_info_flat.view(batch_size, self.num_agents, self.agent_info_dim)
        
        return agent_info
    
    def forward(self, obs_batch):
        """
        前向传播
        
        参数:
            obs_batch: 观察批次 [batch_size, obs_dim]
            
        返回:
            actions: 动作批次 [batch_size, action_dim]
        """
        batch_size = obs_batch.size(0)
        
        # 提取智能体信息
        agent_info = self.extract_agent_info(obs_batch)
        
        # 计算观察中环境信息部分的起始位置
        agent_info_start = self.obs_dim - self.num_agents * self.agent_info_dim
        
        # 检查观察批次的形状和维度
        actual_obs_dim = obs_batch.size(1)
        if actual_obs_dim != self.obs_dim:
            # 处理维度不匹配情况，确保与网络输入兼容
            # 获取环境的局部观察部分（不包括智能体信息）
            local_obs_dim = (2 * 5 + 1) ** 2  # sensor_range=5时的局部观察维度
            if agent_info_start > actual_obs_dim or agent_info_start != local_obs_dim:
                # 调整agent_info_start为实际的局部观察维度
                agent_info_start = local_obs_dim
        
        # 观察编码（不包括智能体信息部分）
        if agent_info_start > obs_batch.size(1):
            # 如果观察维度小于预期，调整为实际维度
            obs_features = self.obs_encoder(obs_batch[:, :obs_batch.size(1)-self.num_agents*self.agent_info_dim])
        else:
            obs_features = self.obs_encoder(obs_batch[:, :agent_info_start])
        
        # 智能体信息编码
        agent_features = self.agent_encoder(agent_info.view(batch_size * self.num_agents, self.agent_info_dim))
        agent_features = agent_features.view(batch_size, self.num_agents, -1)
        
        # 创建查询、键和值
        # 将观察特征扩展为与智能体数量相同的副本
        query = obs_features.unsqueeze(1).expand(-1, self.num_agents, -1)
        key = agent_features
        value = agent_features
        
        # 应用注意力机制
        attn_output = self.attention(query, key, value)
        
        # 提取自身的注意力输出 (假设自身是第一个智能体)
        self_attn = attn_output[:, 0, :]
        
        # 合并特征
        combined_features = torch.cat([obs_features, self_attn], dim=1)
        
        # 如果使用层次化决策
        if self.use_hierarchical:
            # 全局路径规划（高层）
            global_direction = self.global_planner(combined_features)
            
            # 局部避障控制（低层）
            local_input = torch.cat([combined_features, global_direction], dim=1)
            actions_raw = self.local_controller(local_input)
            
            # 应用输出激活
            actions = self.output_activation(actions_raw)
        else:
            # 常规策略网络
            actions = self.policy_network(combined_features)
        
        return actions


class AttentionCritic(nn.Module):
    """
    带注意力机制的Critic，能够关注多个智能体的状态和动作
    """
    
    def __init__(
        self, 
        obs_dim: int, 
        action_dim: int,
        num_agents: int,
        agent_info_dim: int = 4,  # (x, y, goal_x, goal_y)
        hidden_dims: List[int] = [256, 256],
        attn_hidden_dim: int = 64,
        num_heads: int = 4,
        activation: nn.Module = nn.ReLU()
    ):
        """
        初始化带注意力机制的Critic
        
        参数:
            obs_dim: 观察空间维度
            action_dim: 动作空间维度
            num_agents: 智能体数量
            agent_info_dim: 每个智能体的信息维度
            hidden_dims: 隐藏层维度列表
            attn_hidden_dim: 注意力隐藏层维度
            num_heads: 多头注意力的头数
            activation: 激活函数
        """
        super(AttentionCritic, self).__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.agent_info_dim = agent_info_dim
        
        # 计算实际的局部观察维度（不包括智能体信息）
        self.local_obs_dim = 121  # (2*5+1)^2 = 121, 5是sensor_range
        
        # 观察编码器 - 修改为使用实际的局部观察维度
        self.obs_encoder = nn.Sequential(
            nn.Linear(self.local_obs_dim, hidden_dims[0]),
            activation
        )
        
        # 动作编码器
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, hidden_dims[0] // 2),
            activation
        )
        
        # 智能体信息编码器
        self.agent_encoder = nn.Sequential(
            nn.Linear(agent_info_dim + action_dim, hidden_dims[0] // 2),  # 智能体信息+动作
            activation
        )
        
        # 注意力模块 - 确保注意力隐藏维度与hidden_dims[0]匹配
        self.attention = AttentionBlock(
            query_dim=hidden_dims[0],
            key_dim=hidden_dims[0] // 2,
            value_dim=hidden_dims[0] // 2,
            hidden_dim=hidden_dims[0],  # 使用与obs_encoder输出相同的维度
            num_heads=num_heads
        )
        
        # Q值网络
        layers = []
        input_dim = hidden_dims[0] + attn_hidden_dim
        
        for hidden_dim in hidden_dims[1:]:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(activation)
            input_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(input_dim, 1))
        
        # 创建网络
        self.q_network = nn.Sequential(*layers)
    
    def extract_agent_info(self, obs_batch):
        """
        从观察中提取智能体信息
        
        参数:
            obs_batch: 观察批次 [batch_size, obs_dim]
            
        返回:
            agent_info: 所有智能体信息 [batch_size, num_agents, agent_info_dim]
        """
        batch_size = obs_batch.size(0)
        
        # 从观察中提取智能体信息部分
        agent_info_start = self.obs_dim - self.num_agents * self.agent_info_dim
        agent_info_flat = obs_batch[:, agent_info_start:]
        
        # 重塑为 [batch_size, num_agents, agent_info_dim]
        agent_info = agent_info_flat.view(batch_size, self.num_agents, self.agent_info_dim)
        
        return agent_info
    
    def forward(self, obs_batch, action_batch):
        """
        前向传播
        
        参数:
            obs_batch: 观察批次 [batch_size, obs_dim]
            action_batch: 动作批次 [batch_size, action_dim]
            
        返回:
            q_values: Q值 [batch_size, 1]
        """
        batch_size = obs_batch.size(0)
        
        # 提取智能体信息
        agent_info = self.extract_agent_info(obs_batch)
        
        # 计算观察中环境信息部分的起始位置
        agent_info_start = self.obs_dim - self.num_agents * self.agent_info_dim
        
        # 检查观察批次的形状和维度
        actual_obs_dim = obs_batch.size(1)
        if actual_obs_dim != self.obs_dim:
            # 处理维度不匹配情况，确保与网络输入兼容
            # 获取环境的局部观察部分（不包括智能体信息）
            local_obs_dim = (2 * 5 + 1) ** 2  # sensor_range=5时的局部观察维度
            if agent_info_start > actual_obs_dim or agent_info_start != local_obs_dim:
                # 调整agent_info_start为实际的局部观察维度
                agent_info_start = local_obs_dim
        
        # 观察编码（不包括智能体信息部分）
        if agent_info_start > obs_batch.size(1):
            # 如果观察维度小于预期，调整为实际维度
            obs_features = self.obs_encoder(obs_batch[:, :obs_batch.size(1)-self.num_agents*self.agent_info_dim])
        else:
            obs_features = self.obs_encoder(obs_batch[:, :agent_info_start])
        
        # 动作编码
        action_features = self.action_encoder(action_batch)
        
        # 假设我们知道每个智能体的动作（或者可以从全局状态中提取）
        # 在这里简化为所有智能体观察到的动作都相同
        all_actions = action_batch.unsqueeze(1).expand(-1, self.num_agents, -1)
        
        # 将智能体信息和动作结合
        agent_action_info = torch.cat([agent_info, all_actions], dim=2)
        
        # 智能体信息编码
        agent_features = self.agent_encoder(agent_action_info.view(batch_size * self.num_agents, -1))
        agent_features = agent_features.view(batch_size, self.num_agents, -1)
        
        # 创建查询、键和值
        # 将观察特征扩展为与智能体数量相同的副本
        query = obs_features.unsqueeze(1).expand(-1, self.num_agents, -1)
        key = agent_features
        value = agent_features
        
        # 应用注意力机制
        attn_output = self.attention(query, key, value)
        
        # 提取自身的注意力输出 (假设自身是第一个智能体)
        self_attn = attn_output[:, 0, :]
        
        # 合并特征
        combined_features = torch.cat([obs_features, self_attn], dim=1)
        
        # 计算Q值
        q_value = self.q_network(combined_features)
        
        return q_value 