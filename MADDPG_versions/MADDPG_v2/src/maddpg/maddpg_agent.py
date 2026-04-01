import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import List, Tuple, Dict, Any, Optional

from src.models.networks import Actor, Critic
from src.utils.replay_buffer import ReplayBuffer


class MADDPGAgent:
    """MADDPG中的单个智能体"""
    
    def __init__(self, 
                 agent_id: int,
                 state_dim: int, 
                 action_dim: int,
                 num_agents: int,
                 hidden_dims: Tuple[int, int] = (400, 300),
                 actor_lr: float = 1e-4,
                 critic_lr: float = 1e-3,
                 gamma: float = 0.99,
                 tau: float = 0.01,
                 device: torch.device = torch.device("cpu")):
        """
        初始化MADDPG智能体
        
        参数:
            agent_id: 智能体ID
            state_dim: 状态空间维度
            action_dim: 动作空间维度
            num_agents: 环境中的智能体数量
            hidden_dims: 隐藏层维度
            actor_lr: Actor网络学习率
            critic_lr: Critic网络学习率
            gamma: 折扣因子
            tau: 软更新系数
            device: 计算设备
        """
        self.agent_id = agent_id
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.num_agents = num_agents
        self.gamma = gamma
        self.tau = tau
        self.device = device
        
        # 创建Actor网络
        self.actor_local = Actor(state_dim, action_dim, hidden_dims).to(device)
        self.actor_target = Actor(state_dim, action_dim, hidden_dims).to(device)
        
        # 创建Critic网络
        self.critic_local = Critic(state_dim, action_dim, num_agents, hidden_dims).to(device)
        self.critic_target = Critic(state_dim, action_dim, num_agents, hidden_dims).to(device)
        
        # 复制参数到目标网络
        self._hard_update(self.actor_local, self.actor_target)
        self._hard_update(self.critic_local, self.critic_target)
        
        # 创建优化器
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(), lr=critic_lr)
        
        # 噪声
        self.exploration_noise = 0.1
    
    def select_action(self, state: np.ndarray, add_noise: bool = True, 
                      training: bool = True) -> int:
        """
        根据状态选择动作
        
        参数:
            state: 当前状态
            add_noise: 是否添加噪声以进行探索
            training: 是否处于训练模式
            
        返回:
            action: 选择的动作索引
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        self.actor_local.eval()  # 设置为评估模式
        with torch.no_grad():
            action_probs = self.actor_local(state_tensor).squeeze(0).cpu().numpy()
        
        if training:
            self.actor_local.train()  # 恢复训练模式
        
        # 添加噪声
        if add_noise and training:
            noise = np.random.normal(0, self.exploration_noise, size=self.action_dim)
            action_probs = np.clip(action_probs + noise, 0, 1)
            
            # 重新归一化概率
            action_probs = action_probs / np.sum(action_probs)
        
        # 根据概率分布选择动作
        if training and np.random.random() < 0.1:
            # 随机探索
            action = np.random.choice(self.action_dim)
        else:
            # 根据策略选择
            action = np.random.choice(self.action_dim, p=action_probs)
        
        return action
    
    def learn(self, 
             experiences: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
             all_states: torch.Tensor,
             all_actions: torch.Tensor,
             all_next_states: torch.Tensor,
             all_agents: List["MADDPGAgent"],
             weights: Optional[torch.Tensor] = None) -> float:
        """
        从经验中学习
        
        参数:
            experiences: (states, actions, rewards, next_states, dones)当前智能体的经验样本
            all_states: 所有智能体的状态拼接
            all_actions: 所有智能体的动作拼接
            all_next_states: 所有智能体的下一状态拼接
            all_agents: 所有智能体的列表
            weights: 优先级回放的重要性权重（若使用优先级回放）
            
        返回:
            critic_loss: Critic的损失值
        """
        states, actions, rewards, next_states, dones = experiences
        
        # -------------------- 更新Critic -------------------- #
        
        # 计算目标动作
        all_next_actions = []
        for agent in all_agents:
            agent_next_states = next_states if agent.agent_id == self.agent_id else all_next_states
            agent_next_actions = agent.actor_target(agent_next_states)
            all_next_actions.append(agent_next_actions)
        
        all_next_actions = torch.cat(all_next_actions, dim=1)
        
        # 计算目标Q值
        target_Q = self.critic_target(all_next_states, all_next_actions)
        target_Q = rewards + (self.gamma * target_Q * (1 - dones))
        
        # 计算当前Q值
        current_Q = self.critic_local(all_states, all_actions)
        
        # 使用重要性采样权重（如果提供）
        if weights is not None:
            # 计算TD误差
            td_errors = torch.abs(current_Q - target_Q.detach()).cpu().numpy()
            # 应用权重到损失
            critic_loss = (weights * F.mse_loss(current_Q, target_Q.detach(), reduction='none')).mean()
        else:
            critic_loss = F.mse_loss(current_Q, target_Q.detach())
        
        # 优化Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), 1.0)  # 梯度裁剪
        self.critic_optimizer.step()
        
        # -------------------- 更新Actor -------------------- #
        
        # 当前智能体的预测动作
        predicted_actions = self.actor_local(states)
        
        # 将当前智能体的预测动作与其他智能体的动作组合
        all_actions_pred = []
        action_idx = 0
        
        for agent_idx, agent in enumerate(all_agents):
            if agent_idx == self.agent_id:
                all_actions_pred.append(predicted_actions)
            else:
                # 这里假设actions已经是按照智能体ID顺序排列的
                agent_actions = actions if agent_idx == self.agent_id else all_actions[:, action_idx*self.action_dim:(action_idx+1)*self.action_dim]
                all_actions_pred.append(agent_actions)
                action_idx += 1
        
        all_actions_pred = torch.cat(all_actions_pred, dim=1)
        
        # 计算策略梯度
        actor_loss = -self.critic_local(all_states, all_actions_pred).mean()
        
        # 优化Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_local.parameters(), 1.0)  # 梯度裁剪
        self.actor_optimizer.step()
        
        # 软更新目标网络
        self._soft_update(self.critic_local, self.critic_target)
        self._soft_update(self.actor_local, self.actor_target)
        
        return critic_loss.item()
    
    def _soft_update(self, local_model, target_model):
        """
        使用软更新方式更新目标网络参数:
        θ_target = τ * θ_local + (1 - τ) * θ_target
        
        参数:
            local_model: 本地网络模型
            target_model: 目标网络模型
        """
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(self.tau * local_param.data + (1.0 - self.tau) * target_param.data)
    
    def _hard_update(self, local_model, target_model):
        """
        硬更新目标网络参数，直接复制本地网络的参数
        
        参数:
            local_model: 本地网络模型
            target_model: 目标网络模型
        """
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(local_param.data)
    
    def save_models(self, path_prefix: str):
        """
        保存模型
        
        参数:
            path_prefix: 保存路径前缀
        """
        torch.save(self.actor_local.state_dict(), f"{path_prefix}_actor_agent{self.agent_id}.pth")
        torch.save(self.critic_local.state_dict(), f"{path_prefix}_critic_agent{self.agent_id}.pth")
    
    def load_models(self, path_prefix: str):
        """
        加载模型
        
        参数:
            path_prefix: 保存路径前缀
        """
        self.actor_local.load_state_dict(torch.load(f"{path_prefix}_actor_agent{self.agent_id}.pth"))
        self.critic_local.load_state_dict(torch.load(f"{path_prefix}_critic_agent{self.agent_id}.pth"))
        
        # 复制参数到目标网络
        self._hard_update(self.actor_local, self.actor_target)
        self._hard_update(self.critic_local, self.critic_target) 