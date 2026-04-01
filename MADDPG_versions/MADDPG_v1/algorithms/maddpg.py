import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from typing import List, Dict, Tuple, Optional, Union, Any
import os
import copy
from tqdm import tqdm

from models.networks import Actor, Critic, AttentionActor, AttentionCritic
from buffer.priority_buffer import MultiAgentReplayBuffer

class MADDPG:
    """
    Multi-Agent Deep Deterministic Policy Gradient (MADDPG)算法实现
    
    特点:
    - 集中式训练，分散式执行
    - 支持离散和连续动作空间
    - 支持优先经验回放
    - 支持注意力机制
    - 支持层次化决策系统
    """
    
    def __init__(
        self,
        env_info: Dict,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        tau: float = 0.01,
        batch_size: int = 1024,
        buffer_size: int = 1_000_000,
        use_priority: bool = True,
        use_attention: bool = True,
        use_hierarchical: bool = True,
        hidden_dims: List[int] = [256, 256],
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        models_dir: str = "./models"
    ):
        """
        初始化MADDPG算法
        
        参数:
            env_info: 环境信息，包含智能体数量、观察和动作空间等
            actor_lr: Actor网络学习率
            critic_lr: Critic网络学习率
            gamma: 折扣因子
            tau: 目标网络软更新参数
            batch_size: 批次大小
            buffer_size: 经验回放缓冲区大小
            use_priority: 是否使用优先经验回放
            use_attention: 是否使用注意力机制
            use_hierarchical: 是否使用层次化决策系统（仅在use_attention=True时有效）
            hidden_dims: 隐藏层维度列表
            device: 训练设备
            models_dir: 模型保存目录
        """
        self.env_info = env_info
        self.n_agents = env_info['num_agents']
        self.obs_dim = env_info['obs_shape']
        self.action_dim = env_info['action_dim']
        self.discrete_action = env_info['discrete_action']
        
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.use_priority = use_priority
        self.use_attention = use_attention
        self.use_hierarchical = use_hierarchical
        self.hidden_dims = hidden_dims
        self.device = device
        self.models_dir = models_dir
        
        # 创建模型目录
        os.makedirs(models_dir, exist_ok=True)
        
        # 初始化智能体的网络
        self._init_agents()
        
        # 初始化经验回放缓冲区
        self.memory = MultiAgentReplayBuffer(
            capacity=buffer_size,
            num_agents=self.n_agents,
            use_priority=use_priority
        )
        
        # 用于噪声生成的参数
        self.exploration_noise = 0.1
        
        # 记录训练信息
        self.train_info = {
            'actor_loss': [],
            'critic_loss': [],
            'rewards': []
        }
    
    def _init_agents(self):
        """初始化所有智能体的网络"""
        self.actors = []
        self.critics = []
        self.target_actors = []
        self.target_critics = []
        self.actor_optimizers = []
        self.critic_optimizers = []
        
        # 创建每个智能体的网络
        for i in range(self.n_agents):
            # 确定使用的网络类型
            if self.use_attention:
                actor = AttentionActor(
                    obs_dim=self.obs_dim,
                    action_dim=self.action_dim,
                    num_agents=self.n_agents,
                    hidden_dims=self.hidden_dims,
                    use_hierarchical=self.use_hierarchical
                ).to(self.device)
                
                critic = AttentionCritic(
                    obs_dim=self.obs_dim,
                    action_dim=self.action_dim,
                    num_agents=self.n_agents,
                    hidden_dims=self.hidden_dims
                ).to(self.device)
            else:
                actor = Actor(
                    obs_dim=self.obs_dim,
                    action_dim=self.action_dim,
                    hidden_dims=self.hidden_dims,
                    output_activation=None if self.discrete_action else torch.nn.Tanh()
                ).to(self.device)
                
                critic = Critic(
                    obs_dim=self.obs_dim,
                    action_dim=self.action_dim,
                    hidden_dims=self.hidden_dims
                ).to(self.device)
            
            # 创建目标网络（初始参数与主网络相同）
            target_actor = copy.deepcopy(actor)
            target_critic = copy.deepcopy(critic)
            
            # 冻结目标网络参数，无需计算梯度
            for param in target_actor.parameters():
                param.requires_grad = False
            for param in target_critic.parameters():
                param.requires_grad = False
                
            # 创建优化器
            actor_optimizer = optim.Adam(actor.parameters(), lr=self.actor_lr)
            critic_optimizer = optim.Adam(critic.parameters(), lr=self.critic_lr)
            
            # 添加到列表中
            self.actors.append(actor)
            self.critics.append(critic)
            self.target_actors.append(target_actor)
            self.target_critics.append(target_critic)
            self.actor_optimizers.append(actor_optimizer)
            self.critic_optimizers.append(critic_optimizer)
    
    def choose_action(self, obs_batch, evaluation=False):
        """
        根据观察选择动作
        
        参数:
            obs_batch: 观察批次，每个智能体一个
            evaluation: 是否是评估模式（不添加噪声）
            
        返回:
            actions: 动作列表，每个智能体一个
        """
        actions = []
        
        for i, obs in enumerate(obs_batch):
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            
            # 使用相应的Actor网络计算动作
            self.actors[i].eval()  # 设置为评估模式
            with torch.no_grad():
                action = self.actors[i](obs_tensor).squeeze().cpu().numpy()
            self.actors[i].train()  # 恢复为训练模式
            
            # 对于离散动作空间，转换为one-hot编码
            if self.discrete_action:
                # 如果是评估模式，选择概率最高的动作
                if evaluation:
                    action = np.argmax(action)
                else:
                    # 在训练模式下，添加噪声并按概率采样
                    if np.random.random() < self.exploration_noise:
                        action = np.random.choice(self.action_dim)
                    else:
                        action = np.argmax(action)
            else:
                # 连续动作空间，添加噪声
                if not evaluation:
                    noise = np.random.normal(0, self.exploration_noise, size=action.shape)
                    action = np.clip(action + noise, -1.0, 1.0)
            
            actions.append(action)
        
        return actions
    
    def store_transition(self, obs, global_state, actions, rewards, next_obs, next_global_state, dones, errors=None):
        """
        存储经验到缓冲区
        
        参数:
            obs: 观察列表，每个智能体一个
            global_state: 全局状态
            actions: 动作列表，每个智能体一个
            rewards: 奖励列表，每个智能体一个
            next_obs: 下一观察列表，每个智能体一个
            next_global_state: 下一全局状态
            dones: 终止标志列表，每个智能体一个
            errors: TD误差列表，用于优先级计算（可选）
        """
        self.memory.add(obs, global_state, actions, rewards, next_obs, next_global_state, dones, errors)
    
    def learn(self):
        """从经验回放缓冲区中学习"""
        # 检查是否有足够的样本
        if len(self.memory) < self.batch_size:
            return
        
        # 从缓冲区采样
        batch, indices, importance_weights = self.memory.sample(self.batch_size)
        
        # 如果采样失败（缓冲区中样本不足）
        if batch is None:
            return
            
        # 解包批次
        obs_batch, global_state_batch, action_batch, reward_batch, next_obs_batch, next_global_state_batch, done_batch = batch
        
        # 计算每个智能体的目标Q值
        target_q_values = []
        td_errors = []
        
        for agent_idx in range(self.n_agents):
            # 将numpy数组转换为torch张量
            obs = torch.FloatTensor(np.array(obs_batch)[agent_idx]).to(self.device)
            next_obs = torch.FloatTensor(np.array(next_obs_batch)[agent_idx]).to(self.device)
            action = torch.FloatTensor(np.array(action_batch)[agent_idx]).to(self.device)
            reward = torch.FloatTensor(np.array(reward_batch)[agent_idx]).unsqueeze(1).to(self.device)
            done = torch.FloatTensor(np.array(done_batch)[agent_idx]).unsqueeze(1).to(self.device)
            
            if importance_weights is not None:
                importance_weights_tensor = torch.FloatTensor(importance_weights).unsqueeze(1).to(self.device)
            
            # 对于离散动作，转换为one-hot编码
            if self.discrete_action:
                action_onehot = torch.zeros(action.size(0), self.action_dim).to(self.device)
                action_onehot.scatter_(1, action.long().unsqueeze(1), 1)
                action = action_onehot
            
            # 计算当前Q值
            current_q = self.critics[agent_idx](obs, action)
            
            # 计算下一个状态的目标动作
            with torch.no_grad():
                target_actions = []
                for target_actor, next_agent_obs in zip(self.target_actors, next_obs_batch):
                    next_agent_obs_tensor = torch.FloatTensor(next_agent_obs).to(self.device)
                    target_action = target_actor(next_agent_obs_tensor)
                    
                    # 如果是离散动作空间，转换为one-hot编码
                    if self.discrete_action:
                        target_action = torch.argmax(target_action, dim=1)
                        target_action_onehot = torch.zeros(target_action.size(0), self.action_dim).to(self.device)
                        target_action_onehot.scatter_(1, target_action.unsqueeze(1), 1)
                        target_action = target_action_onehot
                    
                    target_actions.append(target_action)
                
                # 使用目标Critic计算目标Q值
                target_q = self.target_critics[agent_idx](next_obs, target_actions[agent_idx])
                
                # 计算目标值
                target_value = reward + (1 - done) * self.gamma * target_q
            
            # 计算TD误差，用于优先经验回放
            with torch.no_grad():
                td_error = torch.abs(current_q - target_value).cpu().numpy()
                td_errors.append(td_error)
            
            # 计算Critic损失
            critic_loss = F.mse_loss(current_q, target_value)
            
            # 如果使用优先经验回放，乘以重要性权重
            if self.use_priority and importance_weights is not None:
                critic_loss = (critic_loss * importance_weights_tensor).mean()
            
            # 优化Critic
            self.critic_optimizers[agent_idx].zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critics[agent_idx].parameters(), 1.0)
            self.critic_optimizers[agent_idx].step()
            
            # 计算Actor损失
            # 重新获取当前观察的动作，用于计算Actor梯度
            current_actions = self.actors[agent_idx](obs)
            if self.discrete_action:
                actor_loss = -self.critics[agent_idx](obs, F.gumbel_softmax(current_actions, hard=True)).mean()
            else:
                actor_loss = -self.critics[agent_idx](obs, current_actions).mean()
            
            # 优化Actor
            self.actor_optimizers[agent_idx].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[agent_idx].parameters(), 1.0)
            self.actor_optimizers[agent_idx].step()
            
            # 记录训练信息
            self.train_info['actor_loss'].append(actor_loss.item())
            self.train_info['critic_loss'].append(critic_loss.item())
            
            # 软更新目标网络
            self._soft_update_target_network(self.actors[agent_idx], self.target_actors[agent_idx])
            self._soft_update_target_network(self.critics[agent_idx], self.target_critics[agent_idx])
        
        # 更新优先级
        if self.use_priority:
            self.memory.update_priorities(indices, td_errors)
    
    def _soft_update_target_network(self, source_net, target_net):
        """
        软更新目标网络
        
        参数:
            source_net: 源网络（评估网络）
            target_net: 目标网络
        """
        for target_param, source_param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(
                (1 - self.tau) * target_param.data + self.tau * source_param.data
            )
    
    def save_models(self, episode=None):
        """
        保存模型
        
        参数:
            episode: 当前训练轮次（可选）
        """
        suffix = f"_ep{episode}" if episode is not None else ""
        
        for i, (actor, critic) in enumerate(zip(self.actors, self.critics)):
            torch.save(
                actor.state_dict(),
                os.path.join(self.models_dir, f"actor_{i}{suffix}.pt")
            )
            torch.save(
                critic.state_dict(),
                os.path.join(self.models_dir, f"critic_{i}{suffix}.pt")
            )
    
    def load_models(self, episode=None):
        """
        加载模型
        
        参数:
            episode: 要加载的训练轮次（可选）
        """
        suffix = f"_ep{episode}" if episode is not None else ""
        
        for i in range(self.n_agents):
            actor_path = os.path.join(self.models_dir, f"actor_{i}{suffix}.pt")
            critic_path = os.path.join(self.models_dir, f"critic_{i}{suffix}.pt")
            
            if os.path.exists(actor_path) and os.path.exists(critic_path):
                self.actors[i].load_state_dict(torch.load(actor_path, map_location=self.device))
                self.critics[i].load_state_dict(torch.load(critic_path, map_location=self.device))
                self.target_actors[i] = copy.deepcopy(self.actors[i])
                self.target_critics[i] = copy.deepcopy(self.critics[i])
            else:
                print(f"Model files for agent {i} at episode {episode} not found.")
    
    def train(self, env, n_episodes=10000, max_steps=None, eval_interval=100, save_interval=1000):
        """
        训练MADDPG智能体
        
        参数:
            env: 环境
            n_episodes: 训练轮次数
            max_steps: 每轮最大步数（如果为None则使用环境的max_episode_steps）
            eval_interval: 评估间隔
            save_interval: 保存模型间隔
            
        返回:
            train_info: 训练信息，包含损失和奖励
        """
        max_steps = max_steps or env.unwrapped.max_episode_steps
        
        # 记录每个episode的总奖励
        episode_rewards = []
        best_eval_reward = float('-inf')
        
        for episode in tqdm(range(1, n_episodes + 1), desc="Training"):
            # 重置环境
            obs, global_state, info = env.reset()
            episode_reward = 0
            
            # 逐步交互
            for step in range(max_steps):
                # 选择动作
                actions = self.choose_action(obs)
                
                # 执行动作
                next_obs, next_global_state, rewards, dones, truncated, info = env.step(actions)
                
                # 存储经验
                self.store_transition(obs, global_state, actions, rewards, next_obs, next_global_state, dones)
                
                # 更新
                self.learn()
                
                # 更新状态
                obs = next_obs
                global_state = next_global_state
                
                # 累加奖励
                episode_reward += sum(rewards) / self.n_agents
                
                # 如果所有智能体都结束，提前终止
                if all(dones) or truncated:
                    break
            
            # 记录本轮奖励
            episode_rewards.append(episode_reward)
            self.train_info['rewards'].append(episode_reward)
            
            tqdm.write(f"Episode {episode}: Reward = {episode_reward:.2f}")
            
            # 定期评估
            if episode % eval_interval == 0:
                eval_reward = self.evaluate(env, n_episodes=5)
                tqdm.write(f"Evaluation at episode {episode}: Reward = {eval_reward:.2f}")
                
                # 如果表现更好，保存最佳模型
                if eval_reward > best_eval_reward:
                    best_eval_reward = eval_reward
                    self.save_models(episode="best")
            
            # 定期保存模型
            if episode % save_interval == 0:
                self.save_models(episode=episode)
        
        # 保存最终模型
        self.save_models()
        
        return self.train_info
    
    def evaluate(self, env, n_episodes=10, render=False):
        """
        评估MADDPG智能体
        
        参数:
            env: 环境
            n_episodes: 评估轮次数
            render: 是否渲染
            
        返回:
            avg_reward: 平均奖励
        """
        total_rewards = []
        
        for episode in range(n_episodes):
            obs, global_state, info = env.reset()
            episode_reward = 0
            done = False
            truncated = False
            
            while not (done or truncated):
                if render:
                    env.render()
                
                # 选择动作（评估模式）
                actions = self.choose_action(obs, evaluation=True)
                
                # 执行动作
                next_obs, next_global_state, rewards, dones, truncated, info = env.step(actions)
                
                # 更新状态
                obs = next_obs
                global_state = next_global_state
                
                # 累加奖励
                episode_reward += sum(rewards) / self.n_agents
                
                # 检查是否结束
                done = all(dones)
            
            total_rewards.append(episode_reward)
        
        avg_reward = sum(total_rewards) / n_episodes
        return avg_reward


class CurriculumMADDPG(MADDPG):
    """
    基于课程学习的MADDPG智能体
    从简单场景逐步过渡到复杂场景
    """
    
    def __init__(
        self,
        env_info: Dict,
        min_difficulty: int = 1,
        max_difficulty: int = 5,
        difficulty_step: float = 0.2,
        difficulty_threshold: float = 0.7,
        eval_episodes: int = 5,
        **kwargs
    ):
        """
        初始化课程学习MADDPG
        
        参数:
            env_info: 环境信息
            min_difficulty: 最低难度级别
            max_difficulty: 最高难度级别
            difficulty_step: 难度增加步长
            difficulty_threshold: 提高难度的性能阈值（0-1之间，表示成功率）
            eval_episodes: 每个评估阶段的episode数量
            **kwargs: 传递给MADDPG的参数
        """
        super().__init__(env_info, **kwargs)
        
        self.current_difficulty = min_difficulty
        self.min_difficulty = min_difficulty
        self.max_difficulty = max_difficulty
        self.difficulty_step = difficulty_step
        self.difficulty_threshold = difficulty_threshold
        self.eval_episodes = eval_episodes
    
    def train_curriculum(self, env, n_episodes_per_level=2000, max_steps=None, eval_interval=100, save_interval=1000):
        """
        进行课程学习训练
        
        参数:
            env: 环境对象，必须有set_difficulty方法
            n_episodes_per_level: 每个难度级别的训练轮次
            max_steps: 每轮最大步数
            eval_interval: 评估间隔
            save_interval: 保存模型间隔
            
        返回:
            train_info: 训练信息
        """
        self.train_info = {
            'actor_loss': [],
            'critic_loss': [],
            'rewards': [],
            'difficulty_history': []
        }
        
        # 从最低难度开始
        current_difficulty = self.min_difficulty
        env.unwrapped.difficulty_level = current_difficulty
        
        while current_difficulty <= self.max_difficulty:
            print(f"\n--- Training at difficulty level {current_difficulty:.1f} ---")
            
            # 记录当前难度
            self.train_info['difficulty_history'].append(current_difficulty)
            
            # 在当前难度下训练
            super().train(env, n_episodes=n_episodes_per_level, max_steps=max_steps, 
                         eval_interval=eval_interval, save_interval=save_interval)
            
            # 评估在当前难度下的表现
            success_rate = self._evaluate_success_rate(env)
            print(f"Performance at difficulty {current_difficulty:.1f}: Success rate = {success_rate:.2f}")
            
            # 如果表现良好，增加难度
            if success_rate >= self.difficulty_threshold:
                current_difficulty = min(current_difficulty + self.difficulty_step, self.max_difficulty)
                env.unwrapped.difficulty_level = current_difficulty
                print(f"Difficulty increased to {current_difficulty:.1f}")
            else:
                print(f"Performance below threshold. Continuing at difficulty {current_difficulty:.1f}")
        
        print("\n--- Curriculum training completed ---")
        return self.train_info
    
    def _evaluate_success_rate(self, env):
        """
        评估当前智能体在给定难度下的成功率
        
        参数:
            env: 环境对象
            
        返回:
            success_rate: 成功率 (0-1)
        """
        total_tasks = 0
        completed_tasks = 0
        
        for _ in range(self.eval_episodes):
            obs, global_state, info = env.reset()
            done = False
            truncated = False
            
            initial_active_agents = env.unwrapped.num_agents
            episode_completed_tasks = 0
            
            while not (done or truncated):
                # 选择动作（评估模式）
                actions = self.choose_action(obs, evaluation=True)
                
                # 执行动作
                next_obs, next_global_state, rewards, dones, truncated, info = env.step(actions)
                
                # 更新状态
                obs = next_obs
                global_state = next_global_state
                
                # 检查是否结束
                done = all(dones)
                
                # 累计完成的任务数
                if 'completed_tasks' in info:
                    episode_completed_tasks = info['completed_tasks']
            
            # 总任务数可以近似为：初始智能体数 + 每个智能体至少应该完成一个任务
            # 这是一个保守估计，适应终身MAPF环境
            total_tasks += initial_active_agents
            completed_tasks += episode_completed_tasks
        
        success_rate = completed_tasks / (total_tasks + 1e-6)
        return success_rate 