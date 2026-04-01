import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any, Optional
from tqdm import tqdm
import time
import logging

from src.maddpg.maddpg_agent import MADDPGAgent
from src.utils.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from src.env.lmapf_env import LMAPFEnv


class MADDPG:
    """MADDPG算法的主类，管理多个智能体的创建、训练和评估"""
    
    def __init__(self, 
                 env: LMAPFEnv,
                 num_agents: int,
                 state_dim: int,
                 action_dim: int,
                 hidden_dims: Tuple[int, int] = (400, 300),
                 actor_lr: float = 1e-4,
                 critic_lr: float = 1e-3,
                 gamma: float = 0.99,
                 tau: float = 0.01,
                 batch_size: int = 128,
                 buffer_size: int = 100000,
                 use_prioritized_replay: bool = True,
                 prioritized_replay_alpha: float = 0.6,
                 prioritized_replay_beta: float = 0.4,
                 device: torch.device = None,
                 log_dir: str = 'logs/training',
                 model_dir: str = 'models',
                 results_dir: str = 'results/plots'):
        """
        初始化MADDPG训练器
        
        参数:
            env: LMAPF环境实例
            num_agents: 智能体数量
            state_dim: 每个智能体的状态维度
            action_dim: 每个智能体的动作维度
            hidden_dims: 隐藏层维度
            actor_lr: Actor网络学习率
            critic_lr: Critic网络学习率
            gamma: 折扣因子
            tau: 软更新系数
            batch_size: 批量大小
            buffer_size: 回放缓冲区大小
            use_prioritized_replay: 是否使用优先级回放
            prioritized_replay_alpha: 优先级指数
            prioritized_replay_beta: 重要性采样指数
            device: 计算设备
            log_dir: 日志目录
            model_dir: 模型保存目录
            results_dir: 结果图表保存目录
        """
        # 环境和智能体设置
        self.env = env
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 训练参数
        self.batch_size = batch_size
        self.gamma = gamma
        self.tau = tau
        
        # 创建目录
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        self.log_dir = log_dir
        self.model_dir = model_dir
        self.results_dir = results_dir
        
        # 设置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, 'training.log')),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger('MADDPG')
        
        # 设置设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.logger.info(f"使用设备: {self.device}")
        
        # 创建智能体
        self.agents = [
            MADDPGAgent(
                agent_id=i,
                state_dim=state_dim,
                action_dim=action_dim,
                num_agents=num_agents,
                hidden_dims=hidden_dims,
                actor_lr=actor_lr,
                critic_lr=critic_lr,
                gamma=gamma,
                tau=tau,
                device=self.device
            )
            for i in range(num_agents)
        ]
        
        # 创建经验回放缓冲区
        self.use_prioritized_replay = use_prioritized_replay
        if use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=buffer_size,
                batch_size=batch_size,
                device=self.device,
                alpha=prioritized_replay_alpha,
                beta=prioritized_replay_beta
            )
        else:
            self.replay_buffer = ReplayBuffer(
                capacity=buffer_size,
                batch_size=batch_size,
                device=self.device
            )
        
        # 训练数据记录
        self.episode_rewards = []
        self.average_rewards = []
        self.success_rates = []
        self.average_steps = []
        self.collisions = []
    
    def train(self, 
             num_episodes: int = 10000,
             max_steps_per_episode: int = 100,
             print_interval: int = 10,
             save_interval: int = 100,
             eval_interval: int = 100,
             curriculum_learning: bool = True,
             curriculum_phases: int = 3,
             seed: int = 42):
        """
        训练MADDPG
        
        参数:
            num_episodes: 训练回合数
            max_steps_per_episode: 每回合最大步数
            print_interval: 打印间隔
            save_interval: 保存间隔
            eval_interval: 评估间隔
            curriculum_learning: 是否使用课程学习
            curriculum_phases: 课程学习的阶段数
            seed: 随机种子
        """
        # 设置随机种子
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        self.logger.info("开始训练 MADDPG")
        self.logger.info(f"智能体数量: {self.num_agents}")
        self.logger.info(f"状态维度: {self.state_dim}")
        self.logger.info(f"动作维度: {self.action_dim}")
        self.logger.info(f"使用优先级回放: {self.use_prioritized_replay}")
        
        if curriculum_learning:
            self.logger.info(f"使用课程学习，共{curriculum_phases}个阶段")
            self._curriculum_training(
                num_episodes=num_episodes, 
                max_steps_per_episode=max_steps_per_episode,
                print_interval=print_interval,
                save_interval=save_interval,
                eval_interval=eval_interval,
                phases=curriculum_phases
            )
        else:
            self._standard_training(
                num_episodes=num_episodes,
                max_steps_per_episode=max_steps_per_episode,
                print_interval=print_interval,
                save_interval=save_interval,
                eval_interval=eval_interval
            )
        
        # 训练结束后保存模型和绘制图表
        self.save_models()
        self.plot_results()
    
    def _standard_training(self, 
                          num_episodes: int,
                          max_steps_per_episode: int,
                          print_interval: int,
                          save_interval: int,
                          eval_interval: int):
        """标准训练过程"""
        
        for episode in tqdm(range(1, num_episodes + 1), desc="训练进度"):
            episode_reward = 0
            episode_start_time = time.time()
            
            # 重置环境
            states = self.env.reset()
            
            for step in range(max_steps_per_episode):
                # 各智能体选择动作
                actions = []
                for i, agent in enumerate(self.agents):
                    if i < len(states):  # 确保有足够的状态
                        action = agent.select_action(states[i], add_noise=True)
                        actions.append(action)
                    else:
                        self.logger.warning(f"状态数量不足: {len(states)}")
                        actions.append(0)  # 默认动作
                
                # 执行动作
                next_states, rewards, dones, info = self.env.step(actions)
                
                # 保存经验
                for i in range(self.num_agents):
                    self.replay_buffer.add(states[i], actions[i], rewards[i], next_states[i], dones[i])
                
                # 学习
                if len(self.replay_buffer) > self.batch_size:
                    self._learn()
                
                # 更新状态
                states = next_states
                episode_reward += sum(rewards)
                
                # 检查是否所有智能体都完成任务
                if all(dones):
                    break
            
            # 记录训练数据
            self.episode_rewards.append(episode_reward)
            
            # 计算平均奖励（过去10个回合）
            window_size = min(10, episode)
            avg_reward = sum(self.episode_rewards[-window_size:]) / window_size
            self.average_rewards.append(avg_reward)
            
            # 记录成功率和平均步数
            self.success_rates.append(info['success_rate'])
            self.average_steps.append(info['steps'])
            self.collisions.append(info['collisions'])
            
            episode_duration = time.time() - episode_start_time
            
            # 打印训练信息
            if episode % print_interval == 0:
                self.logger.info(
                    f"回合 {episode}/{num_episodes} | "
                    f"平均奖励: {avg_reward:.2f} | "
                    f"成功率: {info['success_rate']:.2f} | "
                    f"平均步数: {info['steps']:.1f} | "
                    f"碰撞次数: {info['collisions']} | "
                    f"持续时间: {episode_duration:.2f}s"
                )
            
            # 定期保存模型
            if episode % save_interval == 0:
                self.save_models(suffix=f"episode_{episode}")
            
            # 定期评估
            if episode % eval_interval == 0:
                self.evaluate(5)
        
        self.logger.info("训练完成")
    
    def _curriculum_training(self, 
                            num_episodes: int,
                            max_steps_per_episode: int,
                            print_interval: int,
                            save_interval: int,
                            eval_interval: int,
                            phases: int = 3):
        """课程学习训练过程"""
        
        # 计算每个阶段的回合数
        episodes_per_phase = num_episodes // phases
        
        # 初始环境参数
        initial_agents = max(3, self.num_agents // 3)  # 起始智能体数量，至少3个
        final_agents = self.num_agents
        
        initial_grid_size = max(7, self.env.grid_size // 2)  # 起始网格大小，至少7x7
        final_grid_size = self.env.grid_size
        
        initial_obstacle_density = self.env.obstacle_density / 2  # 起始障碍物密度
        final_obstacle_density = self.env.obstacle_density
        
        self.logger.info(f"课程学习初始设置 - 智能体: {initial_agents}, 网格大小: {initial_grid_size}x{initial_grid_size}, 障碍物密度: {initial_obstacle_density:.2f}")
        self.logger.info(f"课程学习最终设置 - 智能体: {final_agents}, 网格大小: {final_grid_size}x{final_grid_size}, 障碍物密度: {final_obstacle_density:.2f}")
        
        # 每个阶段的参数递增
        agent_increment = (final_agents - initial_agents) / phases
        grid_increment = (final_grid_size - initial_grid_size) / phases
        obstacle_increment = (final_obstacle_density - initial_obstacle_density) / phases
        
        # 当前环境参数
        current_agents = initial_agents
        current_grid_size = initial_grid_size
        current_obstacle_density = initial_obstacle_density
        
        # 重设环境
        self.env.reset_parameters(
            num_agents=int(current_agents),
            grid_size=int(current_grid_size),
            obstacle_density=current_obstacle_density
        )
        
        # 按阶段训练
        for phase in range(phases):
            phase_start = phase * episodes_per_phase + 1
            phase_end = (phase + 1) * episodes_per_phase if phase < phases - 1 else num_episodes
            
            self.logger.info(f"开始阶段 {phase+1}/{phases} (回合 {phase_start}-{phase_end})")
            self.logger.info(f"当前设置 - 智能体: {int(current_agents)}, 网格大小: {int(current_grid_size)}x{int(current_grid_size)}, 障碍物密度: {current_obstacle_density:.2f}")
            
            # 阶段内的训练
            for episode in tqdm(range(phase_start, phase_end + 1), desc=f"阶段 {phase+1}/{phases}"):
                episode_reward = 0
                episode_start_time = time.time()
                
                # 每过一定回合，微调环境参数
                if (episode - phase_start) % (episodes_per_phase // 3) == 0 and episode > phase_start:
                    # 阶段内的微调
                    sub_phase_progress = min(1.0, (episode - phase_start) / episodes_per_phase)
                    
                    current_agents = initial_agents + (phase + sub_phase_progress) * agent_increment
                    current_grid_size = initial_grid_size + (phase + sub_phase_progress) * grid_increment
                    current_obstacle_density = initial_obstacle_density + (phase + sub_phase_progress) * obstacle_increment
                    
                    # 重设环境
                    self.env.reset_parameters(
                        num_agents=int(current_agents),
                        grid_size=int(current_grid_size),
                        obstacle_density=current_obstacle_density
                    )
                    
                    self.logger.info(f"调整环境 - 智能体: {int(current_agents)}, 网格大小: {int(current_grid_size)}x{int(current_grid_size)}, 障碍物密度: {current_obstacle_density:.2f}")
                
                # 重置环境
                states = self.env.reset()
                
                for step in range(max_steps_per_episode):
                    # 各智能体选择动作
                    actions = []
                    for i, agent in enumerate(self.agents):
                        if i < len(states):  # 确保有足够的状态
                            action = agent.select_action(states[i], add_noise=True)
                            actions.append(action)
                        else:
                            actions.append(0)  # 默认动作
                    
                    # 执行动作
                    next_states, rewards, dones, info = self.env.step(actions)
                    
                    # 保存经验
                    for i in range(min(self.num_agents, len(states))):
                        self.replay_buffer.add(states[i], actions[i], rewards[i], next_states[i], dones[i])
                    
                    # 学习
                    if len(self.replay_buffer) > self.batch_size:
                        self._learn()
                    
                    # 更新状态
                    states = next_states
                    episode_reward += sum(rewards)
                    
                    # 检查是否所有智能体都完成任务
                    if all(dones):
                        break
                
                # 记录训练数据
                self.episode_rewards.append(episode_reward)
                
                # 计算平均奖励（过去10个回合）
                window_size = min(10, episode - phase_start + 1)
                avg_reward = sum(self.episode_rewards[-window_size:]) / window_size
                self.average_rewards.append(avg_reward)
                
                # 记录成功率和平均步数
                self.success_rates.append(info['success_rate'])
                self.average_steps.append(info['steps'])
                self.collisions.append(info['collisions'])
                
                episode_duration = time.time() - episode_start_time
                
                # 打印训练信息
                if episode % print_interval == 0:
                    self.logger.info(
                        f"回合 {episode}/{num_episodes} | "
                        f"平均奖励: {avg_reward:.2f} | "
                        f"成功率: {info['success_rate']:.2f} | "
                        f"平均步数: {info['steps']:.1f} | "
                        f"碰撞次数: {info['collisions']} | "
                        f"持续时间: {episode_duration:.2f}s"
                    )
                
                # 定期保存模型
                if episode % save_interval == 0:
                    self.save_models(suffix=f"episode_{episode}")
                
                # 定期评估
                if episode % eval_interval == 0:
                    self.evaluate(5)
            
            # 阶段结束，评估和保存
            self.logger.info(f"阶段 {phase+1}/{phases} 完成")
            self.evaluate(10)
            self.save_models(suffix=f"phase_{phase+1}")
            
            # 更新到下一阶段的参数
            if phase < phases - 1:
                current_agents = initial_agents + (phase + 1) * agent_increment
                current_grid_size = initial_grid_size + (phase + 1) * grid_increment
                current_obstacle_density = initial_obstacle_density + (phase + 1) * obstacle_increment
                
                # 重设环境
                self.env.reset_parameters(
                    num_agents=int(current_agents),
                    grid_size=int(current_grid_size),
                    obstacle_density=current_obstacle_density
                )
        
        # 最终设置
        self.env.reset_parameters(
            num_agents=final_agents,
            grid_size=final_grid_size,
            obstacle_density=final_obstacle_density
        )
        
        self.logger.info("课程学习训练完成")
    
    def _learn(self):
        """所有智能体进行学习"""
        
        if self.use_prioritized_replay:
            # 采样带有权重和索引的批次
            states, actions, rewards, next_states, dones, indices, weights = self.replay_buffer.sample()
            
            # 为每个智能体收集所有批次的状态和动作
            all_states = torch.cat([states for _ in range(self.num_agents)], dim=1)
            all_actions = torch.cat([actions.float().unsqueeze(-1) for _ in range(self.num_agents)], dim=1)
            all_next_states = torch.cat([next_states for _ in range(self.num_agents)], dim=1)
            
            # 学习并获取TD误差
            td_errors = []
            for i, agent in enumerate(self.agents):
                if i < len(states):  # 确保有足够的状态
                    td_error = agent.learn(
                        experiences=(states, actions, rewards, next_states, dones),
                        all_states=all_states,
                        all_actions=all_actions,
                        all_next_states=all_next_states,
                        all_agents=self.agents,
                        weights=weights
                    )
                    td_errors.append(td_error)
            
            # 更新优先级
            if td_errors:
                self.replay_buffer.update_priorities(indices, np.mean(td_errors))
        else:
            # 普通采样
            states, actions, rewards, next_states, dones = self.replay_buffer.sample()
            
            # 为每个智能体收集所有批次的状态和动作
            all_states = torch.cat([states for _ in range(self.num_agents)], dim=1)
            all_actions = torch.cat([actions.float().unsqueeze(-1) for _ in range(self.num_agents)], dim=1)
            all_next_states = torch.cat([next_states for _ in range(self.num_agents)], dim=1)
            
            # 学习
            for i, agent in enumerate(self.agents):
                if i < len(states):  # 确保有足够的状态
                    agent.learn(
                        experiences=(states, actions, rewards, next_states, dones),
                        all_states=all_states,
                        all_actions=all_actions,
                        all_next_states=all_next_states,
                        all_agents=self.agents
                    )
    
    def evaluate(self, 
                num_episodes: int = 5, 
                render: bool = False,
                save_render_path: Optional[str] = None) -> Dict[str, float]:
        """
        评估当前智能体性能
        
        参数:
            num_episodes: 评估的回合数
            render: 是否渲染环境
            save_render_path: 保存渲染结果的路径前缀
            
        返回:
            评估结果字典
        """
        self.logger.info(f"开始评估 ({num_episodes} 回合)")
        
        total_rewards = []
        success_rates = []
        step_counts = []
        collision_counts = []
        
        for episode in range(num_episodes):
            episode_reward = 0
            
            states = self.env.reset()
            
            if render:
                self.env.render()
                if save_render_path:
                    self.env.save_render(f"{save_render_path}_episode{episode}_step0.png")
            
            for step in range(self.env.max_steps):
                # 各智能体选择动作（无噪声）
                actions = []
                for i, agent in enumerate(self.agents):
                    if i < len(states):
                        action = agent.select_action(states[i], add_noise=False, training=False)
                        actions.append(action)
                    else:
                        actions.append(0)
                
                # 执行动作
                next_states, rewards, dones, info = self.env.step(actions)
                
                if render:
                    self.env.render()
                    if save_render_path:
                        self.env.save_render(f"{save_render_path}_episode{episode}_step{step+1}.png")
                
                # 更新状态
                states = next_states
                episode_reward += sum(rewards)
                
                # 检查是否完成
                if all(dones):
                    break
            
            # 记录评估数据
            total_rewards.append(episode_reward)
            success_rates.append(info['success_rate'])
            step_counts.append(info['steps'])
            collision_counts.append(info['collisions'])
        
        # 计算平均结果
        avg_reward = sum(total_rewards) / num_episodes
        avg_success_rate = sum(success_rates) / num_episodes
        avg_steps = sum(step_counts) / num_episodes
        avg_collisions = sum(collision_counts) / num_episodes
        
        self.logger.info(
            f"评估结果 | 平均奖励: {avg_reward:.2f} | "
            f"平均成功率: {avg_success_rate:.2f} | "
            f"平均步数: {avg_steps:.1f} | "
            f"平均碰撞: {avg_collisions:.1f}"
        )
        
        return {
            'reward': avg_reward,
            'success_rate': avg_success_rate,
            'steps': avg_steps,
            'collisions': avg_collisions
        }
    
    def save_models(self, suffix: str = ""):
        """
        保存所有智能体的模型
        
        参数:
            suffix: 文件名后缀
        """
        path_prefix = os.path.join(self.model_dir, f"maddpg_{suffix if suffix else 'final'}")
        for agent in self.agents:
            agent.save_models(path_prefix)
        self.logger.info(f"模型已保存到 {path_prefix}")
    
    def load_models(self, suffix: str = ""):
        """
        加载所有智能体的模型
        
        参数:
            suffix: 文件名后缀
        """
        path_prefix = os.path.join(self.model_dir, f"maddpg_{suffix if suffix else 'final'}")
        for agent in self.agents:
            agent.load_models(path_prefix)
        self.logger.info(f"模型已从 {path_prefix} 加载")
    
    def plot_results(self):
        """绘制训练结果图表并保存"""
        
        # 创建图表目录
        os.makedirs(self.results_dir, exist_ok=True)
        
        # 创建多个子图
        fig, axs = plt.subplots(2, 2, figsize=(20, 15))
        
        # 绘制奖励图
        axs[0, 0].plot(self.episode_rewards, alpha=0.3, label='每回合奖励')
        axs[0, 0].plot(self.average_rewards, linewidth=2, label='平均奖励')
        axs[0, 0].set_xlabel('回合')
        axs[0, 0].set_ylabel('奖励')
        axs[0, 0].set_title('训练奖励')
        axs[0, 0].legend()
        axs[0, 0].grid(True)
        
        # 绘制成功率图
        axs[0, 1].plot(self.success_rates, linewidth=2)
        axs[0, 1].set_xlabel('回合')
        axs[0, 1].set_ylabel('成功率')
        axs[0, 1].set_title('智能体成功率')
        axs[0, 1].grid(True)
        
        # 绘制平均步数图
        axs[1, 0].plot(self.average_steps, linewidth=2)
        axs[1, 0].set_xlabel('回合')
        axs[1, 0].set_ylabel('步数')
        axs[1, 0].set_title('平均步数')
        axs[1, 0].grid(True)
        
        # 绘制碰撞次数图
        axs[1, 1].plot(self.collisions, linewidth=2)
        axs[1, 1].set_xlabel('回合')
        axs[1, 1].set_ylabel('碰撞次数')
        axs[1, 1].set_title('碰撞次数')
        axs[1, 1].grid(True)
        
        # 调整布局并保存
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'training_results.png'))
        plt.close()
        
        # 保存数据
        data = {
            'episode_rewards': self.episode_rewards,
            'average_rewards': self.average_rewards,
            'success_rates': self.success_rates,
            'average_steps': self.average_steps,
            'collisions': self.collisions
        }
        
        np.save(os.path.join(self.results_dir, 'training_data.npy'), data)
        self.logger.info(f"训练结果已保存到 {self.results_dir}")
    
    def demo(self, 
            num_episodes: int = 3,
            save_path: Optional[str] = None):
        """
        演示当前策略的效果
        
        参数:
            num_episodes: 演示的回合数
            save_path: 保存渲染图像的路径前缀
        """
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
        self.evaluate(num_episodes, render=True, save_render_path=save_path) 