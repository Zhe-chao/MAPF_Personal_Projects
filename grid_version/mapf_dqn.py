import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import os
from pogema import pogema_v0, GridConfig
import time

# 定义DQN网络
class DQN(nn.Module):
    def __init__(self, input_channels, input_size, output_size):
        super(DQN, self).__init__()
        
        # 简化卷积网络结构
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )
        
        # 减小全连接层
        self.conv_output_size = 32 * input_size * input_size
        self.fc = nn.Sequential(
            nn.Linear(self.conv_output_size, 128),
            nn.ReLU(),
            nn.Linear(128, output_size)
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        if len(x.shape) == 3:
            x = x.unsqueeze(0)
        x = x.float()
        x = x / 255.0 if x.max() > 1.0 else x
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# 定义经验回放缓冲区
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)

def save_model(model, path):
    """保存模型"""
    torch.save(model.state_dict(), path)

def load_model(model, path):
    """加载模型"""
    model.load_state_dict(torch.load(path))
    model.eval()
    return model

# 动作映射
ACTIONS = {
    0: (0, 0),   # 不动
    1: (-1, 0),  # 上
    2: (1, 0),   # 下
    3: (0, -1),  # 左
    4: (0, 1)    # 右
}

def calculate_custom_reward(env, agent_id, action, old_pos, new_pos, reward, done):
    """简化的奖励计算"""
    grid = env.env.env.env.grid
    target = grid.get_targets_xy()[agent_id]
    
    if target is None:
        return reward
    
    custom_reward = 0
    
    # 到达目标的奖励
    if new_pos == target:
        custom_reward += 10.0
        return custom_reward
    
    # 距离奖励
    new_distance = abs(new_pos[0] - target[0]) + abs(new_pos[1] - target[1])
    old_distance = abs(old_pos[0] - target[0]) + abs(old_pos[1] - target[1])
    
    if new_distance < old_distance:
        custom_reward += 1.0
    elif new_distance > old_distance:
        custom_reward -= 1.5
    
    # 碰撞惩罚
    obstacles = grid.obstacles
    if obstacles[new_pos[0]][new_pos[1]]:
        custom_reward -= 2.0
    
    # 与其他智能体的碰撞惩罚
    agents_pos = grid.get_agents_xy()
    for i, pos in enumerate(agents_pos):
        if i != agent_id and pos == new_pos:
            custom_reward -= 2.0
    
    # 原地不动的惩罚
    if action == 0 and not done:
        custom_reward -= 0.5
    
    return custom_reward

def test_model(env, models, num_episodes=10, render=True):
    """测试训练好的模型"""
    for model in models:
        model.eval()
    
    total_success = 0
    
    for episode in range(num_episodes):
        states, _ = env.reset()
        episode_rewards = np.zeros(len(models))
        done = False
        step = 0
        
        while not done and step < 100:
            actions = []
            
            # 为每个智能体选择动作
            for i, model in enumerate(models):
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(states[i])
                    q_values = model(state_tensor)
                    action = q_values.max(1)[1].item()
                    print(f"Agent {i} - Q-values: {q_values.numpy()}, Selected action: {action}")
                    actions.append(action)
            
            # 执行动作
            next_states, rewards, terminated, truncated, _ = env.step(actions)
            done = any(terminated) or any(truncated)
            
            # 计算自定义奖励
            grid = env.env.env.env.grid
            old_positions = grid.get_agents_xy()
            for i in range(len(models)):
                action = actions[i]
                dx, dy = ACTIONS[action]
                new_pos = (old_positions[i][0] + dx, old_positions[i][1] + dy)
                custom_reward = calculate_custom_reward(
                    env, i, action, old_positions[i], new_pos, rewards[i], done
                )
                episode_rewards[i] += custom_reward
            
            # 打印调试信息
            positions = grid.get_agents_xy()
            targets = grid.get_targets_xy()
            print(f"\nStep {step}:")
            for i in range(len(models)):
                print(f"Agent {i} - Position: {positions[i]}, Target: {targets[i]}, Action: {actions[i]}, Reward: {rewards[i]}")
            
            if render:
                env.render()
                time.sleep(0.5)  # 添加延迟以便观察
            
            states = next_states
            step += 1
        
        success_count = sum(1 for r in episode_rewards if r > 0)
        total_success += success_count
        
        print(f"\nEpisode {episode + 1} Results:")
        for i, reward in enumerate(episode_rewards):
            print(f"Agent {i}: {'Success' if reward > 0 else 'Fail'} (Total Reward: {reward:.2f})")
        print("-" * 30)
    
    success_rate = total_success / (num_episodes * len(models)) * 100
    print(f"\nOverall Success Rate: {success_rate:.2f}%")

def train_dqn(env, episodes=500, save_path="models"):  # 减少训练回合
    os.makedirs(save_path, exist_ok=True)
    
    num_agents = env.grid_config.num_agents
    input_channels = 3
    input_size = 7
    action_size = 5
    
    # 优化超参数
    learning_rate = 0.001  # 增加学习率
    gamma = 0.95  # 减小折扣因子
    epsilon = 1.0
    epsilon_min = 0.1  # 增加最小探索率
    epsilon_decay = 0.995  # 加快探索衰减
    batch_size = 32  # 减小batch size
    buffer_size = 10000  # 减小buffer大小
    target_update_freq = 10  # 增加目标网络更新频率
    
    policy_nets = [DQN(input_channels, input_size, action_size) for _ in range(num_agents)]
    target_nets = [DQN(input_channels, input_size, action_size) for _ in range(num_agents)]
    optimizers = [optim.Adam(net.parameters(), lr=learning_rate) for net in policy_nets]
    
    for i in range(num_agents):
        target_nets[i].load_state_dict(policy_nets[i].state_dict())
    
    replay_buffers = [ReplayBuffer(buffer_size) for _ in range(num_agents)]
    episode_rewards = []
    best_avg_reward = float('-inf')
    
    for episode in range(episodes):
        states, _ = env.reset()
        total_rewards = np.zeros(num_agents)
        done = False
        step = 0
        
        grid = env.env.env.env.grid
        old_positions = grid.get_agents_xy()
        
        while not done and step < 100:  # 限制每回合最大步数
            actions = []
            for i in range(num_agents):
                if random.random() < epsilon:
                    actions.append(random.randint(0, action_size-1))
                else:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(states[i])
                        q_values = policy_nets[i](state_tensor)
                        actions.append(q_values.argmax(1).item())
            
            next_states, rewards, terminated, truncated, _ = env.step(actions)
            done = any(terminated) or any(truncated)
            
            new_positions = grid.get_agents_xy()
            
            for i in range(num_agents):
                custom_reward = calculate_custom_reward(
                    env, i, actions[i], 
                    old_positions[i], new_positions[i],
                    rewards[i], done
                )
                
                replay_buffers[i].push(
                    states[i],
                    actions[i],
                    custom_reward,
                    next_states[i],
                    done
                )
                total_rewards[i] += custom_reward
            
            old_positions = new_positions
            
            if all(len(buffer) > batch_size for buffer in replay_buffers):
                for i in range(num_agents):
                    batch = replay_buffers[i].sample(batch_size)
                    
                    states_batch = torch.FloatTensor(np.array([s[0] for s in batch]))
                    actions_batch = torch.LongTensor([s[1] for s in batch])
                    rewards_batch = torch.FloatTensor([s[2] for s in batch])
                    next_states_batch = torch.FloatTensor(np.array([s[3] for s in batch]))
                    done_batch = torch.FloatTensor([s[4] for s in batch])
                    
                    current_q_values = policy_nets[i](states_batch).gather(1, actions_batch.unsqueeze(1))
                    
                    with torch.no_grad():
                        max_next_q_values = target_nets[i](next_states_batch).max(1)[0]
                        target_q_values = rewards_batch + gamma * max_next_q_values * (1 - done_batch)
                    
                    loss = nn.SmoothL1Loss()(current_q_values.squeeze(), target_q_values)
                    
                    optimizers[i].zero_grad()
                    loss.backward()
                    optimizers[i].step()
            
            states = next_states
            step += 1
        
        if episode % target_update_freq == 0:
            for i in range(num_agents):
                target_nets[i].load_state_dict(policy_nets[i].state_dict())
        
        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        
        episode_rewards.append(np.mean(total_rewards))
        avg_reward = np.mean(episode_rewards[-100:])
        
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            for i, net in enumerate(policy_nets):
                save_model(net, os.path.join(save_path, f"agent_{i}_best.pth"))
        
        if (episode + 1) % 10 == 0:
            print(f"Episode {episode + 1}/{episodes}")
            print(f"Average Reward (last 100): {avg_reward:.2f}")
            print(f"Best Average Reward: {best_avg_reward:.2f}")
            print(f"Epsilon: {epsilon:.3f}")
            print(f"Step: {step}")
            print("-" * 50)
    
    for i, net in enumerate(policy_nets):
        save_model(net, os.path.join(save_path, f"agent_{i}_final.pth"))
    
    return policy_nets

if __name__ == "__main__":
    # 创建POGEMA环境
    grid_config = GridConfig(
        num_agents=2,  # 智能体数量
        size=8,        # 网格大小
        density=0.3,   # 障碍物密度
        obs_radius=3,  # 观察半径
        max_episode_steps=256
    )
    
    env = pogema_v0(grid_config=grid_config)
    
    # 训练模式
    if input("Train new model? (y/n): ").lower() == 'y':
        trained_models = train_dqn(env)
        print("Training completed and models saved!")
    
    # 测试模式
    else:
        # 创建模型实例
        input_channels = 3
        input_size = 7
        action_size = 5
        models = [DQN(input_channels, input_size, action_size) for _ in range(grid_config.num_agents)]
        
        # 选择使用哪个模型
        model_type = input("Use best model or final model? (best/final): ").lower()
        if model_type not in ['best', 'final']:
            print("Invalid choice. Using final model by default.")
            model_type = 'final'
        
        # 加载训练好的模型
        for i, model in enumerate(models):
            model_path = os.path.join("models", f"agent_{i}_{model_type}.pth")
            if os.path.exists(model_path):
                print(f"Loading {model_path}")
                load_model(model, model_path)
            else:
                print(f"No trained model found for Agent {i}")
                exit(1)
        
        # 测试模型
        test_model(env, models, num_episodes=5, render=True) 