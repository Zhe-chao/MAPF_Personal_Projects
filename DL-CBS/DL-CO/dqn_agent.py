import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_size)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class MultiAgentDQN:
    def __init__(self, num_agents, state_size, action_size):
        self.num_agents = num_agents
        self.state_size = state_size
        self.action_size = action_size  # 现在是5：上、下、左、右、停留
        
        # DQN超参数
        self.gamma = 0.99  # 提高折扣因子，更重视长期奖励
        self.epsilon = 1.0  # 初始探索率
        self.epsilon_min = 0.2  # 提高最小探索率
        self.epsilon_decay = 0.995  # 降低衰减速度
        self.learning_rate = 0.0005  # 降低学习率
        self.batch_size = 128  # 增加批次大小
        
        # 经验回放缓冲区
        self.memory = deque(maxlen=50000)  # 增加经验回放缓冲区大小
        
        # 为每个智能体创建网络
        self.models = [DQN(state_size, action_size) for _ in range(num_agents)]
        self.target_models = [DQN(state_size, action_size) for _ in range(num_agents)]
        self.optimizers = [optim.Adam(model.parameters(), lr=self.learning_rate) 
                         for model in self.models]
        
        # 初始化目标网络
        for i in range(num_agents):
            self.target_models[i].load_state_dict(self.models[i].state_dict())
        
    def remember(self, state, actions, rewards, next_state, done):
        self.memory.append((state, actions, rewards, next_state, done))
        
    def act(self, state):
        actions = []
        for i in range(self.num_agents):
            if random.random() <= self.epsilon:
                # 探索时，所有动作等概率
                actions.append(random.randint(0, self.action_size - 1))
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    act_values = self.models[i](state_tensor)
                    # 选择Q值最高的动作
                    actions.append(torch.argmax(act_values).item())
        return actions
        
    def replay(self):
        if len(self.memory) < self.batch_size:
            return
        
        minibatch = random.sample(self.memory, self.batch_size)
        
        # 处理每个智能体的训练
        for i in range(self.num_agents):
            # 使用numpy.array()优化张量创建
            states = torch.FloatTensor(np.array([j[0] for j in minibatch]))
            actions = torch.LongTensor(np.array([j[1][i] for j in minibatch]))
            rewards = torch.FloatTensor(np.array([j[2][i] for j in minibatch]))
            next_states = torch.FloatTensor(np.array([j[3] for j in minibatch]))
            dones = torch.FloatTensor(np.array([j[4] for j in minibatch]))
            
            # 计算当前Q值
            current_q = self.models[i](states).gather(1, actions.unsqueeze(1))
            
            # 计算目标Q值
            with torch.no_grad():
                next_q = self.target_models[i](next_states).max(1)[0]
                target_q = rewards + (1 - dones) * self.gamma * next_q
                
            # 计算损失并更新网络
            loss = nn.MSELoss()(current_q.squeeze(), target_q)
            self.optimizers[i].zero_grad()
            loss.backward()
            # 添加梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.models[i].parameters(), max_norm=1.0)
            self.optimizers[i].step()
        
        # 更新探索率 - 只在成功完成训练批次后降低探索率
        if len(self.memory) >= self.batch_size:
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
    def update_target_models(self):
        """更新所有智能体的目标网络"""
        for i in range(self.num_agents):
            self.target_models[i].load_state_dict(self.models[i].state_dict())
        
    def save(self, filename):
        """保存所有智能体的模型"""
        for i in range(self.num_agents):
            torch.save(self.models[i].state_dict(), f"{filename}_agent_{i}.pth")
        
    def load(self, filename):
        """加载所有智能体的模型"""
        for i in range(self.num_agents):
            self.models[i].load_state_dict(torch.load(f"{filename}_agent_{i}.pth"))
            self.target_models[i].load_state_dict(self.models[i].state_dict()) 