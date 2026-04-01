import numpy as np
import matplotlib.pyplot as plt
import random
from typing import List, Tuple, Dict, Any, Optional


class LMAPFEnv:
    """
    大规模多智能体路径规划(LMAPF)环境
    """
    def __init__(self, 
                 grid_size: int = 10, 
                 num_agents: int = 5, 
                 max_steps: int = 100,
                 obstacle_density: float = 0.2,
                 sensing_range: int = 3):
        """
        初始化LMAPF环境
        
        参数:
            grid_size: 网格大小 (grid_size x grid_size)
            num_agents: 智能体数量
            max_steps: 每个episode的最大步数
            obstacle_density: 障碍物密度 (0-1之间)
            sensing_range: 智能体的感知范围
        """
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.max_steps = max_steps
        self.obstacle_density = obstacle_density
        self.sensing_range = sensing_range
        
        self.grid = None
        self.obstacles = None
        self.agents_pos = None  # 智能体当前位置
        self.agents_goal = None  # 智能体目标位置
        self.steps = 0
        
        # 动作空间: 上、下、左、右、停留
        self.action_space = 5
        self.action_map = [
            (-1, 0),  # 上
            (1, 0),   # 下
            (0, -1),  # 左
            (0, 1),   # 右
            (0, 0)    # 停留
        ]
        
        # 状态空间: 每个智能体的状态维度
        # 包括: 自身位置(2)、目标位置(2)、感知范围内的其他智能体和障碍物(sensing_range*sensing_range*2)
        self.state_dim = 4 + (self.sensing_range * 2 + 1) ** 2 * 2
        
        self.reset_environment()
    
    def reset_environment(self):
        """重置环境，生成新的地图、障碍物和智能体位置"""
        # 初始化网格
        self.grid = np.zeros((self.grid_size, self.grid_size))
        
        # 生成障碍物
        self.obstacles = set()
        num_obstacles = int(self.grid_size * self.grid_size * self.obstacle_density)
        obstacle_positions = random.sample(range(self.grid_size * self.grid_size), num_obstacles)
        
        for pos in obstacle_positions:
            x, y = pos // self.grid_size, pos % self.grid_size
            self.obstacles.add((x, y))
            self.grid[x, y] = -1  # -1表示障碍物
        
        # 初始化智能体位置和目标
        self.agents_pos = []
        self.agents_goal = []
        
        available_positions = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size) 
                               if (x, y) not in self.obstacles]
        
        if len(available_positions) < self.num_agents * 2:
            raise ValueError("网格太小或障碍物太多，无法容纳所有智能体及其目标")
        
        positions = random.sample(available_positions, self.num_agents * 2)
        
        for i in range(self.num_agents):
            self.agents_pos.append(positions[i])
            self.agents_goal.append(positions[i + self.num_agents])
            
            # 在网格上标记智能体位置
            x, y = positions[i]
            self.grid[x, y] = i + 1  # 智能体编号从1开始
        
        self.steps = 0
        
        return self._get_observations()
    
    def reset(self):
        """环境重置接口"""
        return self.reset_environment()
    
    def reset_parameters(self, num_agents=None, grid_size=None, obstacle_density=None):
        """重新设置环境参数"""
        if num_agents is not None:
            self.num_agents = num_agents
        if grid_size is not None:
            self.grid_size = grid_size
        if obstacle_density is not None:
            self.obstacle_density = obstacle_density
            
        # 更新状态空间维度
        self.state_dim = 4 + (self.sensing_range * 2 + 1) ** 2 * 2
        
        return self.reset_environment()
    
    def _get_observations(self) -> List[np.ndarray]:
        """获取所有智能体的观察"""
        observations = []
        
        for i in range(self.num_agents):
            agent_pos = self.agents_pos[i]
            agent_goal = self.agents_goal[i]
            
            # 基本观察：自身位置和目标位置（归一化到[0,1]）
            obs = [
                agent_pos[0] / self.grid_size,
                agent_pos[1] / self.grid_size,
                agent_goal[0] / self.grid_size,
                agent_goal[1] / self.grid_size
            ]
            
            # 获取感知范围内的环境信息
            sensor_map_agents = np.zeros((self.sensing_range * 2 + 1, self.sensing_range * 2 + 1))
            sensor_map_obstacles = np.zeros((self.sensing_range * 2 + 1, self.sensing_range * 2 + 1))
            
            for dx in range(-self.sensing_range, self.sensing_range + 1):
                for dy in range(-self.sensing_range, self.sensing_range + 1):
                    x, y = agent_pos[0] + dx, agent_pos[1] + dy
                    
                    # 检查点是否在网格内
                    if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
                        # 检查是否有障碍物
                        if (x, y) in self.obstacles:
                            sensor_map_obstacles[dx + self.sensing_range, dy + self.sensing_range] = 1
                        
                        # 检查是否有其他智能体
                        for j, other_pos in enumerate(self.agents_pos):
                            if j != i and other_pos == (x, y):
                                sensor_map_agents[dx + self.sensing_range, dy + self.sensing_range] = 1
            
            # 将感知地图展平并添加到观察中
            obs.extend(sensor_map_agents.flatten())
            obs.extend(sensor_map_obstacles.flatten())
            
            observations.append(np.array(obs, dtype=np.float32))
        
        return observations
    
    def step(self, actions: List[int]) -> Tuple[List[np.ndarray], List[float], List[bool], Dict[str, Any]]:
        """
        执行一步环境交互
        
        参数:
            actions: 每个智能体的动作索引列表
            
        返回:
            observations: 新的观察
            rewards: 每个智能体的奖励
            dones: 每个智能体是否完成任务
            info: 额外信息
        """
        if len(actions) != self.num_agents:
            raise ValueError(f"动作数量 ({len(actions)}) 与智能体数量 ({self.num_agents}) 不匹配")
        
        self.steps += 1
        
        # 清除智能体在网格上的标记
        for x, y in self.agents_pos:
            if (x, y) not in self.obstacles:  # 确保不覆盖障碍物
                self.grid[x, y] = 0
        
        # 保存旧位置以计算冲突
        old_positions = self.agents_pos.copy()
        new_positions = []
        
        # 计算新位置（不考虑冲突）
        for i, action in enumerate(actions):
            x, y = old_positions[i]
            dx, dy = self.action_map[action]
            new_x, new_y = x + dx, y + dy
            
            # 确保在网格边界内
            new_x = max(0, min(new_x, self.grid_size - 1))
            new_y = max(0, min(new_y, self.grid_size - 1))
            
            # 检查是否为障碍物
            if (new_x, new_y) in self.obstacles:
                new_x, new_y = x, y  # 如果是障碍物，则保持原位
            
            new_positions.append((new_x, new_y))
        
        # 解决冲突：智能体之间的碰撞和交换位置
        final_positions = self._resolve_conflicts(old_positions, new_positions)
        
        # 更新智能体位置
        self.agents_pos = final_positions
        
        # 更新网格上的智能体标记
        for i, (x, y) in enumerate(self.agents_pos):
            self.grid[x, y] = i + 1
        
        # 计算奖励和完成状态
        rewards = []
        dones = []
        
        reached_goals = 0
        collisions = 0
        
        for i, pos in enumerate(self.agents_pos):
            # 检查是否到达目标
            reached_goal = pos == self.agents_goal[i]
            
            # 计算与目标的距离
            goal = self.agents_goal[i]
            distance = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])  # 曼哈顿距离
            distance_reward = -0.01 * distance
            
            # 检查是否有碰撞 (与旧位置相同表示可能发生了碰撞)
            collision = pos == old_positions[i] and actions[i] != 4  # 不是主动选择停留
            collision_reward = -0.5 if collision else 0
            
            # 到达目标的奖励
            goal_reward = 1.0 if reached_goal else 0
            
            # 时间惩罚
            time_penalty = -0.01
            
            # 总奖励
            reward = distance_reward + collision_reward + goal_reward + time_penalty
            rewards.append(reward)
            
            # 任务是否完成
            done = reached_goal or self.steps >= self.max_steps
            dones.append(done)
            
            if reached_goal:
                reached_goals += 1
            if collision:
                collisions += 1
        
        # 获取新的观察
        observations = self._get_observations()
        
        # 额外信息
        info = {
            'steps': self.steps,
            'collisions': collisions,
            'reached_goals': reached_goals,
            'success_rate': reached_goals / self.num_agents
        }
        
        return observations, rewards, dones, info
    
    def _resolve_conflicts(self, old_positions: List[Tuple[int, int]], 
                          new_positions: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        解决智能体之间的移动冲突
        
        参数:
            old_positions: 智能体的旧位置
            new_positions: 智能体的计划新位置
            
        返回:
            final_positions: 解决冲突后的最终位置
        """
        final_positions = old_positions.copy()  # 默认保持原位
        
        # 位置占用表，记录每个位置被哪些智能体请求
        position_requests = {}
        for i, pos in enumerate(new_positions):
            if pos not in position_requests:
                position_requests[pos] = []
            position_requests[pos].append(i)
        
        # 检查位置交换冲突 (两个智能体互相交换位置)
        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                if new_positions[i] == old_positions[j] and new_positions[j] == old_positions[i]:
                    # 发现位置交换冲突，两个智能体都保持原位
                    new_positions[i] = old_positions[i]
                    new_positions[j] = old_positions[j]
        
        # 解决位置冲突 (多个智能体想去同一个位置)
        for pos, agent_indices in position_requests.items():
            if len(agent_indices) == 1:  # 只有一个智能体请求这个位置
                agent_idx = agent_indices[0]
                final_positions[agent_idx] = pos
            else:  # 多个智能体请求同一个位置，都保持原位
                for agent_idx in agent_indices:
                    final_positions[agent_idx] = old_positions[agent_idx]
        
        return final_positions
    
    def render(self, mode='human'):
        """渲染环境"""
        plt.figure(figsize=(8, 8))
        plt.imshow(self.grid, cmap='tab20c', interpolation='nearest')
        
        # 绘制网格线
        plt.grid(color='black', linestyle='-', linewidth=0.5)
        
        # 绘制障碍物
        for x, y in self.obstacles:
            plt.plot(y, x, 's', color='black', markersize=20)
        
        # 绘制智能体和目标
        for i in range(self.num_agents):
            agent_x, agent_y = self.agents_pos[i]
            goal_x, goal_y = self.agents_goal[i]
            
            plt.plot(agent_y, agent_x, 'o', markersize=15, 
                     color=plt.cm.tab10(i % 10))
            plt.plot(goal_y, goal_x, '*', markersize=15, 
                     color=plt.cm.tab10(i % 10))
            
            # 绘制从智能体到目标的线
            plt.plot([agent_y, goal_y], [agent_x, goal_x], '--', 
                     color=plt.cm.tab10(i % 10), alpha=0.3)
        
        plt.title(f'LMAPF Environment - Step {self.steps}')
        plt.tight_layout()
        plt.pause(0.1)
        
    def save_render(self, filename):
        """保存渲染结果到文件"""
        plt.figure(figsize=(8, 8))
        plt.imshow(self.grid, cmap='tab20c', interpolation='nearest')
        
        # 绘制网格线
        plt.grid(color='black', linestyle='-', linewidth=0.5)
        
        # 绘制障碍物
        for x, y in self.obstacles:
            plt.plot(y, x, 's', color='black', markersize=20)
        
        # 绘制智能体和目标
        for i in range(self.num_agents):
            agent_x, agent_y = self.agents_pos[i]
            goal_x, goal_y = self.agents_goal[i]
            
            plt.plot(agent_y, agent_x, 'o', markersize=15, 
                     color=plt.cm.tab10(i % 10))
            plt.plot(goal_y, goal_x, '*', markersize=15, 
                     color=plt.cm.tab10(i % 10))
            
            # 绘制从智能体到目标的线
            plt.plot([agent_y, goal_y], [agent_x, goal_x], '--', 
                     color=plt.cm.tab10(i % 10), alpha=0.3)
        
        plt.title(f'LMAPF Environment - Step {self.steps}')
        plt.tight_layout()
        plt.savefig(filename)
        plt.close() 