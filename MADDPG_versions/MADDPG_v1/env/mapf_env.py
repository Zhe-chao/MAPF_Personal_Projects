import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Discrete
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional, Union

class LifelongMAPFEnv(gym.Env):
    """
    终身多智能体路径规划(Lifelong MAPF)环境
    
    特点:
    - 支持动态任务生成
    - 复杂地形
    - 大量智能体协作
    - 支持课程学习（调整难度）
    """
    
    metadata = {'render_modes': ['human', 'rgb_array']}
    
    def __init__(
        self, 
        map_size: int = 20,
        num_agents: int = 10,
        obstacle_density: float = 0.3,
        sensor_range: int = 5,
        max_episode_steps: int = 500,
        task_generation_prob: float = 0.05,
        difficulty_level: int = 1,
        render_mode: Optional[str] = None
    ):
        """
        初始化环境
        
        参数:
            map_size: 地图大小 (map_size x map_size)
            num_agents: 智能体数量
            obstacle_density: 障碍物密度
            sensor_range: 智能体感知范围
            max_episode_steps: 每个episode的最大步数
            task_generation_prob: 每个时间步生成新任务的概率
            difficulty_level: 难度级别 (1-5)
            render_mode: 渲染模式
        """
        super().__init__()
        
        self.map_size = map_size
        self.num_agents = num_agents
        self.obstacle_density = obstacle_density
        self.sensor_range = sensor_range
        self.max_episode_steps = max_episode_steps
        self.task_generation_prob = task_generation_prob
        self.difficulty_level = min(5, max(1, difficulty_level))  # 限制在1-5之间
        self.render_mode = render_mode
        
        # 根据难度级别调整参数
        self._adjust_difficulty()
        
        # 地图表示: 0=空地, 1=障碍物, 2+=智能体ID+2
        self.grid = np.zeros((map_size, map_size), dtype=np.int32)
        
        # 每个智能体的观察空间
        # 局部网格观察 + 自身位置 + 目标位置 + 其他智能体的信息
        self.local_observation_size = (2 * sensor_range + 1) ** 2
        self.agent_info_size = 4  # (x, y, 目标x, 目标y)
        
        # 每个智能体的观察空间
        obs_dim = self.local_observation_size + self.agent_info_size * num_agents
        self.observation_space = Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        
        # 动作空间: 移动方向 (静止, 上, 右, 下, 左)
        self.action_space = Discrete(5)
        
        # 智能体位置和任务
        self.agent_positions = np.zeros((num_agents, 2), dtype=np.int32)
        self.agent_goals = np.zeros((num_agents, 2), dtype=np.int32)
        self.agent_active = np.zeros(num_agents, dtype=bool)  # 智能体是否激活
        self.completed_tasks = 0
        self.steps = 0
        
        # 用于渲染
        self.fig = None
        self.ax = None
        
    def _adjust_difficulty(self):
        """根据难度级别调整环境参数"""
        # 难度越高，障碍物越多，任务生成越频繁
        difficulty_factor = self.difficulty_level / 5.0
        self.obstacle_density = 0.2 + 0.3 * difficulty_factor
        self.task_generation_prob = 0.03 + 0.07 * difficulty_factor
    
    def reset(self, seed=None, options=None):
        """重置环境状态"""
        super().reset(seed=seed)
        
        # 重置地图
        self.grid = np.zeros((self.map_size, self.map_size), dtype=np.int32)
        
        # 放置障碍物
        self._place_obstacles()
        
        # 初始化智能体位置和目标
        self.agent_positions = np.zeros((self.num_agents, 2), dtype=np.int32)
        self.agent_goals = np.zeros((self.num_agents, 2), dtype=np.int32)
        self.agent_active = np.zeros(self.num_agents, dtype=bool)
        
        # 激活初始智能体并分配任务
        initial_active_agents = max(1, int(self.num_agents * 0.3))  # 初始激活30%的智能体
        for i in range(initial_active_agents):
            self._activate_agent(i)
        
        # 更新网格上的智能体
        self._update_grid()
        
        self.steps = 0
        self.completed_tasks = 0
        
        observations = self._get_observations()
        info = self._get_info()
        
        return observations, info
    
    def step(self, actions):
        """
        执行一步环境交互
        
        参数:
            actions: 每个智能体的动作列表
            
        返回:
            observations: 每个智能体的观察
            rewards: 每个智能体的奖励
            terminated: 是否结束
            truncated: 是否截断
            info: 额外信息
        """
        self.steps += 1
        
        # 移动智能体
        rewards = np.zeros(self.num_agents)
        collisions = np.zeros(self.num_agents)
        
        # 动作映射: 0=静止, 1=上, 2=右, 3=下, 4=左
        directions = [
            (0, 0),  # 静止
            (-1, 0),  # 上
            (0, 1),   # 右
            (1, 0),   # 下
            (0, -1)   # 左
        ]
        
        # 记录旧位置，用于计算移动距离
        old_positions = self.agent_positions.copy()
        
        # 移动智能体（同步更新以避免冲突判断问题）
        new_positions = np.copy(self.agent_positions)
        
        for i, action in enumerate(actions):
            if not self.agent_active[i]:
                continue  # 跳过非激活的智能体
                
            # 获取动作对应的方向
            dx, dy = directions[action]
            new_x = self.agent_positions[i, 0] + dx
            new_y = self.agent_positions[i, 1] + dy
            
            # 检查边界和障碍物
            if (0 <= new_x < self.map_size and 
                0 <= new_y < self.map_size and 
                self.grid[new_x, new_y] != 1):
                new_positions[i] = [new_x, new_y]
            else:
                # 发生碰撞
                collisions[i] = 1
        
        # 检查智能体之间的冲突
        # 1. 检查位置冲突
        for i in range(self.num_agents):
            if not self.agent_active[i]:
                continue
                
            # 检查是否有其他智能体要移动到相同位置
            for j in range(self.num_agents):
                if i != j and self.agent_active[j]:
                    if (new_positions[i] == new_positions[j]).all():
                        # 位置冲突，保持原位
                        new_positions[i] = self.agent_positions[i]
                        collisions[i] = 1
                        break
            
            # 检查是否有交叉冲突 (两个智能体交换位置)
            for j in range(i+1, self.num_agents):
                if (self.agent_active[i] and self.agent_active[j] and
                    (new_positions[i] == self.agent_positions[j]).all() and
                    (new_positions[j] == self.agent_positions[i]).all()):
                    # 交叉冲突，两者都保持原位
                    new_positions[i] = self.agent_positions[i]
                    new_positions[j] = self.agent_positions[j]
                    collisions[i] = 1
                    collisions[j] = 1
        
        # 更新智能体位置
        self.agent_positions = new_positions
        
        # 计算基本奖励：接近目标
        for i in range(self.num_agents):
            if not self.agent_active[i]:
                continue
                
            old_dist = np.linalg.norm(old_positions[i] - self.agent_goals[i])
            new_dist = np.linalg.norm(self.agent_positions[i] - self.agent_goals[i])
            
            # 接近目标的奖励
            distance_reward = old_dist - new_dist
            
            # 碰撞惩罚
            collision_penalty = -1.0 if collisions[i] > 0 else 0.0
            
            # 任务完成奖励
            completion_reward = 0.0
            if (self.agent_positions[i] == self.agent_goals[i]).all():
                completion_reward = 10.0
                self.completed_tasks += 1
                # 完成任务后重新分配任务
                self._activate_agent(i)
            
            # 总奖励
            rewards[i] = (
                0.1 * distance_reward +    # 接近目标的奖励
                collision_penalty +        # 碰撞惩罚
                completion_reward          # 任务完成奖励
            )
        
        # 动态生成新任务
        for i in range(self.num_agents):
            if not self.agent_active[i] and np.random.random() < self.task_generation_prob:
                self._activate_agent(i)
        
        # 更新网格
        self._update_grid()
        
        # 获取观察和奖励
        observations = self._get_observations()
        
        # 检查是否结束
        terminated = False
        truncated = self.steps >= self.max_episode_steps
        
        # 添加全局奖励组件（系统整体效率）
        global_efficiency = self.completed_tasks / (self.steps + 1e-6)
        global_reward = 0.5 * global_efficiency
        
        # 将全局奖励添加到每个智能体的奖励中
        for i in range(self.num_agents):
            if self.agent_active[i]:
                rewards[i] += global_reward
        
        info = self._get_info()
        
        if self.render_mode == 'human':
            self.render()
        
        return observations, rewards, terminated, truncated, info
    
    def _get_observations(self):
        """获取所有智能体的观察"""
        observations = []
        
        for i in range(self.num_agents):
            if not self.agent_active[i]:
                # 非激活智能体给零观察
                observations.append(np.zeros(self.observation_space.shape, dtype=np.float32))
                continue
                
            # 局部网格观察
            local_obs = self._get_local_grid_observation(i)
            
            # 所有智能体的信息
            agents_info = np.zeros(self.agent_info_size * self.num_agents)
            for j in range(self.num_agents):
                if self.agent_active[j]:
                    agent_info = np.concatenate([
                        self.agent_positions[j] / self.map_size,  # 归一化位置
                        self.agent_goals[j] / self.map_size       # 归一化目标
                    ])
                    agents_info[j * self.agent_info_size:(j + 1) * self.agent_info_size] = agent_info
            
            # 组合观察
            observation = np.concatenate([local_obs, agents_info])
            observations.append(observation)
        
        return np.array(observations)
    
    def _get_local_grid_observation(self, agent_idx):
        """获取智能体的局部网格观察"""
        x, y = self.agent_positions[agent_idx]
        
        # 创建局部观察网格
        size = 2 * self.sensor_range + 1
        local_grid = np.ones((size, size)) * -1  # -1表示超出边界
        
        # 填充局部网格
        for i in range(-self.sensor_range, self.sensor_range + 1):
            for j in range(-self.sensor_range, self.sensor_range + 1):
                nx, ny = x + i, y + j
                if 0 <= nx < self.map_size and 0 <= ny < self.map_size:
                    local_grid[i + self.sensor_range, j + self.sensor_range] = self.grid[nx, ny]
        
        # 展平为一维数组
        return local_grid.flatten() / 10.0  # 归一化值
    
    def _get_info(self):
        """获取环境信息"""
        return {
            'steps': self.steps,
            'completed_tasks': self.completed_tasks,
            'active_agents': np.sum(self.agent_active),
            'efficiency': self.completed_tasks / (self.steps + 1e-6)
        }
    
    def _place_obstacles(self):
        """在地图上放置障碍物"""
        num_obstacles = int(self.map_size * self.map_size * self.obstacle_density)
        
        # 确保地图中心区域无障碍物，便于智能体移动
        center = self.map_size // 2
        clear_radius = self.map_size // 5
        
        # 随机放置障碍物
        obstacles_placed = 0
        while obstacles_placed < num_obstacles:
            x = np.random.randint(0, self.map_size)
            y = np.random.randint(0, self.map_size)
            
            # 计算到中心的距离
            dist_to_center = np.sqrt((x - center) ** 2 + (y - center) ** 2)
            
            # 如果不在中心区域且该位置没有障碍物
            if dist_to_center > clear_radius and self.grid[x, y] == 0:
                self.grid[x, y] = 1  # 设置为障碍物
                obstacles_placed += 1
    
    def _activate_agent(self, agent_idx):
        """激活智能体并分配新任务"""
        # 找到一个空闲位置作为起点
        start_pos = self._find_random_empty_position()
        if start_pos is None:
            return False  # 地图已满
            
        # 找到一个空闲位置作为目标
        goal_pos = self._find_random_empty_position()
        if goal_pos is None:
            return False  # 地图已满
            
        # 确保起点和终点不同
        attempts = 0
        while (start_pos == goal_pos).all() and attempts < 10:
            goal_pos = self._find_random_empty_position()
            attempts += 1
            
        if (start_pos == goal_pos).all():
            return False  # 无法找到不同的起点和终点
        
        # 设置智能体位置和目标
        self.agent_positions[agent_idx] = start_pos
        self.agent_goals[agent_idx] = goal_pos
        self.agent_active[agent_idx] = True
        
        return True
    
    def _find_random_empty_position(self):
        """找到一个随机的空位置"""
        empty_positions = []
        
        for x in range(self.map_size):
            for y in range(self.map_size):
                if self.grid[x, y] == 0:  # 如果是空地
                    empty_positions.append((x, y))
        
        if not empty_positions:
            return None
            
        # 随机选择一个空位置
        pos = empty_positions[np.random.randint(0, len(empty_positions))]
        return np.array(pos)
    
    def _update_grid(self):
        """更新网格中的智能体位置"""
        # 清除网格中的智能体（保留障碍物）
        self.grid[self.grid >= 2] = 0
        
        # 更新智能体位置
        for i in range(self.num_agents):
            if self.agent_active[i]:
                x, y = self.agent_positions[i]
                self.grid[x, y] = i + 2  # 智能体ID + 2
    
    def render(self):
        """渲染环境"""
        if self.render_mode is None:
            return
            
        if self.fig is None:
            self.fig, self.ax = plt.subplots(figsize=(7, 7))
            plt.ion()
        
        self.ax.clear()
        
        # 绘制网格
        grid_map = np.copy(self.grid)
        
        # 创建彩色地图
        cmap = plt.cm.viridis
        norm = plt.Normalize(0, self.num_agents + 2)
        
        # 绘制地图
        self.ax.imshow(grid_map, cmap=cmap, norm=norm)
        
        # 绘制目标位置
        for i in range(self.num_agents):
            if self.agent_active[i]:
                x, y = self.agent_goals[i]
                circle = plt.Circle((y, x), 0.3, color=cmap(norm(i + 2)), alpha=0.5)
                self.ax.add_patch(circle)
        
        # 设置网格线
        self.ax.set_xticks(np.arange(-0.5, self.map_size, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.map_size, 1), minor=True)
        self.ax.grid(which='minor', color='w', linestyle='-', linewidth=1)
        
        # 设置轴标签
        self.ax.set_xticks(np.arange(0, self.map_size, 1))
        self.ax.set_yticks(np.arange(0, self.map_size, 1))
        
        # 设置标题
        self.ax.set_title(f'步数: {self.steps}, 完成任务: {self.completed_tasks}')
        
        plt.draw()
        plt.pause(0.001)
        
        if self.render_mode == 'rgb_array':
            # 将图形转换为RGB数组
            self.fig.canvas.draw()
            img = np.array(self.fig.canvas.renderer._renderer)
            return img
    
    def close(self):
        """关闭环境"""
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None 