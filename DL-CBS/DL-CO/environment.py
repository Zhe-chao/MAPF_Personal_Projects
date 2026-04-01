import numpy as np
import gymnasium as gym
from gymnasium import spaces
import os

class MultiAgentPathFindingEnv(gym.Env):
    """
    多智能体寻路环境，支持标准MAPF地图
    """
    def __init__(self, map_name="empty-32-32", num_agents=4):
        super(MultiAgentPathFindingEnv, self).__init__()
        
        # 加载地图
        self.map_name = map_name
        self.grid = self._load_map(map_name)
        self.grid_size = self.grid.shape[0]
        
        # 智能体数量
        self.num_agents = num_agents
        
        # 动作空间：0:上, 1:下, 2:左, 3:右, 4:停留
        self.action_space = spaces.Discrete(5)
        
        # 观察空间：每个智能体的当前位置和目标位置
        self.observation_space = spaces.Box(
            low=0,
            high=self.grid_size-1,
            shape=(num_agents * 4,),  # 每个智能体4个值：当前位置(x,y)和目标位置(x,y)
            dtype=np.int32
        )
        
        # 智能体位置和目标位置
        self.agent_positions = None
        self.target_positions = None
        
        # 初始化 step_count
        self.step_count = np.zeros(self.num_agents, dtype=int)
        
        # 存储每个智能体的Q网络
        self.q_networks = [None] * num_agents
        
    def set_q_network(self, agent_index, q_network):
        """设置智能体的Q网络"""
        self.q_networks[agent_index] = q_network
        
    def _load_map(self, map_name):
        """加载标准MAPF地图"""
        map_dir = "maps"
        if not os.path.exists(map_dir):
            os.makedirs(map_dir)
            
        map_file = os.path.join(map_dir, f"{map_name}.map")
        
        # 如果地图文件不存在，创建一些标准地图
        if not os.path.exists(map_file):
            if map_name == "empty-32-32":
                grid = np.zeros((32, 32))
            elif map_name == "room-32-32-4":
                grid = np.ones((32, 32))
                # 创建房间
                for i in range(8, 24):
                    for j in range(8, 24):
                        grid[i, j] = 0
            elif map_name == "maze-32-32-2":
                grid = np.ones((32, 32))
                # 创建迷宫
                for i in range(4, 28, 2):
                    grid[i, :] = 0
                for j in range(4, 28, 2):
                    grid[:, j] = 0
            else:
                raise ValueError(f"Unknown map name: {map_name}")
                
            # 保存地图
            np.savetxt(map_file, grid, fmt='%d')
        else:
            grid = np.loadtxt(map_file, dtype=int)
            
        return grid
        
    def reset(self, seed=None):
        super().reset(seed=seed)
        
        # 随机生成起点和终点
        self.agent_positions = np.zeros((self.num_agents, 2), dtype=int)
        self.target_positions = np.zeros((self.num_agents, 2), dtype=int)
        
        # 为每个智能体分配起点和终点
        for i in range(self.num_agents):
            # 随机选择起点
            while True:
                pos = np.random.randint(0, self.grid_size, size=2)
                if self.grid[pos[0], pos[1]] == 0 and not self._is_position_occupied(pos, self.agent_positions):
                    self.agent_positions[i] = pos
                    break
                    
            # 随机选择终点
            while True:
                pos = np.random.randint(0, self.grid_size, size=2)
                if self.grid[pos[0], pos[1]] == 0 and not self._is_position_occupied(pos, self.target_positions):
                    self.target_positions[i] = pos
                    break
                    
        observation = self._get_observation()
        return observation, {}
        
    def _is_position_occupied(self, pos, positions):
        """检查位置是否被其他智能体占据"""
        return np.any(np.all(positions == pos, axis=1))
        
    def _get_observation(self):
        """获取所有智能体的观察"""
        obs = []
        for i in range(self.num_agents):
            obs.extend(self.agent_positions[i])
            obs.extend(self.target_positions[i])
        return np.array(obs)
        
    def step(self, actions):
        rewards = []
        done = False
        info = {}
        
        # 更新所有智能体的位置
        for i in range(self.num_agents):
            action = actions[i]
            current_pos = self.agent_positions[i]
            
            # 根据动作更新位置
            if action == 0:  # 上
                new_pos = (current_pos[0], current_pos[1] - 1)
            elif action == 1:  # 下
                new_pos = (current_pos[0], current_pos[1] + 1)
            elif action == 2:  # 左
                new_pos = (current_pos[0] - 1, current_pos[1])
            elif action == 3:  # 右
                new_pos = (current_pos[0] + 1, current_pos[1])
            else:  # 动作4：停留
                new_pos = current_pos
            
            # 检查新位置是否有效
            if (0 <= new_pos[0] < self.grid_size and 
                0 <= new_pos[1] < self.grid_size and 
                self.grid[new_pos[0], new_pos[1]] == 0 and
                not self._is_position_occupied(new_pos, self.agent_positions)):
                self.agent_positions[i] = new_pos
            
            # 计算奖励
            reward = self._calculate_reward(i)
            rewards.append(reward)
            
            # 根据动作类型更新step_count
            if action == 4:  # 停留动作
                self.step_count[i] += 1
            else:  # 移动动作（上下左右）
                self.step_count[i] = 0
                
            # 添加调试信息
            action_names = ["上", "下", "左", "右", "停留"]
            print(f"智能体 {i}: 当前位置 {current_pos}, 目标位置 {self.target_positions[i]}, "
                  f"选择动作 {action_names[action]}, 获得奖励 {reward:.2f}, "
                  f"是否到达目标: {self._is_agent_at_target(i)}")
        
        # 检查是否所有智能体都到达目标
        all_reached = all(np.array_equal(self.agent_positions[i], self.target_positions[i]) for i in range(self.num_agents))
        if all_reached:
            done = True
            # 额外奖励所有智能体都到达目标
            rewards = [r + 100 for r in rewards]
            print("所有智能体到达目标！")
            
        observation = self._get_observation()
        return observation, rewards, done, info
        
    def _calculate_reward(self, agent_index):
        current_pos = self.agent_positions[agent_index]
        target_pos = self.target_positions[agent_index]

        # 1. 到达目标奖励
        if np.array_equal(current_pos, target_pos):
            print(f"    奖励明细 - 智能体{agent_index}:")
            print(f"    * 到达目标奖励: +500")
            return 500

        # 2. 计算与目标的曼哈顿距离变化
        old_distance = np.sum(np.abs(self.agent_positions[agent_index] - target_pos))
        new_distance = np.sum(np.abs(current_pos - target_pos))

        # 3. 曼哈顿距离奖励
        if new_distance < old_distance:
            distance_reward = -2
        else:
            distance_reward = 10
        
        # 4. 碰撞惩罚
        collision_penalty = 0
        if not (0 <= current_pos[0] < self.grid_size and 
                0 <= current_pos[1] < self.grid_size and 
                self.grid[current_pos[0], current_pos[1]] == 0):
            collision_penalty = -1000
        for i in range(self.num_agents):
            if i != agent_index and np.array_equal(current_pos, self.agent_positions[i]):
                collision_penalty = -1000
                break

        # 5. 移动和停止的奖励/惩罚
        movement_penalty = 0
        if np.array_equal(self.agent_positions[agent_index], current_pos):  # 停止状态
            # 基础停止惩罚（随时间递增）
            movement_penalty = -(2 + self.step_count[agent_index])
            
            # 判断停止是否合理
            is_avoiding_collision = True  # 默认停止是安全的
            is_avoiding_longer_path = True  # 默认停止是为了避免更长路径
            
            # 检查停止是否会导致其他智能体的最优移动发生碰撞
            for other_agent in range(self.num_agents):
                if other_agent != agent_index:
                    other_pos = self.agent_positions[other_agent]
                    # 如果其他智能体在5*5范围内，且其最优动作是移动到当前位置
                    if (abs(current_pos[0] - other_pos[0]) <= 2 and 
                        abs(current_pos[1] - other_pos[1]) <= 2):
                        # 获取其他智能体的Q值最高的动作
                        other_actions = self._get_agent_actions(other_agent)
                        if other_actions is not None:
                            best_action = other_actions[0]  # 假设actions是按Q值排序的
                            next_pos = self._get_next_position(other_pos, best_action)
                            if np.array_equal(next_pos, current_pos):
                                is_avoiding_collision = False
                                break
            
            # 检查四个方向是否存在更优的移动选择
            directions = [
                np.array([0, -1]),  # 上
                np.array([0, 1]),   # 下
                np.array([-1, 0]),  # 左
                np.array([1, 0])    # 右
            ]
            
            current_distance = np.sum(np.abs(current_pos - target_pos))
            
            for direction in directions:
                new_pos = current_pos + direction
                
                # 检查新位置是否有效且不会发生碰撞
                is_valid = (0 <= new_pos[0] < self.grid_size and 
                          0 <= new_pos[1] < self.grid_size and 
                          self.grid[new_pos[0], new_pos[1]] == 0)
                
                if is_valid:
                    # 检查是否会与其他智能体发生碰撞
                    will_collide = False
                    for other_agent in range(self.num_agents):
                        if other_agent != agent_index:
                            if np.array_equal(new_pos, self.agent_positions[other_agent]):
                                will_collide = True
                                break
                    
                    if not will_collide:
                        # 计算新位置到目标的距离
                        new_distance = np.sum(np.abs(new_pos - target_pos))
                        # 如果存在一个有效的、不会碰撞的、且能减少距离的移动
                        if new_distance < current_distance:
                            is_avoiding_longer_path = False
                            break
            
            # 根据判断结果给予奖励或惩罚
            if is_avoiding_collision and is_avoiding_longer_path:
                movement_penalty += 5  # 正确的停止决策
            else:
                movement_penalty -= 3  # 错误的停止决策
        else:  # 移动状态
            movement_penalty = -1  # 基础移动惩罚，不受step_count影响

        # 6. 协作奖励
        cooperation_reward = 0
        nearby_agents = []
        # 获取5*5范围内的智能体
        for i in range(self.num_agents):
            if i != agent_index:
                other_pos = self.agent_positions[i]
                if (abs(current_pos[0] - other_pos[0]) <= 2 and 
                    abs(current_pos[1] - other_pos[1]) <= 2):
                    nearby_agents.append(i)
        
        # 找到目的地最接近的智能体
        closest_agent = None
        min_target_distance = float('inf')
        for other_agent in nearby_agents:
            other_target = self.target_positions[other_agent]
            target_distance = np.sum(np.abs(target_pos - other_target))
            if target_distance < min_target_distance:
                min_target_distance = target_distance
                closest_agent = other_agent
        
        # 计算对最接近智能体的影响
        if closest_agent is not None:
            other_target = self.target_positions[closest_agent]
            # 检查两个智能体的目标位置是否足够接近
            target_distance = np.sum(np.abs(target_pos - other_target))
            if target_distance <= 5:  # 只有当目标距离小于等于5时才考虑协作奖励
                old_distance_to_other = np.sum(np.abs(self.agent_positions[agent_index] - other_target))
                new_distance_to_other = np.sum(np.abs(current_pos - other_target))
                cooperation_reward = 2 if new_distance_to_other < old_distance_to_other else -2
            else:
                cooperation_reward = 0  # 目标距离太远，不考虑协作奖励

        # 输出奖励明细
        print(f"    奖励明细 - 智能体{agent_index}:")
        print(f"    * 距离变化: {old_distance} -> {new_distance}, 距离奖励: {distance_reward}")
        print(f"    * 碰撞惩罚: {collision_penalty}")
        if np.array_equal(self.agent_positions[agent_index], current_pos):
            print(f"    * 移动惩罚: {movement_penalty} (停留次数: {self.step_count[agent_index]})")
        else:
            print(f"    * 移动惩罚: {movement_penalty} (移动状态)")
        print(f"    * 协作奖励: {cooperation_reward}")

        # 组合所有奖励
        total_reward = (
            distance_reward + 
            collision_penalty + 
            movement_penalty +
            cooperation_reward
        )
        print(f"    * 总奖励: {total_reward}")

        return total_reward

    def _get_next_position(self, current_pos, action):
        """根据动作获取下一个位置"""
        if action == 0:  # 上
            return (current_pos[0], current_pos[1] - 1)
        elif action == 1:  # 下
            return (current_pos[0], current_pos[1] + 1)
        elif action == 2:  # 左
            return (current_pos[0] - 1, current_pos[1])
        elif action == 3:  # 右
            return (current_pos[0] + 1, current_pos[1])
        else:  # 停留
            return current_pos

    def _get_agent_actions(self, agent_index):
        """获取智能体的动作Q值排序列表"""
        if self.q_networks[agent_index] is None:
            return None
            
        # 获取当前状态
        current_pos = self.agent_positions[agent_index]
        target_pos = self.target_positions[agent_index]
        state = self._get_observation()
        
        # 获取所有动作的Q值
        q_values = self.q_networks[agent_index].predict(state)
        
        # 将动作和Q值组合并排序
        actions = list(range(5))  # 0-4的动作
        action_q_pairs = list(zip(actions, q_values))
        action_q_pairs.sort(key=lambda x: x[1], reverse=True)  # 按Q值降序排序
        
        # 返回排序后的动作列表
        return [action for action, _ in action_q_pairs]
        
    def _is_agent_at_target(self, agent_index):
        return np.array_equal(self.agent_positions[agent_index], self.target_positions[agent_index])

    # 添加一个方法来获取附近的智能体
    def _get_nearby_agents(self, agent_index):
        current_pos = self.agent_positions[agent_index]
        nearby_agents = []
        for i in range(self.num_agents):
            if i != agent_index:
                other_pos = self.agent_positions[i]
                if np.sum(np.abs(current_pos - other_pos)) <= 5:
                    nearby_agents.append(i)
        return nearby_agents 