import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
import torch
from mapf_dqn import DQN, ACTIONS, load_model
from pogema import pogema_v0, GridConfig
import time

def draw_grid(ax, map_size, obstacles, starts, targets):
    """绘制基础地图"""
    ax.clear()
    ax.set_xticks(np.arange(-0.5, map_size[0], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, map_size[1], 1), minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
    ax.tick_params(which="minor", size=0)
    ax.set_xlim(-0.5, map_size[0]-0.5)
    ax.set_ylim(-0.5, map_size[1]-0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    
    # 绘制障碍物
    for x, y in obstacles:
        ax.add_patch(plt.Rectangle((x-0.5, y-0.5), 1, 1, color='gray'))
    
    # 绘制目标点
    for i, (x, y) in enumerate(targets):
        ax.add_patch(plt.Rectangle((x-0.5, y-0.5), 1, 1, color='lightgreen', alpha=0.5))
        ax.text(x, y, f'T{i}', ha='center', va='center')

def test_model_on_map(model_paths, map_size=(8, 8), obstacles=None, starts=None, targets=None):
    """在指定地图上测试模型"""
    if obstacles is None:
        obstacles = []
    if starts is None or targets is None:
        raise ValueError("必须指定起点和终点位置")
    
    # 验证所有位置是否在地图范围内
    def validate_positions(positions, name):
        for i, (x, y) in enumerate(positions):
            if not (0 <= x < map_size[0] and 0 <= y < map_size[1]):
                raise ValueError(f"{name} {i} 的位置 ({x}, {y}) 超出地图范围 {map_size}")
    
    validate_positions(starts, "起点")
    validate_positions(targets, "终点")
    validate_positions(obstacles, "障碍物")
    
    num_agents = len(starts)
    print(f"初始化环境：{num_agents}个智能体, 地图大小：{map_size}")
    
    # 创建环境
    grid_config = GridConfig(
        num_agents=num_agents,
        size=map_size[0],
        density=0,  # 我们将手动设置障碍物
        obs_radius=3,
        max_episode_steps=256,
        seed=42  # 添加固定种子以确保可重复性
    )
    env = pogema_v0(grid_config=grid_config)
    
    # 创建和加载模型
    input_channels = 3
    input_size = 7
    action_size = 5
    models = []
    for i in range(num_agents):
        model = DQN(input_channels, input_size, action_size)
        load_model(model, model_paths[i])
        model.eval()
        models.append(model)
    
    # 设置图形
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ['red', 'blue', 'green', 'yellow', 'purple']  # 可以根据需要添加更多颜色
    markers = []
    
    # 记录智能体路径
    agents_paths = [[] for _ in range(num_agents)]
    
    # 重置环境并获取初始状态
    states, info = env.reset()
    print("环境已重置")
    
    # 获取环境的grid对象
    grid = env.env.env.env.grid
    
    # 设置障碍物
    grid.obstacles = np.zeros(map_size, dtype=bool)
    for x, y in obstacles:
        grid.obstacles[x, y] = True
    print(f"已设置障碍物：{obstacles}")
    
    # 设置智能体和目标的位置，确保在地图范围内
    for pos in starts + targets:
        if not (0 <= pos[0] < map_size[0] and 0 <= pos[1] < map_size[1]):
            raise ValueError(f"位置 {pos} 超出地图范围 {map_size}")
    
    grid._agents_xy = np.array(starts)
    grid._targets_xy = np.array(targets)
    
    # 重新初始化环境状态
    env.reset()
    
    # 确保初始状态正确
    current_positions = grid.get_agents_xy()
    if not np.array_equal(current_positions, starts):
        print(f"警告：初始位置不匹配！预期：{starts}，实际：{current_positions}")
        grid._agents_xy = np.array(starts)
    
    # 初始化路径记录
    agents_paths = [[] for _ in range(num_agents)]
    for i in range(num_agents):
        agents_paths[i].append(tuple(starts[i]))
    
    print("已设置智能体和目标位置")
    print(f"智能体位置: {grid.get_agents_xy()}")
    print(f"目标位置: {grid.get_targets_xy()}")
    
    done = False
    step = 0
    
    while not done and step < 100:
        # 获取当前位置
        current_positions = grid.get_agents_xy()
        print(f"\nStep {step}:")
        print(f"当前位置: {current_positions}")
        
        # 检查是否所有智能体都到达目标
        all_reached = True
        for i, (pos, target) in enumerate(zip(current_positions, targets)):
            if not np.array_equal(pos, target):
                all_reached = False
                break
        
        if all_reached:
            print(f"\n所有智能体在第 {step} 步到达目标！")
            break
        
        # 选择动作
        actions = []
        for i, model in enumerate(models):
            # 如果该智能体已到达目标，则不再移动
            if np.array_equal(current_positions[i], targets[i]):
                actions.append(0)  # 停止移动
                continue
                
            with torch.no_grad():
                state_tensor = torch.FloatTensor(states[i])
                q_values = model(state_tensor)
                action = q_values.max(1)[1].item()
                
                # 验证动作的有效性
                dx, dy = ACTIONS[action]
                x, y = current_positions[i]
                new_x, new_y = x + dx, y + dy
                
                # 如果新位置超出范围或撞到障碍物，则保持不动
                if not (0 <= new_x < map_size[0] and 0 <= new_y < map_size[1]) or \
                   grid.obstacles[new_x, new_y]:
                    action = 0  # 不动
                
                actions.append(action)
        
        print(f"选择的动作: {actions}")
        
        # 执行动作
        try:
            next_states, rewards, terminated, truncated, info = env.step(actions)
            done = any(terminated) or any(truncated)
            
            # 记录新位置
            new_positions = grid.get_agents_xy()
            print(f"新位置: {new_positions}")
            for i in range(num_agents):
                agents_paths[i].append(tuple(new_positions[i]))
            
            states = next_states
            step += 1
            
        except IndexError as e:
            print(f"执行动作时出错: {e}")
            print("当前状态:")
            print(f"- 动作: {actions}")
            print(f"- 位置: {current_positions}")
            break
    
    if not done and not all_reached:
        print("\n未能在规定步数内完成任务。")
    
    # 创建动画
    fig, ax = plt.subplots(figsize=(8, 8))
    markers = []
    
    for i in range(num_agents):
        marker, = ax.plot([], [], 'o', markersize=10, color=colors[i], label=f'Agent {i}')
        markers.append(marker)
    
    def init():
        draw_grid(ax, map_size, obstacles, starts, targets)
        for marker in markers:
            marker.set_data([], [])
        return markers
    
    def update(frame):
        draw_grid(ax, map_size, obstacles, starts, targets)
        for i, (marker, path) in enumerate(zip(markers, agents_paths)):
            if frame < len(path):
                x, y = path[frame]
            else:
                x, y = path[-1]
            marker.set_data([x], [y])
            
            # 只绘制到当前帧的路径
            if frame > 0:
                path_x = [p[0] for p in path[:frame+1]]
                path_y = [p[1] for p in path[:frame+1]]
                ax.plot(path_x, path_y, '--', color=colors[i], alpha=0.5)
        
        ax.set_title(f"Time Step: {frame}")
        return markers
    
    max_steps = max(len(path) for path in agents_paths)
    ani = FuncAnimation(fig, update, frames=max_steps, init_func=init,
                       interval=500, blit=True)
    plt.legend()
    plt.show()
    
    return agents_paths

if __name__ == "__main__":
    # 示例地图配置
    test_maps = [
        {
            'map_size': (8, 8),
            'obstacles': [(3, 3), (3, 4), (4, 3), (4, 4)],  # 中心有一个2x2的障碍物
            'starts': [(0, 0), (7, 7)],  # 两个智能体的起点
            'targets': [(7, 7), (0, 0)]   # 两个智能体的终点
        },
        {
            'map_size': (8, 8),
            'obstacles': [(x, 3) for x in range(1, 7)],  # 中间有一道墙，两端有门
            'starts': [(0, 0), (0, 7)],
            'targets': [(7, 7), (7, 0)]
        }
    ]
    
    # 加载模型
    model_type = input("Use best model or final model? (best/final): ").lower()
    if model_type not in ['best', 'final']:
        print("Invalid choice. Using final model by default.")
        model_type = 'final'
    
    model_paths = [f"models/agent_{i}_{model_type}.pth" for i in range(2)]
    
    # 测试每个地图
    for i, test_map in enumerate(test_maps):
        print(f"\n测试地图 {i + 1}")
        try:
            paths = test_model_on_map(
                model_paths,
                map_size=test_map['map_size'],
                obstacles=test_map['obstacles'],
                starts=test_map['starts'],
                targets=test_map['targets']
            )
            
            # 打印路径信息
            for j, path in enumerate(paths):
                print(f"Agent {j} 路径: {path}")
        except Exception as e:
            print(f"测试地图 {i + 1} 时发生错误: {str(e)}")
            continue 