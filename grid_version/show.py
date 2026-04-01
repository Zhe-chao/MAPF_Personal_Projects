import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

agents_paths = [
    [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)],  # Agent 0
    [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2)],  # Agent 1
    [(4, 4), (3, 4), (2, 4), (2, 3), (1, 3)]   # Agent 2
]

# 绘制基础地图
def draw_grid(map_size=(5, 5), obstacles=None):
    fig, ax = plt.subplots()
    ax.set_xticks(np.arange(-0.5, map_size[0], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, map_size[1], 1), minor=True)
    ax.grid(which="minor", color="black", linestyle='-', linewidth=2)
    ax.tick_params(which="minor", size=0)
    ax.set_xlim(-0.5, map_size[0]-0.5)
    ax.set_ylim(-0.5, map_size[1]-0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    if obstacles:
        for (x, y) in obstacles:
            ax.add_patch(plt.Rectangle((x-0.5, y-0.5), 1, 1, color='gray'))
    return fig, ax

fig, ax = draw_grid(map_size=(5, 5), obstacles=[(1, 1), (3, 3)])

# 初始化智能体标记
colors = ['red', 'blue', 'green']
markers = []
for i in range(len(agents_paths)):
    marker, = ax.plot([], [], 'o', markersize=10, color=colors[i], label=f'Agent {i}')
    markers.append(marker)
plt.legend()

# 动画更新函数
max_steps = max(len(path) for path in agents_paths)
def update(frame):
    for i, (marker, path) in enumerate(zip(markers, agents_paths)):
        if frame < len(path):
            x, y = path[frame]
        else:
            x, y = path[-1]
        marker.set_data([x], [y])  # 注意这里修改为列表
    ax.set_title(f"Time Step: {frame}")
    return markers

ani = FuncAnimation(fig, update, frames=max_steps, interval=500, blit=True)

plt.show()
