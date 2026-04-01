import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

class Map:
    def __init__(self, width, height, obstacles=None):
        self.width = width
        self.height = height
        self.obstacles = obstacles if obstacles is not None else []
        self.grid = np.zeros((height, width))
        for obs in self.obstacles:
            self.grid[obs[1], obs[0]] = 1
        self.animation = None
        # 定义更多的颜色选项
        self.colors = [
            'red',          # 红色
            'blue',         # 蓝色
            'green',        # 绿色
            'purple',       # 紫色
            'orange',       # 橙色
            'brown',        # 棕色
            'pink',         # 粉色
            'gray',         # 灰色
            'olive',        # 橄榄色
            'cyan'          # 青色
        ]

    def is_valid(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y, x] == 0

    def visualize(self, paths=None, visualization_type="static"):
        """
        单独使用某种可视化方式
        paths: 包含多个智能体路径的列表
        visualization_type: 可选 "static"（静态图） 或 "animated"（动画）
        """
        if not paths:
            return

        # 计算合适的图形大小，保持网格为正方形
        grid_size = 0.5  # 每个网格的基准大小
        fig_width = 12   # 基准图形宽度
        fig_height = (self.height / self.width) * fig_width * 0.75  # 根据地图比例调整高度
        
        fig = plt.figure(figsize=(fig_width, fig_height))
        ax = plt.axes([0.1, 0.15, 0.6, 0.75])
        
        # 设置坐标轴范围，确保网格对齐
        ax.set_xlim(-0.5, self.width - 0.5)
        ax.set_ylim(self.height - 0.5, -0.5)  # 反转y轴使得原点在左上角
        
        # 设置主要网格线
        ax.set_xticks(np.arange(self.width))
        ax.set_yticks(np.arange(self.height))
        ax.grid(True, 'major', linewidth=1)
        
        # 保持坐标轴比例相等，确保网格为正方形
        ax.set_aspect('equal')
        
        # 绘制障碍物
        for obs in self.obstacles:
            ax.add_patch(Rectangle((obs[0]-0.5, obs[1]-0.5), 1, 1, 
                                 facecolor='black', alpha=0.5))
        
        if visualization_type == "static":
            # 绘制静态视图
            for i, path in enumerate(paths):
                if path:
                    path = np.array(path)
                    color = self.colors[i % len(self.colors)]  # 使用取模运算循环使用颜色
                    # 绘制路径线（不带中间点标记）
                    ax.plot(path[:, 0], path[:, 1], color=color, 
                           linewidth=2, label=f'Agent {i+1}',
                           zorder=2)
                    # 单独绘制起点和终点
                    ax.plot(path[0, 0], path[0, 1], 'o', color=color,
                           markersize=12, label=f'Start {i+1}', zorder=3)
                    ax.plot(path[-1, 0], path[-1, 1], 'x', color=color,
                           markersize=14, markeredgewidth=3, label=f'Goal {i+1}', zorder=3)
            ax.set_title('MAPF Static View')
            
        elif visualization_type == "animated":
            # 绘制动态视图
            markers = []
            for i, path in enumerate(paths):
                color = self.colors[i % len(self.colors)]  # 使用取模运算循环使用颜色
                marker, = ax.plot([], [], 'o', markersize=10, 
                                color=color, label=f'Agent {i+1}', zorder=3)
                markers.append(marker)
                
                if path:
                    goal_x, goal_y = path[-1]
                    ax.plot(goal_x, goal_y, 'x', color=color, 
                           markersize=14, markeredgewidth=3, label=f'Goal {i+1}', zorder=2)
            
            def update(frame):
                for i, (marker, path) in enumerate(zip(markers, paths)):
                    if frame < len(path):
                        x, y = path[frame]
                    else:
                        x, y = path[-1]
                    marker.set_data([x], [y])
                ax.set_title(f'Time Step: {frame}')
                return markers + [ax]
            
            max_steps = max(len(path) for path in paths)
            ani = FuncAnimation(fig, update, frames=max_steps,
                              interval=250, blit=False)  # 间隔时间改为250ms
        
        # 设置图例位置和显示范围
        ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
        plt.show()

    def visualize_integrated(self, paths=None):
        """
        集成可视化界面，包含静态和动态两种展示方式的切换按钮
        """
        if not paths:
            return

        # 计算合适的图形大小，保持网格为正方形
        grid_size = 0.5  # 每个网格的基准大小
        fig_width = 12   # 基准图形宽度
        fig_height = (self.height / self.width) * fig_width * 0.75  # 根据地图比例调整高度
        
        self.fig = plt.figure(figsize=(fig_width, fig_height))
        
        # 创建主绘图区域和按钮区域
        self.ax = plt.axes([0.1, 0.15, 0.6, 0.75])
        ax_static = plt.axes([0.2, 0.02, 0.2, 0.05])
        ax_animated = plt.axes([0.6, 0.02, 0.2, 0.05])
        
        # 创建按钮
        self.btn_static = Button(ax_static, 'Static View')
        self.btn_animated = Button(ax_animated, 'Animated View')
        
        # 存储paths以供后续使用
        self.paths = paths
        self.markers = []
        
        # 注册按钮点击事件
        self.btn_static.on_clicked(self._on_static_click)
        self.btn_animated.on_clicked(self._on_animated_click)
        
        # 默认显示静态视图
        self._draw_static()
        
        plt.show()

    def _draw_static(self):
        """绘制静态视图"""
        self.ax.clear()
        self.ax.set_position([0.1, 0.15, 0.6, 0.75])
        
        # 设置坐标轴范围，确保网格对齐
        self.ax.set_xlim(-0.5, self.width - 0.5)
        self.ax.set_ylim(self.height - 0.5, -0.5)  # 反转y轴使得原点在左上角
        
        # 设置主要网格线
        self.ax.set_xticks(np.arange(self.width))
        self.ax.set_yticks(np.arange(self.height))
        self.ax.grid(True, 'major', linewidth=1)
        
        # 保持坐标轴比例相等，确保网格为正方形
        self.ax.set_aspect('equal')
        
        # 绘制障碍物
        for obs in self.obstacles:
            self.ax.add_patch(Rectangle((obs[0]-0.5, obs[1]-0.5), 1, 1, 
                                      facecolor='black', alpha=0.5))
        
        # 绘制路径和起终点
        for i, path in enumerate(self.paths):
            if path:
                path = np.array(path)
                color = self.colors[i % len(self.colors)]  # 使用取模运算循环使用颜色
                # 绘制路径线（不带中间点标记）
                self.ax.plot(path[:, 0], path[:, 1], color=color, 
                           linewidth=2, label=f'Agent {i+1}',
                           zorder=2)
                # 单独绘制起点和终点
                self.ax.plot(path[0, 0], path[0, 1], 'o', color=color,
                           markersize=12, label=f'Start {i+1}', zorder=3)
                self.ax.plot(path[-1, 0], path[-1, 1], 'x', color=color,
                           markersize=14, markeredgewidth=3, label=f'Goal {i+1}', zorder=3)
        
        self.ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
        self.ax.set_title('MAPF Static View')
        plt.draw()

    def _prepare_animation(self):
        """准备动画显示"""
        self.ax.clear()
        self.ax.set_position([0.1, 0.15, 0.6, 0.75])
        
        # 设置坐标轴范围，确保网格对齐
        self.ax.set_xlim(-0.5, self.width - 0.5)
        self.ax.set_ylim(self.height - 0.5, -0.5)  # 反转y轴使得原点在左上角
        
        # 设置主要网格线
        self.ax.set_xticks(np.arange(self.width))
        self.ax.set_yticks(np.arange(self.height))
        self.ax.grid(True, 'major', linewidth=1)
        
        # 保持坐标轴比例相等，确保网格为正方形
        self.ax.set_aspect('equal')
        
        # 绘制障碍物
        for obs in self.obstacles:
            self.ax.add_patch(Rectangle((obs[0]-0.5, obs[1]-0.5), 1, 1, 
                                      facecolor='black', alpha=0.5))
        
        # 初始化智能体标记和终点标记
        self.markers = []
        for i, path in enumerate(self.paths):
            color = self.colors[i % len(self.colors)]  # 使用取模运算循环使用颜色
            marker, = self.ax.plot([], [], 'o', markersize=10, 
                                 color=color, label=f'Agent {i+1}', zorder=3)
            self.markers.append(marker)
            
            if path:
                goal_x, goal_y = path[-1]
                self.ax.plot(goal_x, goal_y, 'x', color=color, 
                           markersize=14, markeredgewidth=3, label=f'Goal {i+1}', zorder=2)
        
        self.ax.legend(bbox_to_anchor=(1.15, 1), loc='upper left')
        self.ax.set_title('MAPF Animation')
        plt.draw()

    def _update(self, frame):
        """动画更新函数"""
        for i, (marker, path) in enumerate(zip(self.markers, self.paths)):
            if frame < len(path):
                x, y = path[frame]
            else:
                x, y = path[-1]
            marker.set_data([x], [y])
        self.ax.set_title(f'Time Step: {frame}')
        return self.markers + [self.ax]

    def _on_static_click(self, event):
        """静态按钮点击事件"""
        if self.animation is not None:
            self.animation.event_source.stop()
        self._draw_static()

    def _on_animated_click(self, event):
        """动态按钮点击事件"""
        if self.animation is not None:
            self.animation.event_source.stop()
        self._prepare_animation()
        max_steps = max(len(path) for path in self.paths)
        self.animation = FuncAnimation(self.fig, self._update, frames=max_steps,
                                     interval=250, blit=False)  # 间隔时间改为250ms
        plt.draw()

# 创建一个示例地图
def create_example_map():
    obstacles = [
        (2, 2), (2, 3), (2, 4),
        (4, 2), (4, 3), (4, 4),
        (6, 2), (6, 3), (6, 4)
    ]
    return Map(8, 8, obstacles) 