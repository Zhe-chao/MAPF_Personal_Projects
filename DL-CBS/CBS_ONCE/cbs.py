import numpy as np
from collections import deque
from heapq import heappush, heappop
from map import Map

class Node:
    def __init__(self, position, g_cost=0, h_cost=0, parent=None):
        self.position = position
        self.g_cost = g_cost
        self.h_cost = h_cost
        self.f_cost = g_cost + h_cost
        self.parent = parent

    def __lt__(self, other):
        return self.f_cost < other.f_cost

class Constraint:
    def __init__(self, agent, position, time):
        self.agent = agent
        self.position = position
        self.time = time

class CBSNode:
    def __init__(self, constraints=None, solution=None):
        self.constraints = constraints if constraints is not None else []
        self.solution = solution if solution is not None else []
        self.cost = sum(len(path) for path in solution) if solution else 0

    def __lt__(self, other):
        return self.cost < other.cost

class CBS:
    def __init__(self, map_obj, starts, goals):
        self.map = map_obj
        self.starts = starts
        self.goals = goals
        self.num_agents = len(starts)

    def get_neighbors(self, position):
        x, y = position
        neighbors = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0), (0, 0)]:  # 包括等待动作
            new_x, new_y = x + dx, y + dy
            if self.map.is_valid(new_x, new_y):
                neighbors.append((new_x, new_y))
        return neighbors

    def manhattan_distance(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def find_path(self, agent, start, goal, constraints):
        open_set = []
        closed_set = set()
        start_node = Node(start, 0, self.manhattan_distance(start, goal))
        heappush(open_set, start_node)
        
        while open_set:
            current = heappop(open_set)
            if current.position == goal:
                path = []
                while current:
                    path.append(current.position)
                    current = current.parent
                return path[::-1]
            
            closed_set.add(current.position)
            
            for next_pos in self.get_neighbors(current.position):
                if next_pos in closed_set:
                    continue
                
                # 检查约束
                is_constrained = False
                for constraint in constraints:
                    if (constraint.agent == agent and 
                        constraint.position == next_pos and 
                        current.g_cost + 1 == constraint.time):
                        is_constrained = True
                        break
                
                if is_constrained:
                    continue
                
                g_cost = current.g_cost + 1
                h_cost = self.manhattan_distance(next_pos, goal)
                next_node = Node(next_pos, g_cost, h_cost, current)
                heappush(open_set, next_node)
        
        return None

    def find_conflict(self, paths):
        for t in range(max(len(path) for path in paths)):
            for i in range(self.num_agents):
                for j in range(i + 1, self.num_agents):
                    if t >= len(paths[i]) or t >= len(paths[j]):
                        continue
                    
                    # 顶点冲突
                    if paths[i][t] == paths[j][t]:
                        return (i, j, paths[i][t], t)
                    
                    # 边冲突
                    if t > 0 and paths[i][t] == paths[j][t-1] and paths[i][t-1] == paths[j][t]:
                        return (i, j, paths[i][t], t)
        
        return None

    def solve(self):
        open_set = []
        root = CBSNode()
        root.solution = []
        
        # 为每个智能体找到初始路径
        for i in range(self.num_agents):
            path = self.find_path(i, self.starts[i], self.goals[i], [])
            if path is None:
                return None
            root.solution.append(path)
        
        heappush(open_set, root)
        
        while open_set:
            current = heappop(open_set)
            conflict = self.find_conflict(current.solution)
            
            if conflict is None:
                return current.solution
            
            i, j, position, time = conflict
            
            # 为智能体i创建新的约束
            new_constraints_i = current.constraints + [Constraint(i, position, time)]
            new_solution_i = []
            for k in range(self.num_agents):
                if k == i:
                    path = self.find_path(k, self.starts[k], self.goals[k], new_constraints_i)
                else:
                    path = current.solution[k]
                if path is None:
                    break
                new_solution_i.append(path)
            
            if len(new_solution_i) == self.num_agents:
                child_i = CBSNode(new_constraints_i, new_solution_i)
                heappush(open_set, child_i)
            
            # 为智能体j创建新的约束
            new_constraints_j = current.constraints + [Constraint(j, position, time)]
            new_solution_j = []
            for k in range(self.num_agents):
                if k == j:
                    path = self.find_path(k, self.starts[k], self.goals[k], new_constraints_j)
                else:
                    path = current.solution[k]
                if path is None:
                    break
                new_solution_j.append(path)
            
            if len(new_solution_j) == self.num_agents:
                child_j = CBSNode(new_constraints_j, new_solution_j)
                heappush(open_set, child_j)
        
        return None

def main():
    # 创建20*20的地图
    obstacles = [
        # 创建一些障碍物形成迷宫般的环境
        (5, 5), (5, 6), (5, 7), (5, 8), (5, 9),
        (15, 10), (15, 11), (15, 12), (15, 13), (15, 14),
        (8, 15), (9, 15), (10, 15), (11, 15),
        (8, 5), (9, 5), (10, 5), (11, 5),
        (2, 12), (3, 12), (4, 12),
        (16, 3), (16, 4), (16, 5), (16, 6),
        (12, 8), (13, 8), (14, 8)
    ]
    map_obj = Map(20, 20, obstacles)
    
    # 定义5个智能体的起点和终点
    starts = [
        (0, 0),    # 智能体1：左上角
        (0, 19),   # 智能体2：左下角
        (19, 0),   # 智能体3：右上角
        (19, 19),  # 智能体4：右下角
        (10, 10)   # 智能体5：中心
    ]
    
    goals = [
        (19, 19),  # 智能体1：右下角
        (19, 0),   # 智能体2：右上角
        (0, 19),   # 智能体3：左下角
        (0, 0),    # 智能体4：左上角
        (10, 0)    # 智能体5：上边中心
    ]
    
    # 创建CBS求解器并求解
    cbs = CBS(map_obj, starts, goals)
    solution = cbs.solve()
    
    if solution:
        print("找到解决方案！")
        print("路径长度：")
        for i, path in enumerate(solution):
            print(f"智能体 {i+1}: {len(path)} 步")
        print("\n显示集成可视化界面...")
        map_obj.visualize_integrated(solution)
    else:
        print("未找到解决方案！")

if __name__ == "__main__":
    main() 