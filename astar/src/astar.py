import heapq
from collections import defaultdict


class AStarSolver:
    def __init__(self, heuristic_name='h2'):
        from .heuristics import HeuristicFactory
        self.heuristic = HeuristicFactory.get_heuristic(heuristic_name)
        self.heuristic_name = heuristic_name
        self.open_list = []  # 优先队列，元素为 (f, node)
        self.closed_set = set()  # 已访问状态集合
        self.parent_map = {}  # 父节点映射 {state_string: (parent_state, move)}
        self.g_values = defaultdict(lambda: float('inf'))  # g值记录
        self.nodes_expanded = 0  # 扩展节点数
        self.nodes_generated = 0  # 生成节点数
        self.solution_path = None  # 解决方案路径

    def solve(self, initial_state, goal_state, max_iterations=100000):
        # 重置状态
        self._reset()

        # 初始化
        initial_state_str = initial_state.to_string()
        self.g_values[initial_state_str] = 0
        initial_state.h = self.heuristic(initial_state, goal_state)
        initial_state.f = initial_state.g + initial_state.h
        heapq.heappush(self.open_list, (initial_state.f, initial_state))

        iteration = 0
        while self.open_list and iteration < max_iterations:
            iteration += 1

            _, current = heapq.heappop(self.open_list)
            current_str = current.to_string()

            if current_str in self.closed_set:
                continue

            self.closed_set.add(current_str)
            self.nodes_expanded += 1

            # 目标检测
            if current.is_goal(goal_state):
                self.solution_path = self._reconstruct_path(current)
                stats = self.get_statistics()
                stats['iterations'] = iteration
                return self.solution_path, stats

            # 生成所有可能的子状态
            for move in current.get_possible_moves():
                neighbor = current.move(move)
                self.nodes_generated += 1
                neighbor_str = neighbor.to_string()

                temp_g = current.g + 1
                if neighbor_str in self.closed_set and temp_g >= self.g_values[neighbor_str]:
                    continue

                if temp_g < self.g_values[neighbor_str]:
                    # 更新父节点和移动方向
                    self.parent_map[neighbor_str] = (current_str, move)
                    self.g_values[neighbor_str] = temp_g

                    # 计算启发值和f值
                    neighbor.h = self.heuristic(neighbor, goal_state)
                    neighbor.f = temp_g + neighbor.h

                    # 添加到OPEN表
                    heapq.heappush(self.open_list, (neighbor.f, neighbor))

        # OPEN表为空或达到最大迭代次数，未找到解
        print(f"未找到解决方案，迭代次数: {iteration}")
        stats = self.get_statistics()
        stats['iterations'] = iteration
        return None, stats

    def _reconstruct_path(self, final_state):
        path = []
        moves = []

        # 回溯到初始状态
        current = final_state
        while current is not None:
            path.append(current)
            if hasattr(current, 'move_direction') and current.move_direction:
                moves.append(current.move_direction)
            current = current.parent

        # 反转路径，使从初始状态到目标状态
        path.reverse()
        moves.reverse()

        # 将移动方向添加到路径中的状态
        for i, state in enumerate(path):
            if i < len(moves):
                # 为路径中的状态添加移动方向属性，以便展示
                state.move_from_parent = moves[i] if i > 0 else None

        return path

    def _reset(self):
        """重置求解器状态"""
        self.open_list = []
        self.closed_set.clear()
        self.parent_map.clear()
        self.g_values.clear()
        self.nodes_expanded = 0
        self.nodes_generated = 0
        self.solution_path = None

    def get_statistics(self):
        path_length = 0
        if self.solution_path:
            path_length = len(self.solution_path) - 1  # 步数 = 状态数 - 1

        return {
            'heuristic': self.heuristic_name,
            'nodes_expanded': self.nodes_expanded,
            'nodes_generated': self.nodes_generated,
            'path_length': path_length,
            'search_depth': max(self.g_values.values()) if self.g_values else 0
        }