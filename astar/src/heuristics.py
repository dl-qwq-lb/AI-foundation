def h1_misplaced_tiles(current_state, goal_state):

    count = 0
    for i in range(3):
        for j in range(3):
            # 空白格不计算在内
            if current_state.board[i][j] != 0 and current_state.board[i][j] != goal_state.board[i][j]:
                count += 1
    return count

def h2_manhattan_distance(current_state, goal_state):

    goal_positions = {}
    for i in range(3):
        for j in range(3):
            goal_positions[goal_state.board[i][j]] = (i, j)

    distance = 0
    for i in range(3):
        for j in range(3):
            tile = current_state.board[i][j]
            # 空白格不计算在内
            if tile != 0:
                goal_i, goal_j = goal_positions[tile]
                distance += abs(i - goal_i) + abs(j - goal_j)

    return distance


def h3_reversal_penalty(current_state, goal_state, multiplier=3):
    # 创建目标状态的位置映射
    goal_positions = {}
    for i in range(3):
        for j in range(3):
            goal_positions[goal_state.board[i][j]] = (i, j)

    # 定义相邻关系（不考虑斜对角）
    directions = [(0, 1), (1, 0)]  # 右和下，避免重复计算

    reversal_count = 0

    # 检查所有相邻对
    for i in range(3):
        for j in range(3):
            # 检查右邻居
            if j < 2:
                a = current_state.board[i][j]
                b = current_state.board[i][j + 1]
                # 两个都不是空白格
                if a != 0 and b != 0:
                    # 获取它们在目标状态中的位置
                    a_goal = goal_positions[a]
                    b_goal = goal_positions[b]
                    # 检查在目标状态中是否相邻
                    if (abs(a_goal[0] - b_goal[0]) == 1 and a_goal[1] == b_goal[1]) or \
                            (a_goal[0] == b_goal[0] and abs(a_goal[1] - b_goal[1]) == 1):
                        # 检查是否位置相反
                        if (a_goal[0] == i and a_goal[1] == j + 1 and
                                b_goal[0] == i and b_goal[1] == j):
                            reversal_count += 1

            # 检查下邻居
            if i < 2:
                a = current_state.board[i][j]
                b = current_state.board[i + 1][j]
                # 两个都不是空白格
                if a != 0 and b != 0:
                    # 获取它们在目标状态中的位置
                    a_goal = goal_positions[a]
                    b_goal = goal_positions[b]
                    # 检查在目标状态中是否相邻
                    if (abs(a_goal[0] - b_goal[0]) == 1 and a_goal[1] == b_goal[1]) or \
                            (a_goal[0] == b_goal[0] and abs(a_goal[1] - b_goal[1]) == 1):
                        # 检查是否位置相反
                        if (a_goal[0] == i + 1 and a_goal[1] == j and
                                b_goal[0] == i and b_goal[1] == j):
                            reversal_count += 1

    return reversal_count * multiplier


def h4_combined(current_state, goal_state):

    misplaced = h1_misplaced_tiles(current_state, goal_state)
    reversal = h3_reversal_penalty(current_state, goal_state, multiplier=1)  # 这里用1倍，下面会乘3

    return misplaced + reversal * 3


class HeuristicFactory:

    @staticmethod
    def get_heuristic(name):
        heuristics = {
            'h1': h1_misplaced_tiles,
            'h2': h2_manhattan_distance,
            'h3': h3_reversal_penalty,
            'h4': h4_combined
        }

        if name not in heuristics:
            print(f"警告: 启发函数 '{name}' 不存在，使用默认的 h2")
            return h2_manhattan_distance

        return heuristics[name]