"""
utils.py - 工具函数模块
地位与作用：本模块提供辅助功能，如文件I/O、状态验证、结果展示等。
          提高了代码的复用性和可维护性，使主程序更简洁。
          实验报告中的中间结果展示等功能依赖于此模块。
"""
from .puzzle import PuzzleState

def load_state_from_file(filepath):
    """
    从文件加载八数码状态

    Args:
        filepath: 文件路径

    Returns:
        PuzzleState: 加载的状态
    """
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        # 处理可能的空行和注释
        board_data = []
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                # 支持多种格式: "1 2 3" 或 "1,2,3" 或 "123"
                if ' ' in line:
                    row = [int(x) for x in line.split()]
                elif ',' in line:
                    row = [int(x) for x in line.split(',')]
                else:
                    row = [int(x) for x in line]
                board_data.append(row)

        # 如果是9个数字的一行，转换为3x3
        if len(board_data) == 1 and len(board_data[0]) == 9:
            flat = board_data[0]
            board_data = [[flat[i * 3 + j] for j in range(3)] for i in range(3)]

        return PuzzleState(board_data)

    except FileNotFoundError:
        print(f"错误: 文件 '{filepath}' 未找到")
        return None
    except Exception as e:
        print(f"错误: 加载文件时出错 - {e}")
        return None


def save_solution_to_file(solution_path, filepath, include_board=True):
    """
    保存解决方案到文件

    Args:
        solution_path: 解决方案路径（状态列表）
        filepath: 输出文件路径
        include_board: 是否包含棋盘状态
    """
    if not solution_path:
        print("错误: 没有解决方案可保存")
        return

    try:
        with open(filepath, 'w') as f:
            f.write(f"solution of 8 \n")
            f.write(f"path length: {len(solution_path) - 1} step\n")
            f.write(f"condition num: {len(solution_path)}\n")
            f.write("=" * 50 + "\n\n")

            for i, state in enumerate(solution_path):
                f.write(f"step {i}:\n")
                if hasattr(state, 'move_from_parent') and state.move_from_parent:
                    move_desc = {
                        'U': 'up',
                        'D': 'down',
                        'L': 'left',
                        'R': 'right'
                    }.get(state.move_from_parent, state.move_from_parent)
                    f.write(f"movement: {move_desc}\n")

                if include_board:
                    f.write(str(state) + "\n")

                f.write("\n")

    except Exception as e:
        print(f"错误: 保存文件时出错 - {e}")


def print_state(state, show_move=True):
    """
    美观地打印状态

    Args:
        state: PuzzleState对象
        show_move: 是否显示移动方向
    """
    if show_move and hasattr(state, 'move_from_parent') and state.move_from_parent:
        move_desc = {
            'U': '↑ 上移',
            'D': '↓ 下移',
            'L': '← 左移',
            'R': '→ 右移'
        }.get(state.move_from_parent, state.move_from_parent)
        print(f"移动: {move_desc}")

    print("+---+---+---+")
    for row in state.board:
        print("|", end="")
        for cell in row:
            if cell == 0:
                print("   |", end="")
            else:
                print(f" {cell} |", end="")
        print("\n+---+---+---+")
    print()


def print_solution_path(solution_path, step_limit=20):
    """
    打印解决方案路径

    Args:
        solution_path: 解决方案路径（状态列表）
        step_limit: 最大显示步数（避免过长输出）
    """
    if not solution_path:
        print("没有解决方案")
        return

    total_steps = len(solution_path) - 1
    print(f"solution( {total_steps} step):")
    print("=" * 50)

    # 如果步数太多，只显示部分
    if total_steps > step_limit:
        print(f"path is too long, just show first {step_limit // 2} step and last {step_limit // 2} step")

        # 显示前几步
        for i in range(min(step_limit // 2, len(solution_path))):
            print(f"\nstep {i}:")
            print_state(solution_path[i])

        print("... modstep omitted...\n")

        # 显示最后几步
        for i in range(max(len(solution_path) - step_limit // 2, step_limit // 2), len(solution_path)):
            print(f"\step {i}:")
            print_state(solution_path[i])
    else:
        # 显示全部步骤
        for i, state in enumerate(solution_path):
            print(f"\nstep {i}:")
            print_state(state)

    print("=" * 50)


def is_solvable(state_i, state_g):
    """
    判断八数码是否可解

    原理：将状态展开为一维数组（忽略空白格），计算逆序数。
          对于3x3八数码，逆序数为偶数时可解。

    Args:
        state: PuzzleState对象

    Returns:
        bool: 可解返回True，否则返回False
    """
    # 展开为一维数组（排除空白格0）
    flat_i = []
    for i in range(3):
        for j in range(3):
            if state_i.board[i][j] != 0:
                flat_i.append(state_i.board[i][j])
    flat_g = []
    for i in range(3):
        for j in range(3):
            if state_g.board[i][j] != 0:
                flat_g.append(state_g.board[i][j])

    # 计算逆序数
    inversions_i = 0
    inversions_g = 0
    n = len(flat_i)
    for i in range(n):
        for j in range(i + 1, n):
            if flat_i[i] > flat_i[j]:
                inversions_i += 1

    n = len(flat_g)
    for i in range(n):
        for j in range(i + 1, n):
            if flat_g[i] > flat_g[j]:
                inversions_g += 1
    # 对于3x3八数码，逆序数为偶数时可解
    return (inversions_i % 2) == (inversions_g % 2)


def create_random_state(goal_state, steps=20):
    """
    创建随机状态（通过从目标状态随机移动若干步）

    Args:
        goal_state: 目标状态
        steps: 随机移动步数

    Returns:
        PuzzleState: 随机状态
    """
    import random
    current = goal_state
    for _ in range(steps):
        moves = current.get_possible_moves()
        move = random.choice(moves)
        current = current.move(move)
    return current