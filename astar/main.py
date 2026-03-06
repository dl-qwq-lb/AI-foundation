"""
main.py - 主程序入口模块
地位与作用：本模块是程序的入口点，负责命令行参数解析和程序流程控制。
          它连接了各个模块，提供了用户友好的界面。
          通过本模块，用户可以方便地配置和运行实验，获取实验结果。

          python main.py --initial ./data/initstate.txt --output ./results/solution.txt --heuristic h4

"""

import argparse
import sys
import time
from src.astar import AStarSolver
from src.utils import load_state_from_file, save_solution_to_file, print_solution_path, is_solvable
from src.utils import create_random_state


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='八数码问题A*算法求解器',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认启发函数(h2)求解
  python main.py --initial data/initial_states.txt

  # 使用h1启发函数
  python main.py --initial data/initial_states.txt --heuristic h1

  # 详细输出并保存结果
  python main.py --initial data/initial_states.txt --verbose --output results/solution.txt

  # 生成随机初始状态并求解
  python main.py --random 20 --heuristic h2 --verbose
        """
    )

    # 输入选项（互斥）
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--initial', type=str,
                             help='初始状态文件路径')
    input_group.add_argument('--random', type=int, metavar='STEPS',
                             help='生成随机初始状态（从目标状态随机移动STEPS步）')

    # 其他参数
    parser.add_argument('--goal', type=str, default='data/goal_state.txt',
                        help='目标状态文件路径（默认: data/goal_state.txt）')
    parser.add_argument('--heuristic', type=str, default='h2',
                        choices=['h1', 'h2', 'h3', 'h4'],
                        help='启发函数选择（默认: h2）')
    parser.add_argument('--output', type=str,
                        help='输出文件路径（保存解决方案）')
    parser.add_argument('--verbose', action='store_true',
                        help='详细输出模式（显示所有中间状态）')
    parser.add_argument('--max-iterations', type=int, default=100000,
                        help='最大迭代次数（默认: 100000）')
    parser.add_argument('--quiet', action='store_true',
                        help='安静模式（只显示最终结果）')

    return parser.parse_args()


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


def main():
    """主函数"""
    args = parse_arguments()

    # 加载目标状态
    if args.quiet:
        print("正在求解八数码问题...")

    goal_state = load_state_from_file(args.goal)
    if goal_state is None:
        sys.exit(1)

    # 创建初始状态
    if args.initial:
        initial_state = load_state_from_file(args.initial)
        if initial_state is None:
            sys.exit(1)
    elif args.random:
        # 生成随机状态
        print(f"生成随机初始状态（从目标状态随机移动 {args.random} 步）...")
        initial_state = create_random_state(goal_state, args.random)
        print("随机初始状态:")
        print(initial_state)

    # 检查问题是否可解
    if not is_solvable(initial_state, goal_state):
        print("错误: 该八数码问题无解！")
        print("提示: 对于3x3八数码，逆序数为偶数时可解")
        sys.exit(1)

    # 打印初始信息
    if not args.quiet:
        print("=" * 60)
        print("八数码问题A*算法求解")
        print("=" * 60)
        print(f"初始状态:")
        print(initial_state)
        print(f"目标状态:")
        print(goal_state)
        print(f"使用启发函数: {args.heuristic}")
        print("-" * 60)

    # 创建求解器
    solver = AStarSolver(heuristic_name=args.heuristic)

    # 记录开始时间
    start_time = time.time()

    # 求解
    solution_path, stats = solver.solve(initial_state, goal_state, max_iterations=args.max_iterations)

    # 记录结束时间
    end_time = time.time()
    elapsed_time = end_time - start_time

    # 添加时间统计
    stats['time_elapsed'] = elapsed_time

    # 输出结果
    if not args.quiet:
        print("\n" + "=" * 60)

    if solution_path:
        print(f"✓ 找到解决方案！")
        print(f"   路径长度: {stats['path_length']} 步")
        print(f"   扩展节点数: {stats['nodes_expanded']}")
        print(f"   生成节点数: {stats['nodes_generated']}")
        print(f"   搜索深度: {stats['search_depth']}")
        print(f"   耗时: {elapsed_time:.3f} 秒")

        # 详细输出
        if args.verbose:
            print_solution_path(solution_path)

        # 保存结果到文件
        if args.output:
            save_solution_to_file(solution_path, args.output)
            print(f"   解决方案已保存到: {args.output}")
    else:
        print("✗ 未找到解决方案！")
        print(f"   扩展节点数: {stats['nodes_expanded']}")
        print(f"   生成节点数: {stats['nodes_generated']}")
        print(f"   耗时: {elapsed_time:.3f} 秒")

    if not args.quiet:
        print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())