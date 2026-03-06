class PuzzleState:
    def __init__(self, board, parent=None, move_direction=None, g=0):
        if isinstance(board, str):
            # 字符串表示，如"283104765"
            self.board = [[int(board[i*3+j]) for j in range(3)] for i in range(3)]
        elif len(board) == 9:
            # 9元素列表
            self.board = [[board[i*3+j] for j in range(3)] for i in range(3)]
        else:
            # 3x3列表
            self.board = [row[:] for row in board]  # 深拷贝

        self.parent = parent
        self.move_direction = move_direction
        self.g = g
        self.h = 0  # 启发函数值
        self.f = 0  # 总估价

    def __eq__(self, other):
        """判断两个状态是否相等"""
        if not isinstance(other, PuzzleState):
            return False
        return self.board == other.board

    def __hash__(self):
        """哈希函数，用于集合去重（将3x3列表转换为元组）"""
        return hash(tuple(tuple(row) for row in self.board))

    def __lt__(self, other):
        """比较函数，用于优先队列排序（按f值比较）"""
        return self.f < other.f

    def __str__(self):
        """字符串表示"""
        return '\n'.join([' '.join(str(cell) if cell != 0 else ' ' for cell in row) for row in self.board])

    def get_possible_moves(self):
        moves = []
        blank_row, blank_col = self.get_blank_position()

        # 上移：空白格不在第一行
        if blank_row > 0:
            moves.append('U')
        # 下移：空白格不在最后一行
        if blank_row < 2:
            moves.append('D')
        # 左移：空白格不在第一列
        if blank_col > 0:
            moves.append('L')
        # 右移：空白格不在最后一列
        if blank_col < 2:
            moves.append('R')

        return moves

    def move(self, direction):

        blank_row, blank_col = self.get_blank_position()
        new_board = [row[:] for row in self.board]  # 深拷贝当前棋盘

        if direction == 'U':  # 上移
            new_board[blank_row][blank_col], new_board[blank_row-1][blank_col] = \
                new_board[blank_row-1][blank_col], new_board[blank_row][blank_col]
        elif direction == 'D':  # 下移
            new_board[blank_row][blank_col], new_board[blank_row+1][blank_col] = \
                new_board[blank_row+1][blank_col], new_board[blank_row][blank_col]
        elif direction == 'L':  # 左移
            new_board[blank_row][blank_col], new_board[blank_row][blank_col-1] = \
                new_board[blank_row][blank_col-1], new_board[blank_row][blank_col]
        elif direction == 'R':  # 右移
            new_board[blank_row][blank_col], new_board[blank_row][blank_col+1] = \
                new_board[blank_row][blank_col+1], new_board[blank_row][blank_col]
        else:
            raise ValueError(f"无效的移动方向: {direction}")

        # 创建新状态，父节点为当前状态，g值加1
        return PuzzleState(new_board, parent=self, move_direction=direction, g=self.g+1)

    def is_goal(self, goal_state):
        return self.board == goal_state.board

    def get_blank_position(self):
        for i in range(3):
            for j in range(3):
                if self.board[i][j] == 0:
                    return i, j
        raise ValueError("棋盘中没有空白格（0）")

    def to_string(self):
        return ''.join(str(self.board[i][j]) for i in range(3) for j in range(3))

    def get_board(self):
        """获取棋盘的深拷贝"""
        return [row[:] for row in self.board]