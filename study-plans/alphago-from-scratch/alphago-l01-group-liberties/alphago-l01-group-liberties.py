import numpy as np

def go_group_liberties(board: list, row: int, col: int) -> tuple:
    """
    Returns: a tuple of two sorted coordinate lists: group and liberties.
    """
    rows, cols = len(board), len(board[0])
    color = board[row][col]
    if color == 0:
        return ([], [])

    group = {(row, col)}
    liberties = set()
    stack = [(row, col)]

    while stack:
        r, c = stack.pop()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < rows and 0 <= nc < cols:
                if board[nr][nc] == color and (nr, nc) not in group:
                    group.add((nr, nc))
                    stack.append((nr, nc))
                elif board[nr][nc] == 0:
                    liberties.add((nr, nc))

    return (sorted(group), sorted(liberties))