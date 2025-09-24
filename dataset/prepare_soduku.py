#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import random, copy, json, pathlib, argparse

SIZE = 6
SUBGRID_R, SUBGRID_C = 2, 3   # 6x6 sudoku uses 2x3 subgrids
NUMBERS = list(range(1, SIZE + 1))

def is_valid(board, row, col, num):
    # Row and column
    if num in board[row]: return False
    if num in [board[r][col] for r in range(SIZE)]: return False
    # Subgrid
    start_row, start_col = (row // SUBGRID_R) * SUBGRID_R, (col // SUBGRID_C) * SUBGRID_C
    for r in range(start_row, start_row + SUBGRID_R):
        for c in range(start_col, start_col + SUBGRID_C):
            if board[r][c] == num: return False
    return True

def solve(board):
    for row in range(SIZE):
        for col in range(SIZE):
            if board[row][col] == 0:
                for num in NUMBERS:
                    if is_valid(board, row, col, num):
                        board[row][col] = num
                        if solve(board): return True
                        board[row][col] = 0
                return False
    return True

def generate_full_solution():
    board = [[0 for _ in range(SIZE)] for _ in range(SIZE)]
    nums = NUMBERS[:]
    for row in range(SIZE):
        for col in range(SIZE):
            random.shuffle(nums)
            for num in nums:
                if is_valid(board, row, col, num):
                    board[row][col] = num
                    if solve(copy.deepcopy(board)):
                        break
                    else:
                        board[row][col] = 0
            if board[row][col] == 0:
                return generate_full_solution()  # restart if stuck
    return board

def remove_numbers(board, holes=8):
    puzzle = copy.deepcopy(board)
    count = 0
    while count < holes:
        r, c = random.randint(0, SIZE - 1), random.randint(0, SIZE - 1)
        if puzzle[r][c] != 0:
            puzzle[r][c] = 0
            count += 1
    return puzzle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="Number of puzzles to generate")
    ap.add_argument("--out", type=str, default="./input_data/sudoku6.jsonl", help="Output JSONL path")
    ap.add_argument("--holes", type=int, default=8, help="Number of blanks per puzzle")
    args = ap.parse_args()

    outp = pathlib.Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    with outp.open("w", encoding="utf-8") as f:
        for idx in range(args.n):
            solution = generate_full_solution()
            puzzle = remove_numbers(solution, holes=args.holes)
            rec = {
                "id": idx,
                "puzzle": puzzle,
                "solution": solution,
                "question": f"Solve this 6x6 Sudoku puzzle:\n{puzzle}",
                "ground_truth": str(solution),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[Done] Wrote {args.n} Sudoku puzzles to {outp}")

if __name__ == "__main__":
    main()
