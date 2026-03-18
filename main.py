from __future__ import annotations

import argparse

from go_game.black_strategy import BlackStrategist
from go_game.engine import Color, GoBoard, Move
from go_game.white_strategy import WhiteStrategist

GO_COLUMNS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def format_point(point: tuple[int, int], size: int) -> str:
    row, col = point
    return f"{GO_COLUMNS[col]}{size - row}"


def parse_point(raw: str, size: int) -> Move:
    cleaned = raw.strip().upper()
    if cleaned == "PASS":
        return Move.pass_turn()
    if len(cleaned) < 2 or cleaned[0] not in GO_COLUMNS[:size]:
        raise ValueError("Use Go coordinates like D4 or 'pass'.")
    col = GO_COLUMNS.index(cleaned[0])
    row_value = int(cleaned[1:])
    row = size - row_value
    if not (0 <= row < size):
        raise ValueError("Row is outside the board.")
    return Move.play(row, col)


def render_board(board: GoBoard) -> str:
    header = "   " + " ".join(GO_COLUMNS[: board.size])
    rows = [header]
    for row_index in range(board.size):
        row_label = f"{board.size - row_index:>2}"
        stones = " ".join(board.grid[row_index][col].value for col in range(board.size))
        rows.append(f"{row_label} {stones} {row_label}")
    rows.append(header)
    rows.append(
        f"Captures - Black: {board.captures[Color.BLACK]} | White: {board.captures[Color.WHITE]}"
    )
    rows.append(f"Next player: {board.next_player.name.title()}")
    return "\n".join(rows)


def prompt_human_move(board: GoBoard) -> Move:
    while True:
        raw = input("Black move (e.g. D4, pass, quit): ").strip()
        if raw.lower() == "quit":
            raise KeyboardInterrupt
        try:
            move = parse_point(raw, board.size)
        except ValueError as error:
            print(error)
            continue
        if board.is_legal_move(move, Color.BLACK):
            return move
        print("That move is illegal. Try again.")


def run_game(size: int, black_mode: str, komi: float) -> None:
    board = GoBoard(size=size)
    black_player = BlackStrategist()
    white_player = WhiteStrategist()

    while not board.is_game_over():
        print()
        print(render_board(board))
        if board.next_player is Color.BLACK:
            if black_mode == "human":
                move = prompt_human_move(board)
            else:
                move = black_player.choose_move(board)
                label = "pass" if move.is_pass else format_point(move.point, board.size)
                print(f"Black plays {label}.")
        else:
            move = white_player.choose_move(board)
            label = "pass" if move.is_pass else format_point(move.point, board.size)
            print(f"White plays {label}.")
        board = board.apply_move(move)

    print()
    print(render_board(board))
    score = board.area_score(komi=komi)
    winner, margin = board.winner(komi=komi)
    print()
    print(
        "Final score:"
        f" Black {score['black']:.1f}, White {score['white']:.1f} (komi {score['komi']:.1f})"
    )
    print(f"Winner: {winner.name.title()} by {margin:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a small Go game in the terminal.")
    parser.add_argument("--size", type=int, default=9, help="Board size, usually 9, 13, or 19.")
    parser.add_argument(
        "--black",
        choices=("human", "ai"),
        default="human",
        help="Who controls black.",
    )
    parser.add_argument("--komi", type=float, default=6.5, help="White komi.")
    args = parser.parse_args()
    try:
        run_game(size=args.size, black_mode=args.black, komi=args.komi)
    except KeyboardInterrupt:
        print("\nGame ended early.")


if __name__ == "__main__":
    main()
