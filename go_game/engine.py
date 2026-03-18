from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

Point = tuple[int, int]


class Color(str, Enum):
    EMPTY = "."
    BLACK = "B"
    WHITE = "W"

    @property
    def opponent(self) -> "Color":
        if self is Color.BLACK:
            return Color.WHITE
        if self is Color.WHITE:
            return Color.BLACK
        raise ValueError("Empty intersections do not have an opponent.")


@dataclass(frozen=True)
class Move:
    kind: str
    point: Point | None = None

    @classmethod
    def play(cls, row: int, col: int) -> "Move":
        return cls("play", (row, col))

    @classmethod
    def pass_turn(cls) -> "Move":
        return cls("pass", None)

    @property
    def is_pass(self) -> bool:
        return self.kind == "pass"

    @property
    def is_play(self) -> bool:
        return self.kind == "play"


class GoBoard:
    BLACK = Color.BLACK
    WHITE = Color.WHITE
    EMPTY = Color.EMPTY
    Move = Move
    Color = Color

    def __init__(
        self,
        size: int = 9,
        grid: list[list[Color]] | None = None,
        next_player: Color = Color.BLACK,
        captures: dict[Color, int] | None = None,
        consecutive_passes: int = 0,
        history: set[tuple[str, str]] | None = None,
        last_move: Move | None = None,
    ) -> None:
        if size < 5:
            raise ValueError("Board size must be at least 5.")
        self.size = size
        self.grid = grid or [[Color.EMPTY for _ in range(size)] for _ in range(size)]
        self.next_player = next_player
        self.captures = captures or {Color.BLACK: 0, Color.WHITE: 0}
        self.consecutive_passes = consecutive_passes
        self.last_move = last_move
        self.history = history or set()
        if not self.history:
            self.history.add(self.state_key())

    def copy(self) -> "GoBoard":
        return GoBoard(
            size=self.size,
            grid=[row[:] for row in self.grid],
            next_player=self.next_player,
            captures=dict(self.captures),
            consecutive_passes=self.consecutive_passes,
            history=set(self.history),
            last_move=self.last_move,
        )

    def state_key(self) -> tuple[str, str]:
        return self.next_player.value, self.serialize_grid()

    def serialize_grid(self) -> str:
        return "".join(stone.value for row in self.grid for stone in row)

    def is_on_board(self, point: Point) -> bool:
        row, col = point
        return 0 <= row < self.size and 0 <= col < self.size

    def get(self, point: Point) -> Color:
        row, col = point
        return self.grid[row][col]

    def set(self, point: Point, color: Color) -> None:
        row, col = point
        self.grid[row][col] = color

    def neighbors(self, point: Point) -> list[Point]:
        row, col = point
        candidates = [(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)]
        return [candidate for candidate in candidates if self.is_on_board(candidate)]

    def diagonals(self, point: Point) -> list[Point]:
        row, col = point
        candidates = [
            (row - 1, col - 1),
            (row - 1, col + 1),
            (row + 1, col - 1),
            (row + 1, col + 1),
        ]
        return [candidate for candidate in candidates if self.is_on_board(candidate)]

    def collect_group(self, start: Point) -> tuple[set[Point], set[Point]]:
        color = self.get(start)
        if color is Color.EMPTY:
            return set(), set()

        stones: set[Point] = set()
        liberties: set[Point] = set()
        stack = [start]
        while stack:
            point = stack.pop()
            if point in stones:
                continue
            stones.add(point)
            for neighbor in self.neighbors(point):
                neighbor_color = self.get(neighbor)
                if neighbor_color is Color.EMPTY:
                    liberties.add(neighbor)
                elif neighbor_color is color and neighbor not in stones:
                    stack.append(neighbor)
        return stones, liberties

    def liberties_of(self, point: Point) -> set[Point]:
        _, liberties = self.collect_group(point)
        return liberties

    def is_eye(self, point: Point, color: Color) -> bool:
        if self.get(point) is not Color.EMPTY:
            return False
        return all(self.get(neighbor) is color for neighbor in self.neighbors(point))

    def is_true_eye(self, point: Point, color: Color) -> bool:
        if not self.is_eye(point, color):
            return False
        diagonals = self.diagonals(point)
        safe_corners = 0
        for diagonal in diagonals:
            diagonal_color = self.get(diagonal)
            if diagonal_color is color or diagonal_color is Color.EMPTY:
                safe_corners += 1
        if len(diagonals) == 4:
            return safe_corners >= 3
        return safe_corners == len(diagonals)

    def stone_count(self, color: Color) -> int:
        return sum(1 for row in self.grid for stone in row if stone is color)

    def total_stones(self) -> int:
        return self.stone_count(Color.BLACK) + self.stone_count(Color.WHITE)

    def iter_points(self) -> Iterable[Point]:
        for row in range(self.size):
            for col in range(self.size):
                yield row, col

    def _remove_group(self, stones: set[Point]) -> None:
        for point in stones:
            self.set(point, Color.EMPTY)

    def _play_unchecked(self, point: Point, color: Color) -> tuple[bool, int]:
        if not self.is_on_board(point) or self.get(point) is not Color.EMPTY:
            return False, 0

        self.set(point, color)
        captured = 0
        for neighbor in self.neighbors(point):
            if self.get(neighbor) is color.opponent:
                stones, liberties = self.collect_group(neighbor)
                if not liberties:
                    captured += len(stones)
                    self._remove_group(stones)

        own_group, own_liberties = self.collect_group(point)
        if not own_group or not own_liberties:
            self._remove_group(own_group or {point})
            return False, 0

        return True, captured

    def _simulate_play(self, point: Point, color: Color) -> tuple["GoBoard" | None, int]:
        candidate = self.copy()
        ok, captured = candidate._play_unchecked(point, color)
        if not ok:
            return None, 0
        candidate.next_player = color.opponent
        candidate.consecutive_passes = 0
        candidate.last_move = Move.play(*point)
        return candidate, captured

    def is_legal_move(self, move: Move, color: Color | None = None) -> bool:
        acting_color = color or self.next_player
        if acting_color is Color.EMPTY:
            return False
        if move.is_pass:
            return True
        if move.point is None:
            return False
        candidate, _ = self._simulate_play(move.point, acting_color)
        if candidate is None:
            return False
        return candidate.state_key() not in self.history

    def get_legal_moves(
        self, color: Color | None = None, include_pass: bool = True
    ) -> list[Move]:
        acting_color = color or self.next_player
        moves: list[Move] = []
        for point in self.iter_points():
            move = Move.play(*point)
            if self.is_legal_move(move, acting_color):
                moves.append(move)
        if include_pass:
            moves.append(Move.pass_turn())
        return moves

    def apply_move(self, move: Move, color: Color | None = None) -> "GoBoard":
        acting_color = color or self.next_player
        if not self.is_legal_move(move, acting_color):
            raise ValueError(f"Illegal move for {acting_color}: {move}")

        candidate = self.copy()
        if move.is_pass:
            candidate.next_player = acting_color.opponent
            candidate.consecutive_passes += 1
            candidate.last_move = move
            candidate.history.add(candidate.state_key())
            return candidate

        assert move.point is not None
        ok, captured = candidate._play_unchecked(move.point, acting_color)
        if not ok:
            raise ValueError(f"Illegal move for {acting_color}: {move}")
        candidate.captures[acting_color] += captured
        candidate.next_player = acting_color.opponent
        candidate.consecutive_passes = 0
        candidate.last_move = move
        candidate.history.add(candidate.state_key())
        return candidate

    def capture_gain(self, move: Move, color: Color | None = None) -> int:
        if move.is_pass or move.point is None:
            return 0
        acting_color = color or self.next_player
        candidate, captured = self._simulate_play(move.point, acting_color)
        if candidate is None or candidate.state_key() in self.history:
            return 0
        return captured

    def is_game_over(self) -> bool:
        return self.consecutive_passes >= 2

    def territory(self) -> dict[Color, int]:
        visited: set[Point] = set()
        territory = {Color.BLACK: 0, Color.WHITE: 0}
        for point in self.iter_points():
            if point in visited or self.get(point) is not Color.EMPTY:
                continue
            region: set[Point] = set()
            bordering_colors: set[Color] = set()
            stack = [point]
            while stack:
                current = stack.pop()
                if current in visited:
                    continue
                visited.add(current)
                region.add(current)
                for neighbor in self.neighbors(current):
                    color = self.get(neighbor)
                    if color is Color.EMPTY and neighbor not in visited:
                        stack.append(neighbor)
                    elif color is not Color.EMPTY:
                        bordering_colors.add(color)
            if len(bordering_colors) == 1:
                owner = bordering_colors.pop()
                territory[owner] += len(region)
        return territory

    def area_score(self, komi: float = 6.5) -> dict[str, float]:
        territory = self.territory()
        black_score = territory[Color.BLACK] + self.stone_count(Color.BLACK)
        white_score = territory[Color.WHITE] + self.stone_count(Color.WHITE) + komi
        return {
            "black": float(black_score),
            "white": float(white_score),
            "komi": float(komi),
            "black_territory": float(territory[Color.BLACK]),
            "white_territory": float(territory[Color.WHITE]),
            "black_stones": float(self.stone_count(Color.BLACK)),
            "white_stones": float(self.stone_count(Color.WHITE)),
            "black_captures": float(self.captures[Color.BLACK]),
            "white_captures": float(self.captures[Color.WHITE]),
        }

    def winner(self, komi: float = 6.5) -> tuple[Color, float]:
        score = self.area_score(komi=komi)
        margin = score["white"] - score["black"]
        if margin > 0:
            return Color.WHITE, margin
        return Color.BLACK, abs(margin)
