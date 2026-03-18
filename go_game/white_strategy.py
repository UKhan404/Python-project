from __future__ import annotations

from dataclasses import dataclass

from .engine import Color, GoBoard, Move, Point


@dataclass(frozen=True)
class ScoredMove:
    move: Move
    score: float


class WhiteStrategist:
    """A tactical white-side bot with capture, defense, and shape heuristics."""

    def choose_move(self, board: GoBoard) -> Move:
        legal_moves = [
            move
            for move in board.get_legal_moves(Color.WHITE, include_pass=False)
            if move.point is not None
        ]
        if not legal_moves:
            return Move.pass_turn()

        scored_moves = [
            ScoredMove(move=move, score=self._score_move(board, move)) for move in legal_moves
        ]
        scored_moves.sort(
            key=lambda item: (
                item.score,
                -item.move.point[0],
                -item.move.point[1],
            ),
            reverse=True,
        )
        best = scored_moves[0]
        if best.score < -4 and board.area_score()["white"] > board.area_score()["black"]:
            return Move.pass_turn()
        return best.move

    def _score_move(self, board: GoBoard, move: Move) -> float:
        assert move.point is not None
        point = move.point
        candidate = board.apply_move(move, Color.WHITE)
        own_group, own_liberties = candidate.collect_group(point)

        capture_bonus = board.capture_gain(move, Color.WHITE) * 11.0
        rescue_bonus = self._rescue_bonus(board, candidate, point)
        pressure_bonus = self._pressure_bonus(candidate, point)
        connection_bonus = self._connection_bonus(board, point)
        territory_bonus = self._territory_bonus(candidate, point)
        opening_bonus = self._opening_shape_bonus(board, point)
        local_bonus = self._local_response_bonus(board, point)
        liberty_bonus = min(len(own_liberties), 4) * 1.25
        self_atari_penalty = -14.0 if len(own_liberties) <= 1 else 0.0
        eye_penalty = -10.0 if board.is_true_eye(point, Color.WHITE) else 0.0
        edge_penalty = -1.2 if self._is_empty_first_line(board, point) else 0.0
        score_swing = self._score_swing(board, candidate)

        return (
            capture_bonus
            + rescue_bonus
            + pressure_bonus
            + connection_bonus
            + territory_bonus
            + opening_bonus
            + local_bonus
            + liberty_bonus
            + self_atari_penalty
            + eye_penalty
            + edge_penalty
            + score_swing
        )

    def _rescue_bonus(self, board: GoBoard, candidate: GoBoard, point: Point) -> float:
        endangered_stones = 0
        rescued_groups = 0
        seen_groups: set[frozenset[Point]] = set()
        for neighbor in board.neighbors(point):
            if board.get(neighbor) is not Color.WHITE:
                continue
            stones, liberties = board.collect_group(neighbor)
            marker = frozenset(stones)
            if marker in seen_groups:
                continue
            seen_groups.add(marker)
            if len(liberties) == 1 and point in liberties:
                endangered_stones += len(stones)
                rescued_groups += 1
        bonus = endangered_stones * 3.5 + rescued_groups * 2.5
        new_group, new_liberties = candidate.collect_group(point)
        if endangered_stones and len(new_liberties) >= 2:
            bonus += 3.0
        if len(new_group) >= 6 and len(new_liberties) >= 3:
            bonus += 1.5
        return bonus

    def _pressure_bonus(self, candidate: GoBoard, point: Point) -> float:
        bonus = 0.0
        seen_groups: set[frozenset[Point]] = set()
        for neighbor in candidate.neighbors(point):
            if candidate.get(neighbor) is not Color.BLACK:
                continue
            stones, liberties = candidate.collect_group(neighbor)
            marker = frozenset(stones)
            if marker in seen_groups:
                continue
            seen_groups.add(marker)
            if len(liberties) == 1:
                bonus += len(stones) * 4.5 + 3.0
            elif len(liberties) == 2:
                bonus += len(stones) * 1.6
        return bonus

    def _connection_bonus(self, board: GoBoard, point: Point) -> float:
        adjacent_groups: set[frozenset[Point]] = set()
        for neighbor in board.neighbors(point):
            if board.get(neighbor) is not Color.WHITE:
                continue
            stones, _ = board.collect_group(neighbor)
            adjacent_groups.add(frozenset(stones))
        if not adjacent_groups:
            return 0.0
        bonus = (len(adjacent_groups) - 1) * 3.2
        if len(adjacent_groups) >= 2:
            bonus += 1.5
        return bonus

    def _territory_bonus(self, candidate: GoBoard, point: Point) -> float:
        territory = candidate.territory()
        point_neighbors = candidate.neighbors(point)
        allied_neighbors = sum(1 for neighbor in point_neighbors if candidate.get(neighbor) is Color.WHITE)
        return territory[Color.WHITE] * 0.08 + allied_neighbors * 0.7

    def _opening_shape_bonus(self, board: GoBoard, point: Point) -> float:
        progress = board.total_stones() / float(board.size * board.size)
        if progress > 0.35:
            return 0.0

        row, col = point
        distance_to_edge = min(row, col, board.size - 1 - row, board.size - 1 - col)
        if distance_to_edge == 2:
            return 3.0
        if distance_to_edge == 1:
            return 1.8
        if distance_to_edge == 0:
            return -2.4
        return 1.0

    def _local_response_bonus(self, board: GoBoard, point: Point) -> float:
        if board.last_move is None or board.last_move.point is None:
            return 0.0
        last_row, last_col = board.last_move.point
        row, col = point
        distance = abs(last_row - row) + abs(last_col - col)
        if distance == 1:
            return 2.8
        if distance == 2:
            return 1.3
        return 0.0

    def _score_swing(self, before: GoBoard, after: GoBoard) -> float:
        before_score = before.area_score()
        after_score = after.area_score()
        before_margin = before_score["white"] - before_score["black"]
        after_margin = after_score["white"] - after_score["black"]
        return (after_margin - before_margin) * 0.7

    def _is_empty_first_line(self, board: GoBoard, point: Point) -> bool:
        row, col = point
        on_first_line = row in {0, board.size - 1} or col in {0, board.size - 1}
        if not on_first_line:
            return False
        return all(board.get(neighbor) is Color.EMPTY for neighbor in board.neighbors(point))


def choose_white_move(board: GoBoard) -> Move:
    return WhiteStrategist().choose_move(board)
