"""Black-side Go strategy helpers.

This module is intentionally defensive: it tries to work with several common
Go engine shapes without requiring a specific board implementation up front.
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from math import inf
from typing import Any, Iterable, List, Optional, Sequence, Tuple

__all__ = ["BlackStrategist", "choose_black_move"]


PASS_CANDIDATES = ("pass", "PASS", "Pass")
EMPTY_TOKENS = {None, 0, ".", "-", " ", "empty", "EMPTY", "Empty"}


def choose_black_move(board: Any) -> Any:
    """Select the best black move for *board*."""

    return BlackStrategist().choose_move(board)


class BlackStrategist:
    """A compact black-side policy for Go.

    The ranking is intentionally simple:
    1. Prefer captures.
    2. Prefer rescuing black groups in atari or near-atari.
    3. Prefer solid local development and connected play.
    4. Pass only when no legal moves are available or no pass-free move exists.
    """

    def choose_move(self, board: Any) -> Any:
        legal_moves = _legal_moves(board, self._black_color(board))
        if not legal_moves:
            return _pass_move(board)

        board_view = _board_view(board)
        size = board_view.size

        best_move = None
        best_score = -inf

        for move in legal_moves:
            if _is_pass_move(move):
                # Pass is allowed, but should only win if we truly have no
                # better alternative.
                score = -50.0
            else:
                score = self._score_move(board, move, board_view, size)

            if score > best_score:
                best_score = score
                best_move = move

        if best_move is None:
            return _pass_move(board)
        return best_move

    def _score_move(self, board: Any, move: Any, board_view: "_BoardView", size: int) -> float:
        row, col = _move_coords(move)
        if row is None or col is None:
            return -100.0

        if not (0 <= row < size and 0 <= col < size):
            return -100.0

        simulated = _simulate_move(board, move, self._black_color(board))

        capture_score = 0.0
        rescue_score = 0.0
        structure_score = 0.0
        centrality_score = 0.0
        self_atari_penalty = 0.0

        if simulated is not None:
            after_view = _board_view(simulated)
            capture_score = _capture_delta(board_view, after_view)
            rescue_score = _rescue_delta(board_view, after_view, row, col)
            self_atari_penalty = _self_atari_penalty(after_view, row, col)
        else:
            # Even without simulation, still reward local connectivity.
            rescue_score = _local_rescue_hint(board_view, row, col)

        structure_score = _local_structure_score(board_view, row, col)
        centrality_score = _centrality_score(size, row, col)

        return (
            20.0 * capture_score
            + 8.0 * rescue_score
            + 3.0 * structure_score
            + 1.5 * centrality_score
            - 12.0 * self_atari_penalty
        )

    def _black_color(self, board: Any) -> Any:
        for source in (board, type(board), getattr(board, "Color", None), globals().get("Color")):
            if source is None:
                continue
            for attr in ("BLACK", "black"):
                if hasattr(source, attr):
                    return getattr(source, attr)
        return "BLACK"


class _BoardView:
    """A read-only snapshot of the board state when it can be inspected."""

    def __init__(self, size: int, cells: Optional[List[List[Any]]], black: Any, white: Any):
        self.size = size
        self.cells = cells
        self.black = black
        self.white = white

    def cell(self, row: int, col: int) -> Any:
        if self.cells is None:
            return None
        return self.cells[row][col]


def _board_view(board: Any) -> _BoardView:
    size = _board_size(board)
    cells = _extract_cells(board, size)
    black, white = _infer_colours(board, cells)
    return _BoardView(size=size, cells=cells, black=black, white=white)


def _board_size(board: Any) -> int:
    for attr in ("size", "board_size", "n", "dimension"):
        value = getattr(board, attr, None)
        if isinstance(value, int) and value > 0:
            return value

    cells = _extract_cells(board, None)
    if cells is not None:
        return len(cells)

    for getter in ("get_legal_moves", "legal_moves", "moves", "valid_moves"):
        fn = getattr(board, getter, None)
        if callable(fn):
            try:
                moves = fn()
            except TypeError:
                try:
                    moves = fn(None)
                except Exception:
                    continue
            coords = [_move_coords(move) for move in moves or []]
            coords = [(r, c) for r, c in coords if r is not None and c is not None]
            if coords:
                return max(max(r, c) for r, c in coords) + 1

    return 19


def _extract_cells(board: Any, size: Optional[int]) -> Optional[List[List[Any]]]:
    for attr in ("grid", "board", "state", "_board", "_grid"):
        value = getattr(board, attr, None)
        cells = _normalize_cells(value, size)
        if cells is not None:
            return cells

    for method in ("to_matrix", "as_matrix", "matrix", "snapshot"):
        fn = getattr(board, method, None)
        if callable(fn):
            try:
                cells = _normalize_cells(fn(), size)
            except TypeError:
                try:
                    cells = _normalize_cells(fn(size), size)
                except Exception:
                    continue
            if cells is not None:
                return cells

    return None


def _normalize_cells(value: Any, size: Optional[int]) -> Optional[List[List[Any]]]:
    if value is None:
        return None

    if isinstance(value, Sequence) and value and not isinstance(value, (str, bytes)):
        rows: List[List[Any]] = []
        for row in value:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                return None
            rows.append(list(row))
        if size is not None and rows and len(rows) != size:
            return None
        return rows

    return None


def _infer_colours(board: Any, cells: Optional[List[List[Any]]]) -> Tuple[Any, Any]:
    board_black = None
    board_white = None

    for source in (board, type(board), getattr(board, "Color", None), globals().get("Color")):
        if source is None:
            continue
        if board_black is None:
            for attr in ("BLACK", "black"):
                if hasattr(source, attr):
                    board_black = getattr(source, attr)
                    break
        if board_white is None:
            for attr in ("WHITE", "white"):
                if hasattr(source, attr):
                    board_white = getattr(source, attr)
                    break

    if board_black is not None and board_white is not None:
        return board_black, board_white

    if cells is not None:
        non_empty = []
        for row in cells:
            for value in row:
                if value not in EMPTY_TOKENS:
                    non_empty.append(value)
        uniq = []
        for value in non_empty:
            if value not in uniq:
                uniq.append(value)
        if len(uniq) >= 2:
            return uniq[0], uniq[1]

    return "BLACK", "WHITE"


def _legal_moves(board: Any, color: Any) -> List[Any]:
    candidates = (
        ("get_legal_moves", (color,)),
        ("get_legal_moves", ()),
        ("legal_moves", (color,)),
        ("legal_moves", ()),
        ("moves", (color,)),
        ("moves", ()),
        ("valid_moves", (color,)),
        ("valid_moves", ()),
    )

    for method_name, args in candidates:
        fn = getattr(board, method_name, None)
        if callable(fn):
            try:
                result = fn(*args)
            except TypeError:
                continue
            if result is not None:
                return list(result)

    fn = globals().get("get_legal_moves")
    if callable(fn):
        try:
            result = fn(board, color)
        except TypeError:
            try:
                result = fn(board)
            except Exception:
                result = None
        if result is not None:
            return list(result)

    return []


def _simulate_move(board: Any, move: Any, color: Any) -> Any:
    board_copy = _copy_board(board)
    if board_copy is None:
        return None

    # Prefer a copy to avoid mutating the live board.
    apply_candidates = (
        ("apply_move", (move, color)),
        ("apply_move", (color, move)),
        ("play", (move, color)),
        ("play", (color, move)),
        ("place_stone", (move, color)),
        ("place_stone", (color, move)),
        ("make_move", (move, color)),
        ("make_move", (color, move)),
    )
    for method_name, args in apply_candidates:
        fn = getattr(board_copy, method_name, None)
        if callable(fn):
            try:
                result = fn(*args)
            except TypeError:
                continue
            return board_copy if result is None else result

    fn = globals().get("apply_move")
    if callable(fn):
        for args in ((board_copy, move, color), (board_copy, color, move), (board_copy, move), (board_copy, color, move)):
            try:
                result = fn(*args)
            except TypeError:
                continue
            return board_copy if result is None else result

    return None


def _copy_board(board: Any) -> Any:
    for method_name in ("copy", "clone", "dup", "duplicate"):
        fn = getattr(board, method_name, None)
        if callable(fn):
            try:
                return fn()
            except TypeError:
                try:
                    return fn(deep=True)
                except Exception:
                    pass

    try:
        return deepcopy(board)
    except Exception:
        return None


def _move_coords(move: Any) -> Tuple[Optional[int], Optional[int]]:
    if move is None:
        return None, None

    if _is_pass_move(move):
        return None, None

    for row_attr, col_attr in (("row", "col"), ("r", "c"), ("y", "x"), ("row", "column"), ("i", "j")):
        row = getattr(move, row_attr, None)
        col = getattr(move, col_attr, None)
        if isinstance(row, int) and isinstance(col, int):
            return row, col

    for attr in ("point", "pos", "location", "coord"):
        value = getattr(move, attr, None)
        coords = _coerce_pair(value)
        if coords is not None:
            return coords

    coords = _coerce_pair(move)
    if coords is not None:
        return coords

    return None, None


def _coerce_pair(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) >= 2:
        a, b = value[0], value[1]
        if isinstance(a, int) and isinstance(b, int):
            return a, b
    return None


def _is_pass_move(move: Any) -> bool:
    if move is None:
        return True

    for attr in ("is_pass", "pass_move", "pass_turn"):
        value = getattr(move, attr, None)
        if isinstance(value, bool) and value:
            return True

    if isinstance(move, str):
        return move.lower() in {"pass", "p"}

    if isinstance(move, Sequence) and not isinstance(move, (str, bytes)):
        if len(move) == 1 and str(move[0]).lower() in {"pass", "p"}:
            return True

    name = getattr(move, "name", None)
    if isinstance(name, str) and name.lower() == "pass":
        return True

    return False


def _pass_move(board: Any) -> Any:
    for source in (board, type(board), getattr(board, "Move", None), globals().get("Move")):
        if source is None:
            continue
        for attr in ("pass_move", "pass", "PASS"):
            value = getattr(source, attr, None)
            if callable(value):
                try:
                    return value()
                except TypeError:
                    continue
            if value is not None:
                return value

    move_type = globals().get("Move")
    if move_type is not None:
        for factory_name in ("pass_move", "pass_", "pass_turn", "PASS"):
            factory = getattr(move_type, factory_name, None)
            if callable(factory):
                try:
                    return factory()
                except TypeError:
                    continue

    return None


def _capture_delta(before: _BoardView, after: _BoardView) -> float:
    if before.cells is None or after.cells is None:
        return 0.0

    before_opp = _stone_count(before, before.white)
    after_opp = _stone_count(after, after.white)
    if before_opp <= after_opp:
        return 0.0
    return float(before_opp - after_opp)


def _stone_count(view: _BoardView, token: Any) -> int:
    if view.cells is None:
        return 0
    return sum(1 for row in view.cells for value in row if value == token)


def _rescue_delta(before: _BoardView, after: _BoardView, row: int, col: int) -> float:
    if before.cells is None or after.cells is None:
        return 0.0

    before_groups = _groups(before, before.black)
    after_groups = _groups(after, after.black)

    # Prefer moves that expand nearby black liberties or remove atari pressure.
    score = 0.0
    for group in before_groups:
        if _touches(group, row, col) and group["liberties"] <= 2:
            before_lib = group["liberties"]
            after_lib = _max_liberties_after_touch(after_groups, group["stones"])
            if after_lib > before_lib:
                score += float(after_lib - before_lib)
            if before_lib == 1:
                score += 2.0
    return score


def _local_rescue_hint(view: _BoardView, row: int, col: int) -> float:
    groups = _groups(view, view.black)
    score = 0.0
    for group in groups:
        if _touches(group, row, col) and group["liberties"] <= 2:
            score += 1.0 if group["liberties"] == 2 else 2.0
    return score


def _self_atari_penalty(view: _BoardView, row: int, col: int) -> float:
    if view.cells is None:
        return 0.0
    own_groups = _groups(view, view.black)
    for group in own_groups:
        if (row, col) in group["stones"] and group["liberties"] <= 1:
            return 1.0
    return 0.0


def _local_structure_score(view: _BoardView, row: int, col: int) -> float:
    if view.cells is None:
        return 0.0

    score = 0.0
    neighbors = _neighbors(view.size, row, col)
    black_adjacent = 0
    white_adjacent = 0
    for nr, nc in neighbors:
        value = view.cell(nr, nc)
        if value == view.black:
            black_adjacent += 1
        elif value == view.white:
            white_adjacent += 1

    score += 1.5 * black_adjacent
    score -= 0.75 * white_adjacent

    # A gentle bonus for building on the side or center rather than corners.
    dist_edge = min(row, col, view.size - 1 - row, view.size - 1 - col)
    score += 0.25 * dist_edge
    return score


def _centrality_score(size: int, row: int, col: int) -> float:
    center = (size - 1) / 2.0
    distance = abs(row - center) + abs(col - center)
    return max(0.0, (size - 1) - distance)


def _groups(view: _BoardView, token: Any) -> List[dict]:
    if view.cells is None:
        return []

    seen = set()
    groups: List[dict] = []
    for row in range(view.size):
        for col in range(view.size):
            if (row, col) in seen or view.cell(row, col) != token:
                continue
            stones, liberties = _flood_group(view, row, col, token)
            seen.update(stones)
            groups.append({"stones": stones, "liberties": len(liberties)})
    return groups


def _flood_group(view: _BoardView, row: int, col: int, token: Any) -> Tuple[set, set]:
    q = deque([(row, col)])
    stones = set()
    liberties = set()

    while q:
        r, c = q.popleft()
        if (r, c) in stones:
            continue
        stones.add((r, c))
        for nr, nc in _neighbors(view.size, r, c):
            value = view.cell(nr, nc)
            if value == token and (nr, nc) not in stones:
                q.append((nr, nc))
            elif value in EMPTY_TOKENS:
                liberties.add((nr, nc))
    return stones, liberties


def _neighbors(size: int, row: int, col: int) -> Iterable[Tuple[int, int]]:
    if row > 0:
        yield row - 1, col
    if row + 1 < size:
        yield row + 1, col
    if col > 0:
        yield row, col - 1
    if col + 1 < size:
        yield row, col + 1


def _touches(group: dict, row: int, col: int) -> bool:
    for r, c in group["stones"]:
        if abs(r - row) + abs(c - col) == 1:
            return True
    return False


def _max_liberties_after_touch(after_groups: List[dict], stones: set) -> int:
    for group in after_groups:
        if group["stones"] & stones:
            return group["liberties"]
    return 0

