import unittest

from go_game.engine import Color, GoBoard, Move


class GoBoardTests(unittest.TestCase):
    def test_capture_removes_surrounded_stone(self) -> None:
        board = GoBoard(size=5)
        sequence = [
            (Color.BLACK, Move.play(2, 2)),
            (Color.WHITE, Move.play(1, 2)),
            (Color.BLACK, Move.play(0, 0)),
            (Color.WHITE, Move.play(2, 1)),
            (Color.BLACK, Move.play(0, 4)),
            (Color.WHITE, Move.play(2, 3)),
            (Color.BLACK, Move.play(4, 0)),
            (Color.WHITE, Move.play(3, 2)),
        ]
        for color, move in sequence:
            board = board.apply_move(move, color)

        self.assertEqual(board.get((2, 2)), Color.EMPTY)
        self.assertEqual(board.captures[Color.WHITE], 1)

    def test_suicide_is_illegal(self) -> None:
        board = GoBoard(size=5)
        for point in [(0, 1), (1, 0), (1, 2), (2, 1)]:
            board = board.apply_move(Move.play(*point), Color.BLACK)

        self.assertFalse(board.is_legal_move(Move.play(1, 1), Color.WHITE))

    def test_ko_is_prevented_by_history(self) -> None:
        board = GoBoard(size=5)
        placements = {
            (0, 1): Color.BLACK,
            (1, 0): Color.BLACK,
            (1, 2): Color.BLACK,
            (2, 1): Color.BLACK,
            (0, 2): Color.WHITE,
            (1, 3): Color.WHITE,
            (2, 2): Color.WHITE,
            (1, 1): Color.WHITE,
        }
        for point, color in placements.items():
            board.set(point, color)
        board.next_player = Color.BLACK
        board.history = {board.state_key()}

        board = board.apply_move(Move.play(0, 0), Color.BLACK)

        self.assertFalse(board.is_legal_move(Move.play(1, 1), Color.WHITE))

    def test_game_ends_after_two_passes(self) -> None:
        board = GoBoard(size=5)
        board = board.apply_move(Move.pass_turn(), Color.BLACK)
        board = board.apply_move(Move.pass_turn(), Color.WHITE)
        self.assertTrue(board.is_game_over())


if __name__ == "__main__":
    unittest.main()
