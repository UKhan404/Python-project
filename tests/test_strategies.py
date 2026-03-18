import unittest

from go_game.engine import Color, GoBoard, Move
from go_game.white_strategy import WhiteStrategist


class WhiteStrategistTests(unittest.TestCase):
    def test_white_prefers_immediate_capture(self) -> None:
        board = GoBoard(size=5)
        placements = {
            (0, 1): Color.WHITE,
            (1, 0): Color.WHITE,
            (2, 1): Color.WHITE,
            (1, 1): Color.BLACK,
        }
        for point, color in placements.items():
            board.set(point, color)
        board.next_player = Color.WHITE
        board.history = {board.state_key()}

        move = WhiteStrategist().choose_move(board)

        self.assertEqual(move, Move.play(1, 2))


if __name__ == "__main__":
    unittest.main()
