import unittest

from xiangqi.game import (
    Game, IllegalMove, Move, Position, Rules, Side, StalePosition,
)


def position(*pieces, turn=Side.RED):
    rows = [list(".........") for _ in range(10)]
    for row, col, code in pieces:
        rows[row][col] = code
    return Position.from_rows(("".join(row) for row in rows), turn)


class RulesTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules()

    def test_opening_and_round_trip(self):
        start = Position.initial()
        self.assertEqual(32, sum(piece is not None for row in start.board for piece in row))
        self.assertEqual(44, len(self.rules.legal_moves(start)))
        self.assertEqual(start, Position.from_payload(start.to_payload()))
        move = Move((6, 0), (5, 0))
        self.assertEqual(move, Move.from_payload(move.to_payload()))
        with self.assertRaises(ValueError):
            Move.from_payload({"source": [6, True], "target": [5, 0]})

    def test_horse_elephant_and_cannon_blockers(self):
        board = position((0, 4, "k"), (9, 4, "K"), (5, 4, "P"),
                         (7, 1, "H"), (7, 2, "P"), (9, 2, "E"),
                         (8, 3, "P"), (7, 0, "C"), (4, 0, "p"), (1, 0, "r"))
        moves = self.rules.legal_moves(board)
        self.assertNotIn(Move((7, 1), (6, 3)), moves)
        self.assertIn(Move((7, 1), (5, 2)), moves)
        self.assertNotIn(Move((9, 2), (7, 4)), moves)
        self.assertIn(Move((9, 2), (7, 0)), self.rules.legal_moves(
            position((0, 4, "k"), (9, 4, "K"), (5, 4, "P"), (9, 2, "E"))))
        self.assertNotIn(Move((7, 0), (4, 0)), moves)
        self.assertNotIn(Move((7, 0), (3, 0)), moves)
        self.assertIn(Move((7, 0), (1, 0)), moves)

    def test_palace_river_and_pinned_piece(self):
        board = position((0, 4, "k"), (9, 4, "K"), (8, 4, "R"),
                         (5, 6, "E"), (5, 0, "P"), (4, 8, "P"), (9, 3, "A"))
        moves = self.rules.legal_moves(board)
        self.assertNotIn(Move((8, 4), (8, 3)), moves)
        self.assertNotIn(Move((5, 6), (3, 8)), moves)
        self.assertNotIn(Move((5, 0), (5, 1)), moves)
        self.assertIn(Move((4, 8), (4, 7)), moves)
        self.assertNotIn(Move((4, 8), (5, 8)), moves)
        self.assertIn(Move((9, 3), (8, 4)), self.rules.legal_moves(
            position((0, 4, "k"), (9, 4, "K"), (5, 4, "P"), (9, 3, "A"))))
        self.assertNotIn(Move((9, 3), (8, 2)), moves)

    def test_checkmate_and_stalemate(self):
        setup = ((0, 4, "k"), (9, 4, "K"), (5, 4, "P"), (2, 3, "R"), (2, 5, "R"))
        mate = position(*setup[:3], (1, 3, "R"), (1, 4, "R"), (1, 5, "R"), turn=Side.BLACK)
        stale = position(*setup, (1, 1, "R"), turn=Side.BLACK)
        self.assertEqual("checkmate", self.rules.status(mate).reason)
        self.assertEqual("stalemate", self.rules.status(stale).reason)
        self.assertEqual(Side.RED, self.rules.status(stale).winner)


class GameTests(unittest.TestCase):
    def test_capture_undo_reset_and_stale_agent_reply(self):
        start = position((0, 4, "k"), (9, 4, "K"), (5, 4, "P"), (7, 0, "R"), (2, 0, "p"))
        game = Game(position=start)
        request = game.request_move()
        move = Move((7, 0), (2, 0))
        self.assertIn(move, request.legal_moves)
        record = game.submit(move, expected_revision=request.snapshot.revision)
        self.assertEqual("p", record.captured.code)
        self.assertEqual("车九进五", record.notation)
        self.assertEqual(Side.BLACK, game.snapshot.position.turn)
        game.undo()
        self.assertEqual(start, game.snapshot.position)
        with self.assertRaises(StalePosition):
            game.submit(move, expected_revision=request.snapshot.revision)
        self.assertEqual((), game.snapshot.history)
        game.reset()
        self.assertEqual(start, game.snapshot.position)

    def test_invalid_moves_are_atomic_and_rules_can_be_injected(self):
        class NoMoves(Rules):
            def legal_moves(self, position, source=None):
                return ()

        game = Game(rules=NoMoves())
        before = game.snapshot
        self.assertEqual((), game.request_move().legal_moves)
        with self.assertRaises(IllegalMove):
            game.submit(Move((6, 0), (5, 0)))
        self.assertEqual(before, game.snapshot)


if __name__ == "__main__":
    unittest.main()
