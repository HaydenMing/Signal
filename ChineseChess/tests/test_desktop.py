from pathlib import Path
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from xiangqi.app import GameWindow
from xiangqi.game import Move, Side


class DesktopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = GameWindow()
        self.window.show()
        self.app.processEvents()
        self.addCleanup(self.window.close)

    def test_mouse_play_history_flip_and_undo(self):
        board = self.window.board

        def click(square):
            QTest.mouseClick(board, Qt.LeftButton, pos=board.point_for(square).toPoint())

        click((6, 0))
        self.assertEqual((6, 0), board.selected)
        self.assertIn((5, 0), board.targets)
        click((5, 0))
        self.assertEqual(Side.BLACK, self.window.game.snapshot.position.turn)
        self.assertEqual("兵九进一", self.window.game.snapshot.history[-1].notation)
        self.assertIn("黑方", self.window.turn_title.text())
        self.assertEqual("1 步", self.window.count.text())

        before = board.point_for((3, 0))
        self.window.flip_button.click()
        self.assertGreater(board.point_for((3, 0)).y(), before.y())
        click((3, 0))
        click((4, 0))
        self.assertEqual(Side.RED, self.window.game.snapshot.position.turn)
        self.window.undo_button.click()
        self.assertEqual(Side.BLACK, self.window.game.snapshot.position.turn)
        self.assertEqual("1 步", self.window.count.text())

    def test_refresh_clears_selection_after_external_move(self):
        board = self.window.board
        QTest.mouseClick(board, Qt.LeftButton, pos=board.point_for((7, 1)).toPoint())
        self.assertIsNotNone(board.selected)
        self.window.game.submit(Move((6, 0), (5, 0)))
        self.window.refresh()
        self.assertIsNone(board.selected)
        self.assertEqual("1 步", self.window.count.text())

    def test_external_side_is_read_only_and_revisions_emit_once(self):
        model_window = GameWindow(human_sides={Side.RED}, mode_name="模型对弈")
        self.addCleanup(model_window.close)
        model_window.show()
        self.app.processEvents()
        revisions = []
        model_window.snapshot_changed.connect(lambda snapshot: revisions.append(snapshot.revision))
        board = model_window.board

        for square in ((6, 0), (5, 0), (3, 0), (4, 0)):
            QTest.mouseClick(board, Qt.LeftButton, pos=board.point_for(square).toPoint())
        self.assertEqual(Side.BLACK, model_window.game.snapshot.position.turn)
        self.assertIsNone(board.selected)
        self.assertEqual([1], revisions)
        model_window.game.submit(Move((3, 0), (4, 0)))
        model_window.refresh()
        model_window.refresh()
        self.assertEqual([1, 2], revisions)

    def test_recent_move_stays_visible_when_history_overflows(self):
        cycle = (
            Move((9, 1), (7, 2)), Move((0, 1), (2, 2)),
            Move((7, 2), (9, 1)), Move((2, 2), (0, 1)),
        )
        for move in (cycle * 15)[:-1]:
            self.window.game.submit(move)
        self.window.refresh()
        self.app.processEvents()
        scrollbar = self.window.scroll.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        scrollbar.setValue(0)
        self.window.game.submit(cycle[-1])
        self.window.refresh()
        self.assertEqual(scrollbar.maximum(), scrollbar.value())

    def test_server_controlled_match_hides_local_reset_and_undo(self):
        forwarded = []
        mirror = GameWindow(allow_local_match_controls=False, submit_move=lambda move, revision: forwarded.append((move, revision)))
        self.addCleanup(mirror.close)
        mirror.show()
        self.app.processEvents()
        for square in ((6, 0), (5, 0)):
            QTest.mouseClick(mirror.board, Qt.LeftButton, pos=mirror.board.point_for(square).toPoint())
        self.assertEqual([(Move((6, 0), (5, 0)), 0)], forwarded)
        self.assertEqual(0, mirror.game.snapshot.revision)
        mirror.game.submit(Move((6, 0), (5, 0)))
        mirror.refresh()
        self.assertTrue(mirror.undo_button.isHidden())
        self.assertTrue(mirror.new_button.isHidden())
        revision = mirror.game.snapshot.revision
        mirror.undo_button.click()
        self.assertEqual(revision, mirror.game.snapshot.revision)

    def test_model_checkpoint_replies_then_undo_returns_to_human(self):
        from xiangqi.learning.network import ModelConfig, PolicyValueNet, save_checkpoint

        def wait_for(condition):
            deadline = monotonic() + 15
            while not condition() and monotonic() < deadline:
                QTest.qWait(20)
            self.assertTrue(condition())

        human = GameWindow(enable_model_picker=True, model_simulations=2)
        self.addCleanup(human.close)
        human.show()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            save_checkpoint(path, PolicyValueNet(ModelConfig(8, 1, 4)), epoch=0)
            human.load_model(path)
            wait_for(lambda: human.human_sides == frozenset({Side.RED}))

            def undo_on_signal(snapshot):
                if snapshot.position.turn is Side.BLACK:
                    human.game.undo()
                    human.refresh()

            human.snapshot_changed.connect(undo_on_signal)
            human.game.submit(Move((6, 0), (5, 0)))
            human.refresh()
            human.snapshot_changed.disconnect(undo_on_signal)
            self.assertIsNone(human._pending_ai)
            for square in ((6, 0), (5, 0)):
                QTest.mouseClick(human.board, Qt.LeftButton, pos=human.board.point_for(square).toPoint())
            wait_for(lambda: len(human.game.snapshot.history) == 2)
            self.assertEqual(Side.BLACK, human.game.snapshot.history[-1].piece.side)
            human.undo_button.click()
            self.assertEqual((), human.game.snapshot.history)

    def test_model_plays_red_and_selfplay_pauses_without_stale_moves(self):
        from xiangqi.learning.network import ModelConfig, PolicyValueNet, save_checkpoint

        def wait_for(condition):
            deadline = monotonic() + 15
            while not condition() and monotonic() < deadline:
                QTest.qWait(20)
            self.assertTrue(condition())

        window = GameWindow(enable_model_picker=True, model_simulations=0, model_mode="human-black")
        self.addCleanup(window.close)
        window.show()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            save_checkpoint(path, PolicyValueNet(ModelConfig(8, 1, 4)), epoch=15)
            window.load_model(path)
            wait_for(lambda: len(window.game.snapshot.history) == 1)
            self.assertEqual(frozenset({Side.BLACK}), window.human_sides)
            self.assertTrue(window.board.flipped)
            self.assertEqual(Side.RED, window.game.snapshot.history[0].piece.side)

            with patch.object(window, "_can_switch_mode", return_value=True):
                window.mode_combo.setCurrentIndex(window.mode_combo.findData("selfplay"))
            window.pause_button.click()
            QTest.qWait(150)
            self.assertEqual((), window.game.snapshot.history)
            window.pause_button.click()
            wait_for(lambda: len(window.game.snapshot.history) >= 4)
            window.pause_button.click()
            history = window.game.snapshot.history
            QTest.qWait(150)
            self.assertEqual(history, window.game.snapshot.history)
            self.assertEqual(frozenset(), window.human_sides)
            self.assertEqual([Side.RED, Side.BLACK, Side.RED, Side.BLACK],
                             [record.piece.side for record in history[:4]])

            window.undo_button.click()
            self.assertEqual(len(history) - 1, len(window.game.snapshot.history))
            self.assertTrue(window._ai_paused)
            with patch.object(window, "_can_switch_mode", return_value=True):
                window.mode_combo.setCurrentIndex(window.mode_combo.findData("local"))
            self.assertEqual(frozenset(Side), window.human_sides)
            self.assertIsNone(window._agent)
            self.assertEqual((), window.game.snapshot.history)

    def test_failed_model_load_keeps_existing_match(self):
        window = GameWindow(enable_model_picker=True)
        self.addCleanup(window.close)
        window.game.submit(Move((6, 0), (5, 0)))
        previous = window.game.snapshot
        window.load_model(Path("missing-test-model.safetensors"))
        deadline = monotonic() + 15
        while window._model_loading and monotonic() < deadline:
            QTest.qWait(20)
        self.assertFalse(window._model_loading)
        self.assertTrue(window._model_error)
        self.assertEqual(previous, window.game.snapshot)
        self.assertTrue(window.board.isEnabled())

    def test_real_model_default_search_survives_replies_and_worker_exit(self):
        path = Path(__file__).resolve().parent.parent / "models" / "best.safetensors"
        if not path.is_file():
            self.skipTest("The exported incumbent is required for this regression")
        window = GameWindow(enable_model_picker=True)
        self.addCleanup(window.close)
        window.show()

        def wait_for(condition):
            deadline = monotonic() + 30
            while not condition() and monotonic() < deadline:
                QTest.qWait(20)
            self.assertTrue(condition(), window._model_error)

        window.load_model(path)
        wait_for(lambda: window._agent is not None)
        for _ in range(3):
            window.game.submit(window.game.request_move().legal_moves[0])
            window.refresh()
            wait_for(lambda: window._pending_ai is None)
            self.assertFalse(window._model_error)
            self.assertEqual(Side.RED, window.game.snapshot.position.turn)

        window._agent._process.terminate()
        window._agent._process.join(timeout=5)
        window.game.submit(window.game.request_move().legal_moves[0])
        window.refresh()
        wait_for(lambda: window._pending_ai is None)
        self.assertTrue(window._model_error)
        self.assertTrue(window.isVisible())
        self.assertTrue(window.model_button.isEnabled())
        window.load_model(path)
        wait_for(lambda: not window._model_loading)
        self.assertFalse(window._model_error)
        self.assertEqual((), window.game.snapshot.history)


if __name__ == "__main__":
    unittest.main()
