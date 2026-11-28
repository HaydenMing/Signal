import sys
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from xiangqi.game import Game, Move, Position, Side
from xiangqi.learning.encoding import LearningRules, SearchState, action_index, move_from_iccs, position_fen
from xiangqi.learning.mcts import search_batch
from xiangqi.learning.network import ModelConfig, NeuralAgent, PolicyValueNet, save_checkpoint
from xiangqi.learning.records import example, write_examples
from xiangqi.learning.teacher import UciTeacher, teacher_targets
from xiangqi.learning.train import ExampleDataset, collate_examples, policy_value_loss


class LearningTests(unittest.TestCase):
    def test_action_orientation_and_teacher_notation(self):
        red = Move((7, 7), (7, 4))
        black = Move((2, 1), (2, 4))
        self.assertEqual(action_index(red, Side.RED), action_index(black, Side.BLACK))
        self.assertEqual(red, move_from_iccs("h2e2"))
        self.assertEqual("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
                         position_fen(Position.initial()))

    def test_repeat_draw_matches_game_rules_and_search(self):
        game = Game(rules=LearningRules())
        cycle = [Move((9, 1), (7, 2)), Move((0, 1), (2, 2)), Move((7, 2), (9, 1)), Move((2, 2), (0, 1))]
        for move in cycle * 2:
            game.submit(move)
        self.assertEqual("repetition_draw", game.snapshot.status.reason)
        self.assertEqual((), game.request_move().legal_moves)

    def test_mcts_backs_up_a_loss_for_opponent_as_a_win(self):
        position = Position.from_rows(("....k....", "...R.R...", "R........", ".........", ".........",
                                      "....P....", ".........", ".........", ".........", "....K...."))
        rules = LearningRules()

        def evaluate(batch):
            return [([0.] * len(moves), 0.) for _, moves in batch]

        result, other = search_batch([SearchState(position), SearchState(Position.initial())],
                                     rules, evaluate, simulations=140)
        self.assertEqual(Side.RED, rules.status(rules.apply(position, result.best_move)).winner)
        self.assertEqual(140, sum(result.visits))
        self.assertGreater(max(result.visits), 1)
        self.assertIn(other.best_move, LearningRules().legal_moves(Position.initial()))

    def test_checkpoint_round_trip_into_agent_without_training(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            model = PolicyValueNet(ModelConfig(channels=8, blocks=1, policy_channels=4))
            save_checkpoint(path, model, epoch=0)
            agent = NeuralAgent.from_checkpoint(path, simulations=2, device="cpu")
            request = Game(rules=LearningRules()).request_move()
            self.assertIn(agent.choose_move(request), request.legal_moves)

    def test_uci_teacher_targets_preserve_score_and_legal_policy(self):
        script = """
import sys
for line in sys.stdin:
    if line.strip() == 'uci': print('uciok')
    elif line.strip() == 'isready': print('readyok')
    elif line.startswith('go '):
        print('info depth 4 multipv 1 score cp 100 nodes 50 pv h2e2')
        print('info depth 4 multipv 2 score cp 20 nodes 55 pv b2e2')
        print('info depth 5 multipv 1 score cp 130 lowerbound pv a0a1')
        print('bestmove h2e2')
    elif line.strip() == 'quit': break
"""
        with UciTeacher([sys.executable, "-u", "-c", script], multipv=2, timeout=5) as teacher:
            lines = teacher.analyse(Position.initial(), (), nodes=100)
        legal = LearningRules().legal_moves(Position.initial())
        moves, weights, value = teacher_targets(lines, legal, temperature=50)
        self.assertEqual((move_from_iccs("h2e2"), move_from_iccs("b2e2")), moves)
        self.assertAlmostEqual(1, sum(weights))
        self.assertGreater(weights[0], weights[1])
        self.assertGreater(value, 0.)

    def test_truncated_game_samples_train_policy_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.jsonl"
            state = SearchState(Position.initial())
            legal = LearningRules().legal_moves(state.position)
            with write_examples(path) as write:
                write(example(state, legal, legal[:1], [1.], None))
            dataset = ExampleDataset([path])
            try:
                batch = collate_examples([dataset[0]])
                model = PolicyValueNet(ModelConfig(8, 1, 4)).eval()
                with torch.inference_mode():
                    policy, value = policy_value_loss(model, batch)
                self.assertTrue(torch.isfinite(policy))
                self.assertEqual(0., value.item())
                self.assertEqual(16, batch[0][0, :7].sum().item())
                self.assertEqual(16, batch[0][0, 7:14].sum().item())
            finally:
                dataset.close()

    def test_two_cpu_workers_produce_complete_selfplay_and_paired_arena(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / "test.safetensors"
            out = directory / "selfplay.jsonl"
            save_checkpoint(path, PolicyValueNet(ModelConfig(8, 1, 4)), epoch=11)
            cli = (sys.executable, "-B", "-m", "xiangqi.learning")
            common = ("--device", "cpu", "--search-workers", "2", "--model", str(path),
                      "--simulations", "1", "--opening-plies", "0", "--max-plies", "2")
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

            def run(*args):
                log = subprocess.check_output(cli + args, env=env, text=True, timeout=30)
                return json.loads(log.splitlines()[-1])

            selfplay = run("selfplay", *common, "--games", "3", "--batch-games", "1", "--out", str(out))
            self.assertEqual(3, selfplay["selfplay_games"])
            self.assertEqual(3, selfplay["cutoff_games"])
            self.assertEqual(6, selfplay["samples"])
            self.assertEqual(11, selfplay["model_epoch"])
            self.assertEqual(6, len(out.read_text(encoding="utf-8").splitlines()))
            single = directory / "serial.jsonl"
            serial = run("selfplay", *common, "--search-workers", "1", "--games", "3", "--batch-games", "1",
                         "--out", str(single))
            self.assertEqual(selfplay, serial)
            self.assertEqual(out.read_bytes(), single.read_bytes())
            arena = run("arena", *common, "--opponent", str(path), "--opponent-simulations", "0",
                        "--pairs", "3", "--batch-pairs", "1")
            self.assertEqual(6, arena["games"])
            self.assertEqual(6, arena["cutoff"])
            self.assertEqual(.5, arena["score"])


if __name__ == "__main__":
    unittest.main()
