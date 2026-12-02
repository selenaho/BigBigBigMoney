import contextlib
import csv
import io
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.demo import Demo, DemoQuit
from experiments.replay import replay
from main import run_simulation


class DemoTests(unittest.TestCase):
    def test_narration_preserves_actions_and_rewards(self):
        for agent in ('rule_based', 'linucb', 'bayesian_windowed'):
            with self.subTest(agent=agent), tempfile.TemporaryDirectory() as directory:
                options = dict(num_games=4, agent=agent, output_dir=directory,
                               calibration_hands=5, noise_rate=1,
                               opponent_names=['tight_aggressive', 'maniac'], switch_every=2)
                with contextlib.redirect_stdout(io.StringIO()):
                    quiet = run_simulation(**options)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    narrated = run_simulation(**options, demo=True)
                for filename in ('actions.csv', 'hands.csv'):
                    def rows(path):
                        with (path / filename).open() as stream:
                            return [{k: v for k, v in row.items() if k != 'run_id'}
                                    for row in csv.DictReader(stream)]
                    self.assertEqual(rows(quiet), rows(narrated))
                transcript = output.getvalue()
                for label in ('Hand 4/4', 'STYLE SWITCH', 'Legal actions:',
                              'NOISY OBSERVATION', 'Running total:'):
                    self.assertIn(label, transcript)
                explanation = {'rule_based': 'Rule:', 'linucb': 'exploration bonus',
                               'bayesian_windowed': 'Beliefs after this observation'}
                self.assertIn(explanation[agent], transcript)

    def test_step_mode_handles_closed_input(self):
        demo = Demo(['fold'], step=True)
        with patch('builtins.input', side_effect=EOFError), \
                contextlib.redirect_stdout(io.StringIO()):
            demo.pause()
        self.assertFalse(demo.step)

    def test_quit_commands(self):
        for command in ('q', ' Q ', 'quit', 'exit'):
            with self.subTest(command=command), patch('builtins.input', return_value=command):
                with self.assertRaises(DemoQuit):
                    Demo(['fold'], step=True).pause()

    def test_cli_quits_demo_and_replay_early(self):
        with tempfile.TemporaryDirectory() as directory:
            demo = subprocess.run(
                [sys.executable, 'main.py', '--num-games', '5', '--demo-step',
                 '--output-dir', directory], input='q\n', text=True, capture_output=True)
            self.assertEqual(demo.returncode, 0, demo.stderr)
            self.assertIn('Simulation stopped', demo.stdout)
            self.assertNotIn('Hand 2/', demo.stdout)
            self.assertNotIn('Traceback', demo.stderr)
            with contextlib.redirect_stdout(io.StringIO()):
                run = run_simulation(num_games=3, output_dir=directory)
            before = {path.name: path.read_bytes() for path in run.iterdir()}
            result = subprocess.run(
                [sys.executable, '-m', 'experiments.replay', str(run), '--step'],
                input='q\n', text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('Replay stopped', result.stdout)
            self.assertNotIn('Hand 2/', result.stdout)
            self.assertNotIn('Traceback', result.stderr)
            self.assertEqual(before, {path.name: path.read_bytes() for path in run.iterdir()})

    def test_replay_selected_range_and_unchanged_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                run = run_simulation(num_games=4, agent='bayesian', calibration_hands=5,
                                     opponent_names=['tight_aggressive', 'maniac'],
                                     switch_every=2, output_dir=directory)
            before = {path.name: path.read_bytes() for path in run.iterdir()}
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                replay(run, start_hand=3, num_hands=1)
            transcript = output.getvalue()
            self.assertIn('Hand 3/4', transcript)
            self.assertNotIn('Hand 4/4', transcript)
            self.assertIn('STYLE SWITCH', transcript)
            self.assertIn('Recorded estimated payoffs', transcript)
            with (run / 'hands.csv').open() as stream:
                hands = list(csv.DictReader(stream))
            total = sum(float(row['agent_0_payoff']) for row in hands[:3])
            self.assertIn(f'Running total: {total:+.2f} | Mean: {total / 3:+.3f}', transcript)
            self.assertEqual(before, {path.name: path.read_bytes() for path in run.iterdir()})
            with self.assertRaisesRegex(ValueError, 'No recorded hands'):
                replay(run, start_hand=5)

    def test_replay_without_optional_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()):
                run = run_simulation(num_games=2, output_dir=directory)
            for name in ('decisions.csv', 'beliefs.csv'):
                (run / name).unlink()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                replay(run)
            self.assertIn('Decision explanation not recorded', output.getvalue())


if __name__ == '__main__':
    unittest.main()
