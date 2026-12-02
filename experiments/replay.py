"""Replay saved simulation logs without rerunning or changing the agent."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from experiments.demo import Demo, DemoQuit


def read_rows(path, optional=False):
    if optional and not path.exists():
        return []
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def event_key(row):
    return int(row['hand_id']), int(row['decision_index'])


def replay(run_dir, *, start_hand=1, num_hands=None, step=False):
    if start_hand < 1 or (num_hands is not None and num_hands < 1):
        raise ValueError('start-hand and num-hands must be positive')
    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'config.json').read_text())
    hands = sorted(read_rows(run_dir / 'hands.csv'), key=lambda row: int(row['hand_id']))
    actions = defaultdict(list)
    for row in sorted(read_rows(run_dir / 'actions.csv'), key=event_key):
        actions[int(row['hand_id'])].append(row)
    decisions = {event_key(row): row for row in read_rows(run_dir / 'decisions.csv', True)}
    beliefs = {event_key(row): row for row in read_rows(run_dir / 'beliefs.csv', True)}
    selected = [row for row in hands if int(row['hand_id']) >= start_hand]
    if num_hands is not None:
        selected = selected[:num_hands]
    if not selected:
        raise ValueError('No recorded hands in the requested range')
    demo = Demo(config['action_names'], step=step)
    print(f'Replaying saved logs: {run_dir}')
    demo.start(config['learner'], len(hands))
    print('Replay uses recorded information only; missing explanations cannot be reconstructed.')
    print('Running totals include hands before the selected range.')
    earlier = [row for row in hands if int(row['hand_id']) < start_hand]
    total = sum(float(row['agent_0_payoff']) for row in earlier)
    completed = len(earlier)
    previous = earlier[-1]['opponent_strategy'] if earlier else None
    for hand in selected:
        number = int(hand['hand_id'])
        demo.hand(number, int(hands[-1]['hand_id']), hand['opponent_strategy'], previous)
        for action in actions[number]:
            key = event_key(action)
            player = int(action['player_id'])
            actor = 'Learner' if player == 0 else 'Opponent'
            name = action['action']
            board = action['public_card'] or 'not revealed'
            street = 'After reveal' if action['public_card'] else 'Before reveal'
            print(f'\n  {key[1]}. {actor} -> {name.upper()} | {street}')
            print(f'     Board: {board} | Pot: {action["pot"]} | '
                  f'Actor committed: {action["player_chips"]}')
            print('     Legal actions: ' + ', '.join(json.loads(action['legal_actions'])))
            if player == 0:
                decision = decisions.get(key, {})
                if decision.get('seconds'):
                    print(f'     Decision time: {float(decision["seconds"]) * 1000:.2f} ms')
                utilities = json.loads(decision.get('expected_utilities') or '{}')
                if utilities:
                    print('     Recorded estimated payoffs (one response + showdown):')
                    for choice, value in sorted(utilities.items(), key=lambda item: item[1], reverse=True):
                        marker = 'chosen' if choice == name else 'alternative'
                        print(f'       {choice:6s} {value:+.3f} payoff units [{marker}]')
                else:
                    print('     Decision explanation not recorded in this run.')
                if decision.get('posterior'):
                    demo.posterior(json.loads(decision['posterior']), 'Beliefs used for this decision')
            else:
                observed = action.get('observed_action')
                if not observed:
                    print('     Learner observation not recorded in this run.')
                elif observed != name:
                    print(f'     NOISY OBSERVATION: actual {name}; learner sees {observed}.')
                else:
                    print(f'     Learner observes: {observed}')
                belief = beliefs.get(key, {})
                if belief.get('posterior'):
                    demo.posterior(json.loads(belief['posterior']), 'Beliefs after this observation')
            demo.pause()
        payoff = float(hand['agent_0_payoff'])
        total += payoff
        completed += 1
        demo.result(payoff, total, completed, None)
        previous = hand['opponent_strategy']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--start-hand', type=int, default=1)
    parser.add_argument('--num-hands', type=int)
    parser.add_argument('--step', action='store_true', help='Wait for Enter after each action')
    args = parser.parse_args()
    try:
        replay(args.run_dir, start_hand=args.start_hand, num_hands=args.num_hands, step=args.step)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    except (DemoQuit, KeyboardInterrupt):
        print('\nReplay stopped. Saved run files are unchanged.')


if __name__ == '__main__':
    main()
