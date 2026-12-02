"""Human-readable narration of live decisions, without changing the game."""

from agents.bayesian_agent import BayesianAgent
from agents.rl_agent import LinUCBAgent
from agents.rule_based_agent import RuleBasedAgent


class DemoQuit(Exception):
    """The viewer requested an early exit."""


class Demo:
    def __init__(self, action_names, step=False):
        self.action_names = action_names
        self.step = step

    def start(self, name, count):
        print(f'\nLEDUC DEMO | {name} | {count} hands')
        print('Player 0 = learner; player 1 = opponent. Payoffs use RLCard units.')
        print('Opponent style is spectator information, hidden from the learner.')
        print('Private cards are omitted. Context below is before each action.')
        print('Ctrl-C stops at any time.')
        if self.step:
            print('Press Enter after each action to continue, or q then Enter to quit.')

    def hand(self, number, count, strategy, previous):
        print(f'\n{"=" * 64}\nHand {number}/{count} | Opponent style: {strategy}')
        if previous is not None and previous != strategy:
            print(f'STYLE SWITCH: {previous} -> {strategy}. Learner is not notified.')

    def action(self, index, player, state, name, observed, learner, seconds):
        raw = state['raw_obs']
        board = raw.get('public_card') or 'not revealed'
        street = 'After reveal' if raw.get('public_card') else 'Before reveal'
        legal = ', '.join(self.action_names[i] for i in state['legal_actions'])
        actor = 'Learner' if player == 0 else 'Opponent'
        print(f'\n  {index}. {actor} -> {name.upper()} | {street}')
        print(f'     Board: {board} | Pot: {sum(raw["all_chips"])} | '
              f'Actor committed: {raw["my_chips"]}')
        print(f'     Legal actions: {legal}')
        if player == 1:
            if name != observed:
                print(f'     NOISY OBSERVATION: actual {name}; learner sees {observed}.')
            else:
                print(f'     Learner observes: {observed}')
            return
        print(f'     Decision time: {seconds * 1000:.2f} ms')
        if isinstance(learner, BayesianAgent):
            print('     Chooses the highest estimated payoff (one response + showdown).')
            for action, value in sorted(learner.last_utilities.items(),
                                        key=lambda item: item[1], reverse=True):
                marker = 'chosen' if action == name else 'alternative'
                print(f'       {action:6s} {value:+.3f} payoff units  [{marker}]')
            self.beliefs(learner, 'Beliefs used for this decision')
        elif isinstance(learner, LinUCBAgent):
            print('     Chooses highest score = predicted reward + exploration bonus.')
            for action, values in sorted(learner.last_scores.items(),
                                         key=lambda item: item[1]['score'], reverse=True):
                marker = 'chosen' if action == name else 'alternative'
                print(f'       {action:6s} {values["predicted_reward"]:+.3f} + '
                      f'{values["exploration_bonus"]:.3f} = {values["score"]:+.3f} [{marker}]')
        elif isinstance(learner, RuleBasedAgent):
            print(f'     Rule: {learner.last_reason}. Preference: '
                  + ' > '.join(learner.last_preferences))
            print('     Chooses the first legal action in that order; no learning.')
        else:
            print('     Decision explanation unavailable for this agent.')

    def beliefs(self, learner, label='Beliefs after this observation'):
        if not isinstance(learner, BayesianAgent):
            return
        self.posterior(learner.posterior, label)

    def posterior(self, probabilities, label):
        print(f'     {label} (confidence, not correctness):')
        for style, probability in sorted(probabilities.items(),
                                          key=lambda item: item[1], reverse=True):
            bar = '#' * round(probability * 20)
            print(f'       {style:18s} {probability:6.1%} {bar}')

    def pause(self):
        if self.step:
            try:
                command = input('     Enter: next | q + Enter: quit > ')
                if command.strip().lower() in ('q', 'quit', 'exit'):
                    raise DemoQuit()
            except EOFError:
                self.step = False
                print('     Input closed; continuing automatically.')

    def result(self, payoff, total, number, learner):
        outcome = 'WIN' if payoff > 0 else 'LOSS' if payoff < 0 else 'TIE'
        print(f'\n  {outcome} | Hand payoff: {payoff:+.2f} | '
              f'Running total: {total:+.2f} | Mean: {total / number:+.3f}')
        if isinstance(learner, LinUCBAgent):
            print('  Learning: each learner decision in this hand received this payoff.')
        elif isinstance(learner, BayesianAgent):
            print('  Beliefs carry into the next hand; updates use observed opponent actions.')
