"""Rank controlled opponent styles by action-distribution similarity."""

import itertools
import math
import random

import numpy as np
import rlcard

from opponents.styles import STRATEGY_NAMES, StylePolicy


def collect_contexts(num_contexts=5000, seed=314159):
    """Collect a fixed, style-independent set of legal player-1 observations."""
    if num_contexts < 1:
        raise ValueError('num_contexts must be positive')
    env = rlcard.make('leduc-holdem', config={'seed': seed})
    rng = random.Random(seed + 1)
    contexts = []
    while len(contexts) < num_contexts:
        state, player = env.reset()
        while not env.is_over() and len(contexts) < num_contexts:
            if player == 1:
                raw = state['raw_obs']
                contexts.append({
                    'raw_obs': {'hand': raw['hand'], 'public_card': raw['public_card']},
                    'legal_actions': dict(state['legal_actions']),
                })
            action = rng.choice(list(state['legal_actions']))
            state, player = env.step(action)
    return contexts


def _js_divergence(p, q):
    midpoint = (p + q) / 2
    left = sum(value * math.log2(value / midpoint[i])
               for i, value in enumerate(p) if value > 0)
    right = sum(value * math.log2(value / midpoint[i])
                for i, value in enumerate(q) if value > 0)
    return (left + right) / 2


def rank_style_pairs(action_names, *, num_contexts=5000, seed=314159):
    """Return all pairs ranked by mean Jensen-Shannon divergence (base 2)."""
    contexts = collect_contexts(num_contexts, seed)
    policies = {name: StylePolicy(name, action_names) for name in STRATEGY_NAMES}
    pairs = []
    for left, right in itertools.combinations(STRATEGY_NAMES, 2):
        divergences = []
        for state in contexts:
            left_probs = policies[left].action_probabilities(state)
            right_probs = policies[right].action_probabilities(state)
            p = np.asarray([left_probs.get(name, 0.0) for name in action_names], dtype=float)
            q = np.asarray([right_probs.get(name, 0.0) for name in action_names], dtype=float)
            divergences.append(_js_divergence(p, q))
        pairs.append({'styles': [left, right],
                      'mean_js_divergence': sum(divergences) / len(divergences)})
    return sorted(pairs, key=lambda item: (item['mean_js_divergence'], item['styles']))


def select_similarity_pairs(action_names, *, pairs_per_group=2,
                             num_contexts=5000, seed=314159):
    if pairs_per_group < 1:
        raise ValueError('pairs_per_group must be positive')
    ranked = rank_style_pairs(action_names, num_contexts=num_contexts, seed=seed)
    if 2 * pairs_per_group > len(ranked):
        raise ValueError('Requested more distinct pairs than available')
    similar = ranked[:pairs_per_group]
    distinct = ranked[-pairs_per_group:]
    return {
        'method': 'mean_jensen_shannon_divergence_base_2',
        'context_source': 'uniform-legal-action rollouts in Leduc Holdem',
        'context_seed': seed,
        'context_count': num_contexts,
        'similar': similar,
        'distinct': distinct,
        'all_pairs_ranked': ranked,
    }
