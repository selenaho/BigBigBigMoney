"""Summarize saved simulations and plot reward, noise, and Bayesian adaptation."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def analyze_run(path, threshold=0.5, sustain=5):
    """Use end-of-hand beliefs, carrying forward when no opponent action occurs.

    Recovery is measured within each strategy segment, in completed hands since
    the switch. None means the threshold was not sustained before that segment
    ended; it is not a zero-length recovery.
    """
    path = Path(path)
    config = json.loads((path / 'config.json').read_text())
    hands = read_csv(path / 'hands.csv')
    if not hands:
        raise ValueError(f'No completed hands in {path}')
    actions = read_csv(path / 'actions.csv')
    beliefs = read_csv(path / 'beliefs.csv')
    decisions = read_csv(path / 'decisions.csv')
    posterior_by_hand = {}
    for row in beliefs:
        posterior_by_hand[int(row['hand_id'])] = json.loads(row['posterior'])
    bayes = config.get('bayesian', {})
    posterior = dict(zip(bayes.get('strategies', []), bayes.get('prior', [])))
    rewards, true_prob, accuracy, entropy = [], [], [], []
    for hand in hands:
        posterior = posterior_by_hand.get(int(hand['hand_id']), posterior)
        rewards.append(float(hand['agent_0_payoff']))
        truth = hand['opponent_strategy']
        if truth in posterior:
            true_prob.append(posterior[truth])
            # Tied maxima receive fractional credit rather than favoring key order.
            winners = [s for s, p in posterior.items() if p == max(posterior.values())]
            accuracy.append(1 / len(winners) if truth in winners else 0)
            entropy.append(-sum(p * np.log(p) for p in posterior.values() if p > 0))
        else:
            true_prob.append(None)
    boundaries = [0] + [i for i, h in enumerate(hands) if i > 0 and h['switched'] == '1'] + [len(hands)]
    segments = []
    for start, end in zip(boundaries, boundaries[1:]):
        streak = 0
        recovery = None
        available = all(p is not None for p in true_prob[start:end])
        if available:
            for offset, p in enumerate(true_prob[start:end], 1):
                streak = streak + 1 if p >= threshold else 0
                if streak >= sustain:
                    recovery = offset
                    break
        segments.append({'start_hand': int(hands[start]['hand_id']),
                         'strategy': hands[start]['opponent_strategy'], 'hands': end - start,
                         'start_index': start, 'end_index': end,
                         'is_switch': start > 0, 'belief_available': available,
                         'recovery_hands': recovery,
                         'mean_reward': float(np.mean(rewards[start:end]))})
    opponent = [a for a in actions if a['player_id'] == '1']
    noise_logged = bool(opponent) and 'noise_applied' in opponent[0]
    corrupted = sum(int(a['noise_applied']) for a in opponent) if noise_logged else None
    seconds = [float(d['seconds']) for d in decisions]
    valid_prob = [p for p in true_prob if p is not None]
    summary = {'run_id': path.name, 'learner': config.get('learner'), 'seed': config.get('seed'),
               'configured_noise_rate': config.get('observation_noise', {}).get('rate', 0),
               'hands': len(hands), 'total_reward': sum(rewards),
               'mean_reward': float(np.mean(rewards)), 'opponent_actions': len(opponent),
               'corrupted_actions': corrupted,
               'observed_noise_rate': corrupted / len(opponent) if noise_logged else None,
               'mean_true_strategy_probability': float(np.mean(valid_prob)) if valid_prob else None,
               'strategy_accuracy': float(np.mean(accuracy)) if accuracy else None,
               'mean_entropy_nats': float(np.mean(entropy)) if entropy else None,
               'mean_decision_ms': 1000 * float(np.mean(seconds)) if seconds else None,
               'p95_decision_ms': 1000 * float(np.percentile(seconds, 95)) if seconds else None}
    return {'summary': summary, 'segments': segments, 'rewards': rewards,
            'config': config,
            'true_probability': true_prob, 'hand_ids': [int(h['hand_id']) for h in hands]}


def report_directory(output, runs):
    """Append the source run names to the requested output folder name."""
    run_names = '__'.join(run['summary']['run_id'] for run in runs)
    suffix = f'__{run_names}'
    return output if output.name.endswith(suffix) else output.with_name(output.name + suffix)


def write_reports(runs, output, window, threshold, sustain):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(runs[0]['summary']))
        writer.writeheader()
        writer.writerows(r['summary'] for r in runs)
    with (output / 'adaptation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['run_id'] + list(runs[0]['segments'][0]))
        writer.writeheader()
        for run in runs:
            writer.writerows(dict(run_id=run['summary']['run_id'], **s) for s in run['segments'])
    groups = {}
    for run in runs:
        s = run['summary']
        groups.setdefault((s['learner'], s['configured_noise_rate']), []).append(s['mean_reward'])
    grouped = [{'learner': agent, 'noise_rate': rate, 'runs': len(values),
                'mean_reward': float(np.mean(values)),
                'std_across_runs': float(np.std(values, ddof=1)) if len(values) > 1 else None}
               for (agent, rate), values in sorted(groups.items())]
    (output / 'report.json').write_text(json.dumps(
        {'settings': {'rolling_window': window, 'recovery_probability': threshold,
                      'recovery_consecutive_hands': sustain},
         'runs': runs, 'noise_groups': grouped}, indent=2, allow_nan=False) + '\n')
    return grouped


def plot_reports(runs, groups, output, window):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for run in runs:
        s = run['summary']
        label = f"{s['run_id']} ({s['learner']}, noise={s['configured_noise_rate']:g})"
        rewards = np.array(run['rewards'])
        x = run['hand_ids']
        axes[0, 0].plot(x, np.cumsum(rewards), label=label)
        rolling = [np.mean(rewards[max(0, i - window + 1):i + 1]) for i in range(len(rewards))]
        axes[0, 1].plot(x, rolling, label=label)
        axes[1, 0].plot(x, [np.nan if p is None else p for p in run['true_probability']], label=label)
        for segment in run['segments']:
            if segment['is_switch']:
                for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
                    ax.axvline(segment['start_hand'], color='gray', alpha=.15)
        # Each switch contributes only until its next switch, without crossing segments.
        switched = [seg for seg in run['segments'] if seg['is_switch']]
        if switched:
            curves = []
            for seg in switched:
                start = x.index(seg['start_hand'])
                curves.append(np.cumsum(rewards[start:start + seg['hands']]) / np.arange(1, seg['hands'] + 1))
            mean = [np.mean([c[i] for c in curves if len(c) > i]) for i in range(max(map(len, curves)))]
            axes[1, 1].plot(range(1, len(mean) + 1), mean, label=label)
    for ax, title, ylabel in zip(axes.flat,
            ['Cumulative reward', f'Rolling reward (up to {window} hands)',
             'End-of-hand belief in the true style', 'Mean reward since switch (averaged over switches)'],
            ['Total payoff', 'Payoff per hand', 'Probability', 'Payoff per hand']):
        ax.set(title=title, xlabel='Hand', ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 1].set_xlabel('Completed hands since switch')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output / 'trajectories.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for agent in sorted({g['learner'] for g in groups}):
        data = [g for g in groups if g['learner'] == agent]
        ax.errorbar([g['noise_rate'] for g in data], [g['mean_reward'] for g in data],
                    yerr=[g['std_across_runs'] or 0 for g in data], marker='o', capsize=4, label=agent)
    ax.set(xlabel='Configured noise probability', ylabel='Mean payoff per hand',
           title='Reward versus noise (error bars: sample SD across runs)')
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'noise_comparison.png', dpi=160)
    plt.close(fig)


def _suite_identity(run):
    experiment = run['config'].get('experiment', {})
    name = experiment.get('name', 'unclassified')
    condition = experiment.get('condition', {})
    if name == 'strategy_similarity':
        pair = condition.get('similarity_pair', [])
        condition_id = f"{condition.get('similarity_group', 'unknown')}-{'-'.join(pair)}"
    else:
        condition_id = experiment.get('condition_id', 'unclassified')
    return name, condition_id, condition


def _mean_ci(values, *, seed=20261202, samples=5000):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return None, None, None
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, None, None
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return mean, float(low), float(high)


def _write_csv(path, rows, columns):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _recovery_for_run(run, benchmarks, window, tolerance, sustain):
    """Measure reward recovery against a stationary style-specific benchmark."""
    name, _, _ = _suite_identity(run)
    if name not in ('switching_frequency', 'strategy_similarity'):
        return []
    agent = run['summary']['learner']
    # The fixed rule policy is a non-learning reference, not an adaptation method.
    if agent == 'rule_based':
        return []
    rewards = run['rewards']
    records = []
    for segment in run['segments']:
        if not segment['is_switch']:
            continue
        target = benchmarks.get((agent, segment['strategy']))
        if target is None:
            continue
        start, end = segment['start_index'], segment['end_index']
        values = rewards[start:end]
        streak = 0
        recovered = None
        for end_offset in range(window, len(values) + 1):
            rolling = float(np.mean(values[end_offset - window:end_offset]))
            if rolling >= target - tolerance:
                streak += 1
                if streak >= sustain:
                    recovered = end_offset
                    break
            else:
                streak = 0
        length = len(values)
        records.append({
            'run_id': run['summary']['run_id'], 'seed': run['summary']['seed'],
            'learner': agent, 'experiment': name,
            'condition_id': _suite_identity(run)[1], 'strategy': segment['strategy'],
            'target_stationary_reward': target, 'segment_hands': length,
            'recovered': int(recovered is not None),
            'recovery_hands': recovered,
            'restricted_recovery_hands': recovered if recovered is not None else length,
        })
    return records


def _aggregate_by_seed(rows, metric):
    """Average repeated schedules within a seed before treating seeds as replicates."""
    per_seed = defaultdict(list)
    for row in rows:
        if row.get(metric) is not None:
            per_seed[row['seed']].append(float(row[metric]))
    return [float(np.mean(values)) for _, values in sorted(per_seed.items())]


def _suite_plots(runs, aggregates, adaptation, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    agent_order = ['rule_based', 'linucb', 'linucb_windowed', 'linucb_discounted',
                   'bayesian', 'bayesian_windowed', 'bayesian_decay']
    style_order = ['tight_aggressive', 'loose_aggressive', 'tight_passive',
                   'loose_passive', 'maniac', 'calling_station']

    def categorical_plot(experiment, x_key, filename, xlabel, title, *, condition_filter=None):
        data = [row for row in aggregates if row['experiment'] == experiment and
                row['metric'] == 'mean_reward' and
                (condition_filter is None or condition_filter(row))]
        if not data:
            return
        conditions = {row['condition_id']: row['condition'] for row in data}
        if x_key == 'opponent_style':
            condition_ids = sorted(conditions, key=lambda key: style_order.index(
                conditions[key].get(x_key)) if conditions[key].get(x_key) in style_order else 99)
            x_values = [conditions[key].get(x_key, key) for key in condition_ids]
        elif x_key == 'switch_interval_hands':
            condition_ids = sorted(conditions, key=lambda key: conditions[key].get(x_key, 0))
            x_values = [conditions[key].get(x_key, key) for key in condition_ids]
        elif x_key == 'noise_rate':
            condition_ids = sorted(conditions, key=lambda key: conditions[key].get(x_key, 0))
            x_values = [conditions[key].get(x_key, key) for key in condition_ids]
        else:
            condition_ids = sorted(conditions)
            x_values = [conditions[key].get(x_key, key) for key in condition_ids]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for agent in agent_order:
            lookup = {row['condition_id']: row for row in data if row['learner'] == agent}
            points = [(x, lookup[key]) for key, x in zip(condition_ids, x_values) if key in lookup]
            if points:
                xs, ys = zip(*[(x, row['mean']) for x, row in points])
                lows = [0 if row['ci_low'] is None else row['mean'] - row['ci_low'] for _, row in points]
                highs = [0 if row['ci_high'] is None else row['ci_high'] - row['mean'] for _, row in points]
                ax.errorbar(xs, ys, yerr=[lows, highs], marker='o', capsize=3, label=agent)
        if x_key in ('opponent_style',):
            ax.set_xticks(range(len(x_values)), x_values, rotation=25, ha='right')
        ax.set(xlabel=xlabel, ylabel='Mean reward per hand', title=title)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    categorical_plot('stationary', 'opponent_style', 'stationary_reward.png',
                     'Fixed opponent style', 'Stationary opponents: reward by style')
    categorical_plot('switching_frequency', 'switch_interval_hands', 'switching_reward.png',
                     'Hands between style switches', 'Switching frequency: reward')

    noise_styles = sorted({row['condition'].get('opponent_style') for row in aggregates
                           if row['experiment'] == 'observation_noise' and row['metric'] == 'mean_reward'})
    if noise_styles:
        fig, axes = plt.subplots(1, len(noise_styles), figsize=(6 * len(noise_styles), 5), squeeze=False)
        for ax, style in zip(axes.flat, noise_styles):
            categorical_plot_data = [row for row in aggregates
                                     if row['experiment'] == 'observation_noise' and
                                     row['metric'] == 'mean_reward' and
                                     row['condition'].get('opponent_style') == style]
            for agent in agent_order:
                points = sorted([row for row in categorical_plot_data if row['learner'] == agent],
                                key=lambda row: row['condition'].get('noise_rate', 0))
                if points:
                    ax.errorbar([r['condition']['noise_rate'] for r in points],
                                [r['mean'] for r in points],
                                yerr=[[0 if r['ci_low'] is None else r['mean'] - r['ci_low'] for r in points],
                                      [0 if r['ci_high'] is None else r['ci_high'] - r['mean'] for r in points]],
                                marker='o', capsize=3, label=agent)
            ax.set(title=style, xlabel='Observation noise rate', ylabel='Mean reward per hand')
            ax.grid(alpha=.25)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('Observation noise: reward by noise rate')
        fig.tight_layout()
        fig.savefig(output / 'noise_reward.png', dpi=160)
        plt.close(fig)

    for group in ('similar', 'distinct'):
        data = [row for row in aggregates if row['experiment'] == 'strategy_similarity' and
                row['metric'] == 'mean_reward' and row['condition'].get('similarity_group') == group]
        if not data:
            continue
        pairs = sorted({tuple(row['condition'].get('similarity_pair', [])) for row in data})
        labels = [f'{pair[0]} / {pair[1]}' for pair in pairs]
        fig, ax = plt.subplots(figsize=(max(8, len(pairs) * 2.2), 5.5))
        for agent in agent_order:
            selected = []
            for pair in pairs:
                candidates = [row for row in data if row['learner'] == agent and
                              tuple(row['condition'].get('similarity_pair', [])) == pair]
                selected.append(candidates[0] if candidates else None)
            xs = [i for i, row in enumerate(selected) if row is not None]
            if xs:
                points = [selected[i] for i in xs]
                ax.errorbar(xs, [r['mean'] for r in points],
                            yerr=[[0 if r['ci_low'] is None else r['mean'] - r['ci_low'] for r in points],
                                  [0 if r['ci_high'] is None else r['ci_high'] - r['mean'] for r in points]],
                            marker='o', capsize=3, label=agent)
        ax.set(xticks=range(len(labels)), xticklabels=labels,
               xlabel='Opponent style pair', ylabel='Mean reward per hand',
               title=f'Strategy similarity ({group} pairs)')
        ax.tick_params(axis='x', rotation=20)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / f'similarity_{group}_reward.png', dpi=160)
        plt.close(fig)

    adaptation_groups = defaultdict(list)
    for row in adaptation:
        adaptation_groups[(row['experiment'], row['condition_id'], row['learner'])].append(row)
    adaptation_summary = []
    for (experiment, condition_id, learner), rows in sorted(adaptation_groups.items()):
        per_seed_time = defaultdict(list)
        per_seed_success = defaultdict(list)
        for row in rows:
            per_seed_time[row['seed']].append(row['restricted_recovery_hands'])
            per_seed_success[row['seed']].append(row['recovered'])
        times = [float(np.mean(values)) for values in per_seed_time.values()]
        successes = [float(np.mean(values)) for values in per_seed_success.values()]
        mean, low, high = _mean_ci(times)
        success_mean, success_low, success_high = _mean_ci(successes)
        adaptation_summary.append({'experiment': experiment, 'condition_id': condition_id,
                                   'learner': learner, 'runs': len(times),
                                   'mean_restricted_recovery_hands': mean,
                                   'recovery_ci_low': low, 'recovery_ci_high': high,
                                   'recovery_rate': success_mean,
                                   'recovery_rate_ci_low': success_low,
                                   'recovery_rate_ci_high': success_high})

    switch_adaptation = [row for row in adaptation_summary if row['experiment'] == 'switching_frequency']
    if switch_adaptation:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for agent in agent_order:
            points = sorted([row for row in switch_adaptation if row['learner'] == agent],
                            key=lambda row: int(row['condition_id'].split('-')[-1]))
            if points:
                x = [int(row['condition_id'].split('-')[-1]) for row in points]
                ax.errorbar(x, [row['mean_restricted_recovery_hands'] for row in points],
                            yerr=[[0 if row['recovery_ci_low'] is None else row['mean_restricted_recovery_hands'] - row['recovery_ci_low'] for row in points],
                                  [0 if row['recovery_ci_high'] is None else row['recovery_ci_high'] - row['mean_restricted_recovery_hands'] for row in points]],
                            marker='o', capsize=3, label=agent)
        ax.set(xlabel='Hands between style switches', ylabel='Restricted recovery time (hands)',
               title='Adaptation speed by switching frequency')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / 'switching_adaptation_speed.png', dpi=160)
        plt.close(fig)

    similarity_adaptation = [row for row in adaptation_summary if row['experiment'] == 'strategy_similarity']
    if similarity_adaptation:
        groups = sorted({row['condition_id'].split('-')[0] for row in similarity_adaptation})
        fig, axes = plt.subplots(1, len(groups), figsize=(7 * len(groups), 5), squeeze=False)
        for ax, group in zip(axes.flat, groups):
            selected = [row for row in similarity_adaptation if row['condition_id'].startswith(group + '-')]
            pairs = sorted({row['condition_id'][len(group) + 1:].rsplit('-starts-', 1)[0]
                            for row in selected})
            for agent in agent_order:
                points = []
                for pair in pairs:
                    matching = [row for row in selected if row['learner'] == agent and
                                row['condition_id'] == group + '-' + pair]
                    if matching:
                        points.append((pairs.index(pair), matching[0]))
                if points:
                    xs = [x for x, _ in points]
                    ys = [row['mean_restricted_recovery_hands'] for _, row in points]
                    lows = [0 if row['recovery_ci_low'] is None else
                            row['mean_restricted_recovery_hands'] - row['recovery_ci_low']
                            for _, row in points]
                    highs = [0 if row['recovery_ci_high'] is None else
                             row['recovery_ci_high'] - row['mean_restricted_recovery_hands']
                             for _, row in points]
                    ax.errorbar(xs, ys, yerr=[lows, highs], marker='o', capsize=3, label=agent)
            ax.set(xticks=range(len(pairs)), xticklabels=pairs,
                   xlabel='Opponent style pair', ylabel='Restricted recovery time (hands)',
                   title=f'{group.capitalize()} pairs')
            ax.tick_params(axis='x', rotation=20)
            ax.grid(alpha=.25)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle('Adaptation speed by style similarity')
        fig.tight_layout()
        fig.savefig(output / 'similarity_adaptation_speed.png', dpi=160)
        plt.close(fig)

    # Align reward trajectories at opponent switches; average switches within a run first.
    switch_curves = defaultdict(list)
    similarity_curves = defaultdict(list)
    for run in runs:
        experiment, condition_id, condition = _suite_identity(run)
        segments = [segment for segment in run['segments'] if segment['is_switch']]
        if not segments:
            continue
        curves = []
        for segment in segments:
            values = run['rewards'][segment['start_index']:segment['end_index']]
            if values:
                curves.append(np.cumsum(values) / np.arange(1, len(values) + 1))
        if not curves:
            continue
        curve = [float(np.mean([values[i] for values in curves if len(values) > i]))
                 for i in range(max(map(len, curves)))]
        agent, seed = run['summary']['learner'], run['summary']['seed']
        if experiment == 'switching_frequency':
            switch_curves[(condition_id, agent, seed)].append(curve)
        elif experiment == 'strategy_similarity':
            group = condition.get('similarity_group')
            similarity_curves[(group, agent, seed)].append(curve)

    def average_curves_by_seed(curve_map):
        result = defaultdict(list)
        for (condition, agent, seed), values in curve_map.items():
            length = max(map(len, values))
            curve = [float(np.mean([v[i] for v in values if len(v) > i]))
                     for i in range(length)]
            result[(condition, agent)].append((seed, curve))
        return result

    switch_averages = average_curves_by_seed(switch_curves)
    intervals = sorted({int(key.rsplit('-', 1)[-1]) for key, _agent, _seed in switch_curves})
    if intervals:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), squeeze=False)
        for ax, interval in zip(axes.flat, intervals):
            condition_id = f'interval-{interval}'
            for agent in agent_order:
                seed_curves = switch_averages.get((condition_id, agent), [])
                if not seed_curves:
                    continue
                max_len = max(len(curve) for _, curve in seed_curves)
                xs, means, lows, highs = [], [], [], []
                for i in range(max_len):
                    values = [curve[i] for _, curve in seed_curves if len(curve) > i]
                    mean, low, high = _mean_ci(values)
                    xs.append(i + 1); means.append(mean)
                    lows.append(mean if low is None else low)
                    highs.append(mean if high is None else high)
                ax.plot(xs, means, label=agent)
                if len(seed_curves) > 1:
                    ax.fill_between(xs, lows, highs, alpha=.12)
            ax.set(title=f'Switch interval: {interval} hands',
                   xlabel='Hands after switch', ylabel='Mean cumulative reward per hand')
            ax.grid(alpha=.25)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('Reward adaptation after opponent switches')
        fig.tight_layout()
        fig.savefig(output / 'switching_adaptation_curve.png', dpi=160)
        plt.close(fig)

    similarity_averages = average_curves_by_seed(similarity_curves)
    similarity_groups = [group for group in ('similar', 'distinct')
                         if any(key[0] == group for key in similarity_averages)]
    if similarity_groups:
        fig, axes = plt.subplots(1, len(similarity_groups),
                                 figsize=(7 * len(similarity_groups), 5.5), squeeze=False)
        for ax, group in zip(axes.flat, similarity_groups):
            for agent in agent_order:
                seed_curves = similarity_averages.get((group, agent), [])
                if not seed_curves:
                    continue
                max_len = max(len(curve) for _, curve in seed_curves)
                xs, means, lows, highs = [], [], [], []
                for i in range(max_len):
                    values = [curve[i] for _, curve in seed_curves if len(curve) > i]
                    mean, low, high = _mean_ci(values)
                    xs.append(i + 1); means.append(mean)
                    lows.append(mean if low is None else low)
                    highs.append(mean if high is None else high)
                ax.plot(xs, means, label=agent)
                if len(seed_curves) > 1:
                    ax.fill_between(xs, lows, highs, alpha=.12)
            ax.set(title=f'{group.capitalize()} pairs', xlabel='Hands after switch',
                   ylabel='Mean cumulative reward per hand')
            ax.grid(alpha=.25)
        axes.flat[0].legend(fontsize=7)
        fig.suptitle('Reward adaptation by opponent similarity')
        fig.tight_layout()
        fig.savefig(output / 'similarity_adaptation_curve.png', dpi=160)
        plt.close(fig)

    # One overhead point per agent and experiment; each condition contributes equally.
    overhead_by_seed = defaultdict(list)
    for run in runs:
        experiment, _, _ = _suite_identity(run)
        overhead = run['summary']['mean_decision_ms']
        if overhead is not None:
            overhead_by_seed[(experiment, run['summary']['learner'], run['summary']['seed'])].append(overhead)
    overhead_groups = defaultdict(list)
    for (experiment, agent, _seed), values in overhead_by_seed.items():
        overhead_groups[(experiment, agent)].append(float(np.mean(values)))
    if overhead_groups:
        experiments = sorted({key[0] for key in overhead_groups})
        fig, axes = plt.subplots(1, len(experiments), figsize=(6 * len(experiments), 5), squeeze=False)
        for ax, experiment in zip(axes.flat, experiments):
            agents = [agent for agent in agent_order if (experiment, agent) in overhead_groups]
            means, lows, highs = [], [], []
            for agent in agents:
                mean, low, high = _mean_ci(overhead_groups[(experiment, agent)])
                means.append(mean); lows.append(0 if low is None else mean - low)
                highs.append(0 if high is None else high - mean)
            ax.errorbar(range(len(agents)), means, yerr=[lows, highs], marker='o', capsize=3)
            ax.set(xticks=range(len(agents)), xticklabels=agents,
                   xlabel='Agent', ylabel='Mean decision time (ms)', title=experiment)
            ax.tick_params(axis='x', rotation=25)
            ax.grid(alpha=.25)
        fig.suptitle('Computational overhead by experiment')
        fig.tight_layout()
        fig.savefig(output / 'decision_overhead.png', dpi=160)
        plt.close(fig)

    return adaptation_summary


def evaluate_suite(run_paths, output, *, rolling_window=10, recovery_sustain=3,
                   recovery_tolerance=0.25):
    """Aggregate matched experiment runs and write run-level and summary plots."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    runs = [analyze_run(path) for path in run_paths]
    # Stationary mean reward is the target after switching to a given style.
    stationary = defaultdict(list)
    for run in runs:
        experiment, _, condition = _suite_identity(run)
        if experiment == 'stationary':
            stationary[(run['summary']['learner'], condition.get('opponent_style'))].append(
                run['summary']['mean_reward'])
    benchmarks = {key: float(np.mean(values)) for key, values in stationary.items()}

    run_rows = []
    for run in runs:
        experiment, condition_id, condition = _suite_identity(run)
        summary = run['summary']
        run_rows.append({'run_id': summary['run_id'], 'experiment': experiment,
                         'condition_id': condition_id, 'learner': summary['learner'],
                         'seed': summary['seed'], 'mean_reward': summary['mean_reward'],
                         'mean_decision_ms': summary['mean_decision_ms'],
                         'observed_noise_rate': summary['observed_noise_rate'],
                         'condition': json.dumps(condition, sort_keys=True)})
    _write_csv(output / 'run_summary.csv', run_rows,
               ['run_id', 'experiment', 'condition_id', 'learner', 'seed',
                'mean_reward', 'mean_decision_ms', 'observed_noise_rate', 'condition'])

    grouped_runs = defaultdict(list)
    for run in runs:
        experiment, condition_id, condition = _suite_identity(run)
        grouped_runs[(experiment, condition_id, run['summary']['learner'])].append(run)
    aggregates = []
    group_rows = []
    for (experiment, condition_id, learner), group_runs in sorted(grouped_runs.items()):
        condition = _suite_identity(group_runs[0])[2]
        metrics = {}
        for metric in ('mean_reward', 'mean_decision_ms', 'observed_noise_rate'):
            seed_values = defaultdict(list)
            for run in group_runs:
                value = run['summary'].get(metric)
                if value is not None:
                    seed_values[run['summary']['seed']].append(float(value))
            values = [float(np.mean(v)) for v in seed_values.values()]
            mean, low, high = _mean_ci(values)
            metrics[metric] = (mean, low, high, len(values))
        for metric, (mean, low, high, count) in metrics.items():
            if mean is None:
                continue
            row = {'experiment': experiment, 'condition_id': condition_id,
                   'learner': learner, 'condition': condition, 'metric': metric,
                   'runs': count, 'mean': mean, 'ci_low': low, 'ci_high': high}
            aggregates.append(row)
            group_rows.append({'experiment': experiment, 'condition_id': condition_id,
                               'learner': learner, 'metric': metric, 'runs': count,
                               'mean': mean, 'ci95_low': low, 'ci95_high': high,
                               'condition': json.dumps(condition, sort_keys=True)})
    _write_csv(output / 'condition_summary.csv', group_rows,
               ['experiment', 'condition_id', 'learner', 'metric', 'runs', 'mean',
                'ci95_low', 'ci95_high', 'condition'])

    adaptation = []
    for run in runs:
        adaptation.extend(_recovery_for_run(run, benchmarks, rolling_window,
                                            recovery_tolerance, recovery_sustain))
    adaptation_summary = _suite_plots(runs, aggregates, adaptation, output)
    _write_csv(output / 'adaptation_by_switch.csv', adaptation,
               ['run_id', 'seed', 'learner', 'experiment', 'condition_id', 'strategy',
                'target_stationary_reward', 'segment_hands', 'recovered',
                'recovery_hands', 'restricted_recovery_hands'])
    _write_csv(output / 'adaptation_summary.csv', adaptation_summary,
               ['experiment', 'condition_id', 'learner', 'runs',
                'mean_restricted_recovery_hands', 'recovery_ci_low', 'recovery_ci_high',
                'recovery_rate', 'recovery_rate_ci_low', 'recovery_rate_ci_high'])

    # Paired comparisons are calculated after averaging any multiple schedules per seed.
    by_agent_seed = defaultdict(list)
    for run in runs:
        experiment, condition_id, _ = _suite_identity(run)
        by_agent_seed[(experiment, condition_id, run['summary']['seed'],
                       run['summary']['learner'])].append(run['summary']['mean_reward'])
    comparisons = []
    pairs = [('rule_based', agent) for agent in AGENTS_FOR_COMPARISONS]
    pairs.extend([('linucb', 'bayesian'), ('linucb_windowed', 'bayesian_windowed'),
                  ('linucb_discounted', 'bayesian_decay')])
    comparison_groups = defaultdict(list)
    for key in list(by_agent_seed):
        experiment, condition_id, seed, _agent = key
        for left, right in pairs:
            left_values = by_agent_seed.get((experiment, condition_id, seed, left))
            right_values = by_agent_seed.get((experiment, condition_id, seed, right))
            if left_values and right_values:
                comparison_groups[(experiment, condition_id, left, right)].append(
                    (seed, float(np.mean(right_values) - np.mean(left_values))))
    for (experiment, condition_id, left, right), values in sorted(comparison_groups.items()):
        # De-duplicate keys reached through each agent's seed row.
        by_seed = {seed: difference for seed, difference in values}
        differences = list(by_seed.values())
        mean, low, high = _mean_ci(differences)
        comparisons.append({'experiment': experiment, 'condition_id': condition_id,
                            'reference_agent': left, 'comparison_agent': right,
                            'paired_mean_reward_difference': mean,
                            'ci95_low': low, 'ci95_high': high,
                            'paired_seeds': len(differences)})
    _write_csv(output / 'paired_comparisons.csv', comparisons,
               ['experiment', 'condition_id', 'reference_agent', 'comparison_agent',
                'paired_mean_reward_difference', 'ci95_low', 'ci95_high', 'paired_seeds'])

    report = {'settings': {'confidence_interval': '95% percentile bootstrap across paired seeds',
                           'bootstrap_samples': 5000,
                           'recovery_window_hands': rolling_window,
                           'recovery_sustain_hands': recovery_sustain,
                           'recovery_tolerance_chips_per_hand': recovery_tolerance,
                           'recovery_target': 'stationary mean reward for the same learner and opponent style',
                           'unrecovered_time': 'capped at the segment length (restricted recovery time)'},
              'stationary_benchmarks': [
                  {'learner': learner, 'opponent_style': style, 'mean_reward': reward}
                  for (learner, style), reward in sorted(benchmarks.items())],
              'conditions': group_rows, 'adaptation_summary': adaptation_summary,
              'paired_comparisons': comparisons}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Wrote experiment summaries and graphs to {output}')
    return output


AGENTS_FOR_COMPARISONS = ('linucb', 'linucb_windowed', 'linucb_discounted',
                          'bayesian', 'bayesian_windowed', 'bayesian_decay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='*', type=Path, help='Run directories to compare')
    parser.add_argument('--suite-manifest', type=Path,
                        help='Aggregate all runs listed in an experiment-suite manifest')
    parser.add_argument('--output-dir', type=Path,
                        help='Output folder prefix (default: results/metrics/noise-analysis for one run, '
                             'results/metrics/comparison for multiple runs); run names are appended')
    parser.add_argument('--window', type=int, default=25)
    parser.add_argument('--recovery-threshold', type=float, default=.5)
    parser.add_argument('--recovery-sustain', type=int, default=5)
    parser.add_argument('--recovery-window', type=int, default=10)
    parser.add_argument('--recovery-tolerance', type=float, default=.25)
    args = parser.parse_args()
    if args.window < 1 or args.recovery_sustain < 1 or args.recovery_window < 1 or \
            args.recovery_tolerance < 0 or not 0 < args.recovery_threshold <= 1:
        parser.error('Windows and sustain must be positive, tolerance nonnegative, and threshold in (0, 1]')
    if args.suite_manifest:
        if args.runs:
            parser.error('Pass either run directories or --suite-manifest, not both')
        try:
            manifest = json.loads(args.suite_manifest.read_text())
            run_paths = [Path(p) for p in manifest['runs']]
            output = args.output_dir or args.suite_manifest.parent / 'summary-graphs'
            evaluate_suite(run_paths, output, rolling_window=args.recovery_window,
                           recovery_sustain=args.recovery_sustain,
                           recovery_tolerance=args.recovery_tolerance)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
        return
    if not args.runs:
        parser.error('Provide run directories or --suite-manifest')
    try:
        runs = [analyze_run(p, args.recovery_threshold, args.recovery_sustain) for p in args.runs]
        prefix = args.output_dir or Path('results/metrics') / (
            'noise-analysis' if len(runs) == 1 else 'comparison')
        output = report_directory(prefix, runs)
        grouped = write_reports(runs, output, args.window,
                                args.recovery_threshold, args.recovery_sustain)
        plot_reports(runs, grouped, output, args.window)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'Wrote metrics and plots to {output}')
    print('Compare matched settings and multiple seeds; one run per noise level has no variability estimate.')


if __name__ == '__main__':
    main()
