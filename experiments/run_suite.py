"""Run the four matched experiments and generate their summary graphs."""

import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import json
from pathlib import Path

import rlcard

from experiments.calibrate_bayesian import calibrate_likelihoods
from experiments.evaluate import evaluate_suite
from experiments.strategy_similarity import select_similarity_pairs
from main import run_simulation


AGENTS = ('rule_based', 'linucb', 'linucb_windowed', 'linucb_discounted',
          'bayesian', 'bayesian_windowed', 'bayesian_decay')
STATIONARY_STYLES = ('tight_aggressive', 'loose_aggressive', 'tight_passive',
                     'loose_passive', 'maniac', 'calling_station')
SWITCH_INTERVALS = (25, 50, 100, 200)
NOISE_RATES = (0.0, 0.1, 0.2, 0.4)
NOISE_STYLES = ('tight_passive', 'maniac')


def parse_seeds(value):
    try:
        if '-' in value:
            start, end = (int(part) for part in value.split('-', 1))
            seeds = list(range(start, end + 1))
        else:
            seeds = [int(part) for part in value.split(',')]
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('use a range such as 101-120 or comma-separated seeds')
    if not seeds or any(seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError('seeds must be unique nonnegative integers')
    return seeds


def experiment_conditions(selected_experiments, similarity):
    conditions = []
    if 'stationary' in selected_experiments:
        for style in STATIONARY_STYLES:
            conditions.append({'experiment': 'stationary', 'condition_id': f'style-{style}',
                               'opponents': [style], 'switch_every': 2000,
                               'noise_rate': 0.0, 'condition': {'opponent_style': style}})
    if 'switching' in selected_experiments:
        for interval in SWITCH_INTERVALS:
            conditions.append({'experiment': 'switching_frequency',
                               'condition_id': f'interval-{interval}',
                               'opponents': ['random'], 'switch_every': interval,
                               'noise_rate': 0.0,
                               'condition': {'switch_interval_hands': interval,
                                             'schedule': 'seeded_random_over_six_styles'}})
    if 'noise' in selected_experiments:
        for style in NOISE_STYLES:
            for rate in NOISE_RATES:
                conditions.append({'experiment': 'observation_noise',
                                   'condition_id': f'{style}-noise-{rate:g}',
                                   'opponents': [style], 'switch_every': 2000,
                                   'noise_rate': rate,
                                   'condition': {'opponent_style': style,
                                                 'noise_rate': rate}})
    if 'similarity' in selected_experiments:
        for group in ('similar', 'distinct'):
            for pair in similarity[group]:
                left, right = pair['styles']
                for start_style, other_style in ((left, right), (right, left)):
                    conditions.append({
                        'experiment': 'strategy_similarity',
                        'condition_id': f"{group}-{left}-{right}-starts-{start_style}",
                        'opponents': [start_style, other_style],
                        'switch_every': 100,
                        'noise_rate': 0.0,
                        'condition': {'similarity_group': group,
                                      'similarity_pair': [left, right],
                                      'similarity_score': pair['mean_js_divergence'],
                                      'starting_style': start_style,
                                      'switch_interval_hands': 100},
                    })
    return conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments', nargs='+',
                        choices=['stationary', 'switching', 'noise', 'similarity'],
                        default=['stationary', 'switching', 'noise', 'similarity'])
    parser.add_argument('--seeds', type=parse_seeds, default=parse_seeds('101-120'),
                        help='Seed range (e.g. 101-120) or comma-separated seeds')
    parser.add_argument('--num-games', type=int, default=2000)
    parser.add_argument('--similarity-contexts', type=int, default=5000)
    parser.add_argument('--pairs-per-similarity-group', type=int, default=2)
    parser.add_argument('--suite-root', type=Path, default=Path('results/experiment-suites'))
    parser.add_argument('--calibration-hands', type=int, default=2000)
    parser.add_argument('--calibration-seed', type=int, default=1729)
    parser.add_argument('--linucb-alpha', type=float, default=1.0)
    parser.add_argument('--recovery-window', type=int, default=10)
    parser.add_argument('--recovery-sustain', type=int, default=3)
    parser.add_argument('--recovery-tolerance', type=float, default=0.25)
    args = parser.parse_args()
    if args.num_games < 1 or args.similarity_contexts < 1 or args.calibration_hands < 1:
        parser.error('num-games, similarity-contexts, and calibration-hands must be positive')
    if args.pairs_per_similarity_group < 1:
        parser.error('pairs-per-similarity-group must be positive')
    if set(args.experiments) & {'switching', 'similarity'} and 'stationary' not in args.experiments:
        parser.error('switching and similarity adaptation metrics require stationary benchmark runs; include stationary')
    if args.recovery_window < 1 or args.recovery_sustain < 1 or args.recovery_tolerance < 0:
        parser.error('recovery settings must be positive (tolerance may be zero)')

    env = rlcard.make('leduc-holdem')
    similarity = select_similarity_pairs(
        env.actions, pairs_per_group=args.pairs_per_similarity_group,
        num_contexts=args.similarity_contexts, seed=314159)
    conditions = experiment_conditions(args.experiments, similarity)
    suite_id = datetime.now(timezone.utc).strftime('suite-%Y%m%dT%H%M%SZ')
    suite_dir = args.suite_root / suite_id
    raw_root = suite_dir / 'runs'
    raw_root.mkdir(parents=True, exist_ok=False)

    # One clean calibration model is reused for every Bayesian run.
    likelihood_path = suite_dir / 'likelihoods.json'
    calibration = calibrate_likelihoods(env.actions, args.calibration_hands,
                                        args.calibration_seed)
    calibration.save(likelihood_path)

    manifest = {
        'suite_id': suite_id,
        'assumptions': {
            'seeds_are_paired_across_agents_and_conditions': True,
            'learner_variants': list(AGENTS),
            'linucb_window_size': 30,
            'bayesian_window_size': 30,
            'linucb_discount_factor': 0.95,
            'bayesian_decay_factor': 0.95,
            'linucb_alpha': args.linucb_alpha,
            'games_per_run': args.num_games,
            'stationary_noise_rate': 0.0,
            'noise_styles': list(NOISE_STYLES),
            'noise_rates': list(NOISE_RATES),
            'similarity_switch_interval_hands': 100,
            'similarity_metric': similarity['method'],
            'similarity_context_source': similarity['context_source'],
            'similarity_context_seed': similarity['context_seed'],
            'similarity_context_count': similarity['context_count'],
            'similarity_pairs_per_group': args.pairs_per_similarity_group,
            'similarity_order_is_counterbalanced': True,
            'switching_frequency_schedule': 'seeded_random_among_six_styles_no_consecutive_repeat',
            'noise_is_uniform_substitution_with_different_legal_action': True,
            'metric_unit_of_replication': 'run_seed; average repeated schedules within seed first',
            'confidence_intervals': '95% percentile bootstrap over seed-level summaries, 5000 resamples',
            'recovery_target': 'stationary mean reward for learner and new opponent style',
            'recovery_window_hands': args.recovery_window,
            'recovery_tolerance_chips_per_hand': args.recovery_tolerance,
            'recovery_sustain_hands': args.recovery_sustain,
            'rule_based_recovery_metric': 'not applicable; retained as reward and timing baseline',
            'unrecovered_switches': 'capped at segment length for restricted mean; also reported as failures',
        },
        'seeds': args.seeds,
        'conditions': conditions,
        'similarity_pairs': similarity,
        'likelihood_model': str(likelihood_path),
        'runs': [],
    }
    manifest_path = suite_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    total_runs = len(conditions) * len(args.seeds) * len(AGENTS)
    for run_number, (condition, seed, agent) in enumerate(
            ((condition, seed, agent) for condition in conditions
             for seed in args.seeds for agent in AGENTS), 1):
        metadata = {
            'name': condition['experiment'],
            'condition_id': condition['condition_id'],
            'condition': condition['condition'],
            'replicate_seed': seed,
            'suite_id': suite_id,
        }
        # Hide per-run console chatter while retaining concise suite progress.
        with open('/dev/null', 'w') as sink, redirect_stdout(sink):
            run_dir = run_simulation(
                num_games=args.num_games, seed=seed,
                opponent_names=condition['opponents'],
                switch_every=condition['switch_every'], output_dir=raw_root,
                agent=agent, likelihood_path=likelihood_path,
                calibration_hands=args.calibration_hands,
                calibration_seed=args.calibration_seed,
                noise_rate=condition['noise_rate'],
                linucb_alpha=args.linucb_alpha,
                linucb_window_size=30, linucb_discount_factor=0.95,
                bayesian_window_size=30, bayesian_decay_factor=0.95,
                experiment_metadata=metadata)
        manifest['runs'].append(str(run_dir))
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'[{run_number}/{total_runs}] {condition["experiment"]} '
              f'{condition["condition_id"]} seed={seed} agent={agent}', flush=True)

    graph_dir = suite_dir / 'summary-graphs'
    evaluate_suite([Path(path) for path in manifest['runs']], graph_dir,
                   rolling_window=args.recovery_window,
                   recovery_sustain=args.recovery_sustain,
                   recovery_tolerance=args.recovery_tolerance)
    print(f'Suite data: {suite_dir}')
    print(f'Summary graphs: {graph_dir}')


if __name__ == '__main__':
    main()
