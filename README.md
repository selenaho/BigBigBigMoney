# BigBigBigMoney

RLCard Leduc Hold'em, two players. Player 0 is the evaluated agent (rule-based, LinUCB, or Bayesian). Player 1 uses the six controlled opponent policies and switches between them. 

## Installation

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment

The default number of games is 100 and the default seed is 42:

```sh
python main.py --agent rule_based --opponent random --switch-every 25 --num-games 100 --seed 42
python main.py --agent linucb --opponent random --switch-every 25 --num-games 100 --seed 42
python main.py --agent linucb_windowed --linucb-window-size 100 --opponent random --num-games 1000
python main.py --agent linucb_discounted --linucb-discount-factor 0.99 --opponent random --num-games 1000
python main.py --agent bayesian --opponent random --switch-every 25 --num-games 100 --seed 42
```

Each run creates a new `results/run-*` directory.

### Follow a demo hand by hand

Add `--demo` for a narrated terminal demo, or `--demo-step` to press Enter
after each action:

```sh
python main.py --agent bayesian_windowed --opponent tight_aggressive maniac --switch-every 3 --num-games 6 --demo-step
python main.py --agent linucb --num-games 5 --demo
```

The demo shows pre-action board/pot context and legal actions, the chosen action,
and why it was selected: Bayesian estimated payoffs for each alternative,
LinUCB predicted reward and exploration bonus, or the baseline's rule preference.
Bayesian beliefs appear at decision time and after opponent observations.
Hand results show payoff, cumulative payoff, and the running average.
Style switches are labeled as spectator information hidden from the learner;
noisy observations explicitly distinguish actual actions from what the learner
saw. Private cards are omitted. Scores are estimates, and belief confidence
does not guarantee correctness. The normal CSV logs are still saved.
Without either flag, the usual compact output is retained. Closed input in
step mode falls back to automatic playback. Press `Q + Enter` at any step
prompt to quit, or press Ctrl-C at any time (including automatic playback).
Exiting a live simulation retains logs already written; the current hand may
be incomplete. Both controls exit cleanly without a traceback.

Replay an existing run without running a new simulation:

```sh
python -m experiments.replay results/run-rnw2ffqe --step
python -m experiments.replay results/run-rnw2ffqe --start-hand 24 --num-hands 5
python -m experiments.replay results/experiment-suites/suite-20261202T171341Z/runs/run-4e8epvr8 --step
```

Omit `--step` to print automatically. Replay reads `config.json`, `hands.csv`,
and `actions.csv`, plus `decisions.csv` and `beliefs.csv` when present.
Bayesian logs include estimated action payoffs and beliefs. Existing LinUCB
and baseline logs do not contain score breakdowns or rule explanations; replay
labels those as unavailable. Running totals include earlier hands even when
starting partway through a run. Replay does not modify the saved files.
In step mode, press `Q + Enter` to quit early; Ctrl-C also stops replay at
any time without changing the saved run.

`config.json` records the seeds, opponent schedule, action mapping, and game count.
`hands.csv` records strategy labels, changes, action counts, and final payoffs.
`actions.csv` records pre-action public cards, total committed chips (`pot`),
acting-player committed chips (`player_chips`), legal actions, and the chosen action.
Payoffs use RLCard's native units. Hand IDs and decision indices start at 1.
A switch occurs between hands: interval 25 gives changes at hands 26, 51, 76.
The first hand is not marked as a switch. No private cards are written to logs.

`--opponent random` selects an initial style from the six controlled styles and
randomly selects a different style every `--switch-every` completed hands. With
25, switches occur at hands 26, 51, and 76. This interval counts hands, not
individual betting actions. The schedule uses its own RNG seeded with `seed + 3`,
so the same seed reproduces the style schedule independently of observation noise.
Actual style labels appear in `hands.csv`, and `config.json` records the schedule
mode, candidate styles, and seed.

Use `--opponent random_actions` for the original policy that picks a random legal
action on every decision. Explicit lists such as `--opponent tight_aggressive
maniac` still cycle in order. The `random` switching mode must be used alone.

#### Unit test to verify if poker enviroment is working

```sh
python -m unittest discover -s tests -v
```

## Baseline rules

Pair or king: raise, then check, call, fold in legal preference order.
Unpaired queen: check, call, fold, raise.
Unpaired jack: check, fold, call, raise.

The baseline uses its own card and the public card, with no opponent modeling or 
learning.

## LinUCB agents

`--agent linucb` uses standard LinUCB and retains every past decision. For
non-stationary opponents, `--agent linucb_windowed` keeps only the latest
`--linucb-window-size` learner decisions (default 100), while
`--agent linucb_discounted` weights past decisions by powers of
`--linucb-discount-factor` (default 0.99; must be between 0 and 1). All variants
use `--linucb-alpha` (default 1.0) to set the exploration bonus. Standard LinUCB
does not use the window size or discount factor.

Each chosen action is paired with its context and, once the hand ends, that
hand's payoff. Window and discount updates process these samples in the order
the LinUCB agent made its decisions. The run's `config.json` records the selected
variant and its applicable parameters.

```sh
python main.py --agent linucb --linucb-alpha 1.0 --opponent maniac --num-games 1000
python main.py --agent linucb_windowed --linucb-window-size 200 --opponent random --num-games 1000
python main.py --agent linucb_discounted --linucb-discount-factor 0.97 --opponent random --num-games 1000
```

## Bayesian agents

Starts with equal probabilities for six opponent styles: `tight_aggressive`,
`loose_aggressive`, `tight_passive`, `loose_passive`, `maniac`, and `calling_station`.
Updates beliefs after each opponent action. `--agent bayesian` retains all
historical evidence. `--agent bayesian_windowed` uses only the latest
`--bayesian-window-size` opponent observations (default 30). The window spans
hands and switches; it counts opponent actions, not hands. The original prior
stays fixed, and old likelihood contributions are removed as new ones arrive.
`--agent bayesian_decay` gradually discounts older evidence using
`--bayesian-decay-factor` (default 0.95; strictly between 0 and 1). An observation
k opponent actions ago has weight `gamma ** k`; the newest has weight 1.
Decay applies per opponent observation across hands and switches, with a fixed prior.
Opponent private cards and true strategy labels are hidden from the agent.

```sh
python main.py --agent bayesian --opponent tight_aggressive maniac --switch-every 100 --num-games 1000
python main.py --agent bayesian_windowed --bayesian-window-size 30 --opponent tight_aggressive maniac --switch-every 100 --num-games 1000
python main.py --agent bayesian_decay --bayesian-decay-factor 0.95 --opponent tight_aggressive maniac --switch-every 100 --num-games 1000
```

The first step automatically trains action likelihoods using 2,000 simulated hands
per style. Adjust this with `--calibration-hands`, or reuse a saved model with
`--likelihood-model results/run-XXXX/likelihoods.json`.

Actions maximize estimated chip payoff using possible opponent hands and predicted
responses. Planning considers one opponent response followed by a showdown estimate.

Bayesian runs additionally save `likelihoods.json` (trained model), `beliefs.csv`
(strategy probabilities), and `decisions.csv` (action values and timing). LinUCB
runs also log per-decision timing in `decisions.csv` for overhead comparisons.
`config.json` records the Bayesian variant and its window size or decay factor.
All three Bayesian variants can reuse the same calibrated likelihood model.

## Observation noise

The proposal's observation-noise experiment is implemented as action-label
substitution. At each opponent decision, `--noise-rate` is the probability of
reporting a uniformly sampled *different* legal action to the learner. A decision
with only one legal action is left unchanged. The default rate is zero.

```sh
python main.py --agent bayesian --opponent random --switch-every 25 --num-games 100 --seed 42 --noise-rate 0.2 --noise-seed 44
```

One noisy observation is shared by the learner's opponent-action callback and
its full-hand and current-street action histories. The opponent and game environment
use actual actions; cards, pot sizes, legal moves, rewards, and strategy labels
are not corrupted. Calibration continues to use clean simulated actions.
Rule-based agents do not consume opponent action histories. LinUCB uses the
opponent's current-street raise, call, and fold rates and observed-action count,
so this noise model can affect its context when an opponent action is corrupted.

Noise uses an independent random generator (`--noise-seed`, default `seed + 2`).
`config.json` records its rate, seed, and model. In `actions.csv`, `action` and
`action_id` remain ground truth; `observed_action`, `observed_action_id`, and
`noise_applied` record what the learner saw. Learner actions are never corrupted.
`beliefs.csv` records the observed action used for each Bayesian update.

## Metrics and plots

Evaluate one or more saved runs:

```sh
python -m experiments.evaluate results/run-al_ypooz
python -m experiments.evaluate results/run-FIRST results/run-SECOND --window 25
```

Simulation runs stay directly under `results/run-*`. Evaluations default to
`results/metrics/noise-analysis__RUN` for one run and
`results/metrics/comparison__RUN1__RUN2` for multiple runs. Plot and report
filenames inside those folders stay unchanged. To use a custom folder prefix,
pass `--output-dir results/metrics/NAME`; source run names are appended automatically.

The evaluator writes:

- `summary.csv`: total/mean reward, actual corruption rate, end-of-hand strategy
  accuracy, probability of the true strategy, entropy, and mean/p95 decision time.
- `adaptation.csv`: each strategy segment and its recovery time. By default recovery
  requires five consecutive end-of-hand beliefs assigning at least 50% to the true
  strategy (`--recovery-threshold`, `--recovery-sustain`). Time counts completed
  hands through confirmation. Blank recovery means no recovery before the next
  switch/end, or no applicable beliefs; check `belief_available`. The initial
  segment is acquisition, not post-switch adaptation (`is_switch=false`).
- `trajectories.png`: cumulative reward, rolling reward, probability of the true
  strategy, and reward since switching, averaged over switches within each run.
- `noise_comparison.png`: mean reward by agent/noise rate, with sample standard
  deviation across runs when multiple runs are supplied.
- `report.json`: settings, summaries, per-hand series, segments, and grouped results.

Beliefs carry forward on hands without opponent observations. Strategy metrics
are unavailable for opponents outside the Bayesian model (such as `random_actions`).
Decision timing is logged for Bayesian and LinUCB agents. Entropy measures
confidence, not correctness. A low entropy can accompany the wrong strategy.

For noise experiments, run rates such as 0, 0.1, 0.2, and 0.4 with the same set of
several seeds, hand counts, opponent schedules, and calibration model. Pass those
run folders to the evaluator. Grouping uses agent and noise rate only, so supply
comparable runs and avoid duplicate seeds. Error bars describe variability across
runs, not confidence intervals; one run cannot establish an average noise effect.
Changed learner decisions can change later game trajectories even with matched seeds.

## Full experiment suite

Run the four experiment matrices, aggregate the recorded metrics, and generate
the summary artifacts with:

```sh
python -m experiments.run_suite
```

The suite compares seven player agents: the rule-based baseline, standard,
windowed, and discounted LinUCB, and standard, windowed, and decay Bayesian.
Runs use matched seeds 101-120 and 2,000 hands per run by default. All Bayesian
runs reuse one likelihood model calibrated with 2,000 hands per style at seed
1729. Window variants use size 30; discounted variants use factor 0.95; LinUCB
uses alpha 1.0. Override seeds or run length for a pilot, for example
`--seeds 101-102 --num-games 100`.

The four experiments are:

- **Stationary opponents:** each of the six styles is held fixed for a run.
- **Switching frequency:** the opponent switches among the six styles every
  25, 50, 100, or 200 hands.
- **Observation noise:** rates 0, 0.1, 0.2, and 0.4 are tested against fixed
  `tight_passive` and `maniac` styles.
- **Strategy similarity:** two pairs with the lowest and two with the highest
  mean Jensen-Shannon divergence are selected from the six styles. Divergence
  is measured over a seeded set of legal observations; both starting orders
  are run, with switches every 100 hands.

The captured metrics include reward per hand, opponent style and switch labels,
observed action corruption, decision time, and (for Bayesian agents) posterior
beliefs. The evaluator averages each run’s metrics across matched seeds, reports
95% bootstrap intervals and paired reward differences, and calculates reward-
based adaptation speed for switching experiments. Recovery is measured against
the same agent’s stationary mean reward for the new style, using a 10-hand
rolling mean, a 0.25 chip/hand tolerance, and three consecutive qualifying
hands. Unrecovered switches are capped at the segment length and also counted
as failures.

The completed full suite used seeds 101-120, 2,000 hands per run, 26 conditions,
and 3,640 runs. Its manifest and raw run logs are in
`results/experiment-suites/suite-20261202T172233Z/`. Summary graphs and metric
reports are in
`results/experiment-suites/suite-20261202T172233Z/summary-graphs/`.
`manifest.json` records the experiment conditions, seeds, agent parameters,
similarity pairs, calibration details, and metric settings.

To regenerate the graphs from a completed suite:

```sh
python -m experiments.evaluate --suite-manifest results/experiment-suites/suite-20261202T172233Z/manifest.json
```
