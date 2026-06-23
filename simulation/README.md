# CMARL-ACD — Simulation (Training & Evaluation)

This file documents the **simulation-only** component of CMARL-ACD, which trains and evaluates attacker/defender
agents inside the extended Network Attack Simulator (NASim). This component needs no external tools, such as Snort/Metasploit/KVM. 
The defender perceives the network through a simulated IDS that emits noisy alerts (SSH false
positives) and benign background traffic. Two paradigms are compared:
**MAPPO** (centralized critic) and **IPPO** (independent critics).

> The **real-network testbed** evaluation lives in the sibling
> [`../real-testbed/`](../real-testbed/) directory. See the [top-level README](../README.md) for an
> overview of both components.

## Layout

```
.
├── nasim/                 # extended NASim simulator (installed via `pip install -e .`)
├── scripts/               # training & evaluation entry points
│   ├── train_marl.py                 # competitive co-training of attacker + defender agents
│   ├── train_marl_resume.py          # resume training from the latest checkpoint
│   ├── evaluate_vs_baselines.py      # evaluate a trained checkpoint vs random / NoOp baselines
│   ├── crosseval_ippo_checkpoints.py # N×N cross-evaluation of the IPPO checkpoint set (worst-case)
│   ├── crosseval_mappo_checkpoints.py# N×N cross-evaluation of the MAPPO checkpoint set (worst-case)
│   └── link_best_models_for_eval.sh  # lay best_models/ into the layout the evaluators expect
├── best_models/           # -> ../best_models (shared checkpoints, IPPO/MAPPO × scenario 1/2)
├── analysis/              # metric extraction + figure generation tools
├── setup.py               # makes the vendored nasim/ installable
└── requirements.txt
```

**Training algorithm (MAPPO vs IPPO)**

The script `train_marl.py` trains the attacker and
defender jointly; the critic architecture is chosen by the `CRITIC_CENTRALIZED`
flag near the top of the script — `True` = MAPPO (centralized critic), `False` =
IPPO (independent critics, the default).

The labels **`ippo` / `mappo`** in the cross-evaluation filenames refer to which trained
 *checkpoint set* (model directory) is being cross-evaluated, not to a critic the
 evaluation script builds (the evaluators load actor policies only).

## Setup

Requires **Python 3.9–3.12** (numpy 2.0.2 / torch 2.7.0 have no 3.13/3.14
wheels). Check `python3 --version` first — many recent macOS/Linux setups ship
3.13+, which will fail to install the pinned dependencies.

```bash
python3 -m venv .venv && source .venv/bin/activate   # ensure this python is 3.9–3.12
pip install -r requirements.txt
pip install -e .                 # installs the vendored ./nasim package
python -c "import nasim"         # sanity check
```

If your default `python3` is too new, [`uv`](https://docs.astral.sh/uv/) pins a
compatible interpreter for you (no system change required):

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e .
python -c "import nasim"         # sanity check
```

> On Apple Silicon / any CPU-only host, training and evaluation run on **CPU**
> (the code uses CUDA when available and otherwise falls back to CPU; it does
> not use Apple MPS).

The simulator is located in the `nasim/` directory (a fork of
[`Jjschwartz/NetworkAttackSimulator`](https://github.com/Jjschwartz/NetworkAttackSimulator)
extended for CMARL-ACD). The scripts also add the repository root to `sys.path`, so
they run from any working directory.

## Usage

* Training: Train the agents (default = Scenario 2 / Operational Noise, with the reward-shaping
  constants fixed in the script; IPPO by default — set `CRITIC_CENTRALIZED=True`
  in the script for MAPPO).
  ```bash
  python scripts/train_marl.py
  SCENARIO=1 python scripts/train_marl.py          # Clean Baseline (ssh FP rate 0.0)
  python scripts/train_marl_resume.py              # resume from latest checkpoint
  ```
* Evaluation #1: Evaluate a trained checkpoint against four matchups: trained defender vs.
  random attacker, self-play (trained vs. trained), random attacker vs. NoOp
  defender (baseline), and trained attacker vs. NoOp defender.
  This script reads ONLY three environment variables — `DEVICE` (cuda/cpu, auto-detected),
  `MODEL_BASE_DIR`, and `POLICY_FILENAME`. The scenario, reward-shaping constants
  and episode count are fixed inside the script.
  ```bash
  python scripts/evaluate_vs_baselines.py
  ```
* Evaluation #2: Worst-case cross-evaluation (N×N tournament over a checkpoint set). Point the script
  at a checkpoint directory via `MODEL_BASE_DIR` (the IPPO script also accepts the argument
  `--model_dir`). Cost is O(N²) × 50 episodes/match, so a full training run's checkpoints can take hours on a CPU.
  ```bash
  MODEL_BASE_DIR=<dir> python scripts/crosseval_ippo_checkpoints.py
  MODEL_BASE_DIR=<dir> python scripts/crosseval_mappo_checkpoints.py
  ```

### Evaluating the shipped `best_models/`

The evaluation/worst-case scripts expect checkpoints under `<MODEL_BASE_DIR>/`
in the per-run subdirectory layout the scripts built internally. A helper lays
out the shipped `best_models/` (via symlinks) into that structure. The helper
has no execute bit, so it must be run with `bash`:

```bash
bash scripts/link_best_models_for_eval.sh
MODEL_BASE_DIR=./best_models_PR/IPPO_scenario2 POLICY_FILENAME=defender_600K_policy.pth \
    python scripts/evaluate_vs_baselines.py
```

This writes `best_models_PR/IPPO_scenario2/grid_search_results.json` plus
per-matchup `detailed_actions_*.json`. The `IPPO_scenario2` / 600K checkpoint
matches the script's fixed Scenario-2 (operational-noise) configuration, so it
loads without a shape mismatch; a Scenario-1 checkpoint would not.

> **Quick smoke run:** the full sweep is `N_EVAL_EPISODES = 1000` × 4 matchups
> (≈ minutes-to-hours on CPU). To verify the pipeline end-to-end in seconds, set
> the `N_EVAL_EPISODES` environment variable low, e.g.
> `N_EVAL_EPISODES=10 MODEL_BASE_DIR=./best_models_PR/IPPO_scenario2 POLICY_FILENAME=defender_600K_policy.pth python scripts/evaluate_vs_baselines.py`.

> The eval/worst-case scripts otherwise default to an external `./models_torchrl_*`
> dataset (the full training run). `best_models/` ships representative
> checkpoints (IPPO best @ 600K, MAPPO best @ 1.1M).

### Useful environment variables

The scripts do not share one environment variable set — each reads only its own:

- **`train_marl.py`** — `SCENARIO` (1 = Clean Baseline / ssh FP 0.0, otherwise
  Scenario 2 / ssh FP 1.0), `SSH_FP_RATE` (overrides the rate directly),
  `PENALTY`, `RMAX`. It selects the device automatically (CUDA or CPU) and has
  **no** `DEVICE` override; the total training frames and the number of parallel
  envs are constants in the script, not env vars.
- **`evaluate_vs_baselines.py`** — `DEVICE` (cuda/cpu), `MODEL_BASE_DIR`,
  `POLICY_FILENAME` only. (The scenario, reward-shaping constants and episode
  count are fixed in the script — see the Usage note above.)
- **`crosseval_*_checkpoints.py`** — `MODEL_BASE_DIR` (the IPPO script also
  accepts `--model_dir`); device auto-detected.

## Analysis

The directory `analysis/scripts/` contains the metric-extraction and figure-generation tools, namely
`analyze_cross_evaluation_results.py`, `extract_attacker_defender_metrics.py`, and
TensorBoard export. Outputs and cached results live under `analysis/extracted_data/` and `analysis/analysis_results/`.
