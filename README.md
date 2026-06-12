# CMARL-ACD: Competitive Multi-Agent Reinforcement Learning for Autonomous Cyber Defense

CMARL-ACD is a competitive Multi-Agent Reinforcement Learning (MARL) framework
for autonomous cyber defense under Intrusion Detection System (IDS) uncertainty
conditions, developed by the [Cybersecurity Research Lab](https://www.jaist.ac.jp/is/labs/beuran-lab/)
at Japan Advanced Institute of Science and Technology
([JAIST](https://www.jaist.ac.jp/english/)), Ishikawa, Japan.

Attacker and defender agents co-evolve inside an extended
[Network Attack Simulator (NASim)](https://github.com/Jjschwartz/NetworkAttackSimulator)
in which the defender perceives the network only through a simulated IDS that
emits noisy alerts (SSH false positives) and benign background traffic. Two
training paradigms are compared: **MAPPO** (centralized critic) and **IPPO**
(independent critics). The trained policies are then validated, without
retraining, on a real network testbed driven by the Snort IDS and the Metasploit
penetration testing framework.

<div align="center">
  <img src="figures/architecture_simulation.png" width="48%" alt="Simulation environment with an IDS simulator">
  <img src="figures/architecture_real_environment.png" width="48%" alt="Real environment with the Snort IDS">
  <br>
  <em>System architectures used for CMARL-ACD training and evaluation:
  (left) simulation environment with an IDS simulator;
  (right) real environment with the Snort IDS.</em>
</div>

The repository is organized into two self-contained components:

| Directory | Role |
|-----------|------|
| [`simulation/`](simulation/) | Training **and** evaluation in the extended NASim simulator. Trains the competitive attacker/defender agents (MAPPO or IPPO) and evaluates them against baselines and in worst-case cross-evaluation. Needs no Snort/Metasploit/KVM. |
| [`real-testbed/`](real-testbed/) | Evaluation **only**, on a live KVM testbed with a real Snort IDS, Metasploit + Nmap tooling, iptables blocking, and Docker decoys. Loads an already-trained policy and runs it; it trains nothing. Requires root and a provisioned Linux host. |

Sample trained checkpoints (IPPO/MAPPO × Scenario 1/2) are shared under
[`best_models/`](best_models/) and used by both components.

## Prerequisites

- **Python 3.9–3.12** (the pinned `numpy 2.0.2` / `torch 2.7.0` have no 3.13+
  wheels — check `python3 --version` first).
- For `simulation/`: `torch`, `torchrl`, `tensordict` (installed from
  `requirements.txt`). Runs on CUDA when available, otherwise CPU.
- For `real-testbed/`: a provisioned **Linux** host with **root** access — KVM
  victim VMs, a `virbr0` bridge, attacker/normal-user network namespaces, the
  Snort IDS, `msfrpcd`, Docker, and iptables. There is no macOS/Windows path.

## Setup

### Simulation (training & evaluation)

```bash
cd simulation
python3 -m venv .venv && source .venv/bin/activate   # ensure this python is 3.9–3.12
pip install -r requirements.txt
pip install -e .                 # installs the vendored ./nasim package
python -c "import nasim"         # sanity check
```

If your default `python3` is 3.13+, [`uv`](https://docs.astral.sh/uv/) pins a
compatible interpreter without changing your system:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt && uv pip install -e .
```

### Real testbed (evaluation only)

```bash
cd real-testbed
python3 -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.12 .venv
pip install -r requirements.txt
```

The full host provisioning (KVM VMs, namespaces, Snort, Metasploit, Docker) is
described in [`real-testbed/SETUP_GUIDE.md`](real-testbed/SETUP_GUIDE.md). Snort
is started automatically by the evaluator. The victim VM addresses default to the
libvirt range `192.168.122.0/24`; set your own in
[`real-testbed/realeval_testbed/config/simulation_config.py`](real-testbed/realeval_testbed/config/simulation_config.py).

## Quick Start

### Train and evaluate in simulation
* Training: Default = Scenario 2 (Operational Noise); IPPO by default. Set `CRITIC_CENTRALIZED=True` near the top of the script to train MAPPO instead.
  ```bash
  cd simulation
  python scripts/train_marl.py
  SCENARIO=1 python scripts/train_marl.py          # Scenario 1 (Clean Baseline)
  python scripts/train_marl_resume.py              # resume from the latest checkpoint
  ```
* Evaluation #1: Evaluate a shipped checkpoint against baselines (trained vs. random / NoOp).
  ```bash
  bash scripts/link_best_models_for_eval.sh
  MODEL_BASE_DIR=./best_models_PR/IPPO_scenario2 POLICY_FILENAME=defender_600K_policy.pth \
      python scripts/evaluate_vs_baselines.py
  ```
* Evaluation #2: Worst-case cross-evaluation (N×N tournament over a checkpoint set).
  ```bash
  MODEL_BASE_DIR=<dir> python scripts/crosseval_mappo_checkpoints.py
  ```

> **MAPPO vs IPPO:** `train_marl.py` trains the attacker and defender jointly;
> the critic architecture is chosen by the `CRITIC_CENTRALIZED` flag near the top
> of the script — `True` = MAPPO (centralized critic), `False` = IPPO
> (independent critics, the default). It is a single trainer, not two.

### Evaluate on the real testbed
* Evaluation of trained models on the real testbed. `run.sh` sets `PYTHONPATH` for you. The testbed requires execution as `root`.
  ```bash
  cd real-testbed
  sudo VICTIM_VM_USER=<vm_user> VICTIM_VM_PASS=<vm_pass> \
      ./run.sh --scenario IPPO_scenario2 --episodes 2 -c
  ```

> **Command details:** `--scenario` is one of `IPPO_scenario1`, `IPPO_scenario2`, `MAPPO_scenario1`,
> `MAPPO_scenario2`. Results are written to `result/kvm_simulation_results_<scenario>.json`.

**NOTE:** See [`simulation/README.md`](simulation/README.md) and
[`real-testbed/README.md`](real-testbed/README.md) for the full per-component
documentation (every script, environment variable, and output file).

## Repository Layout

```
.
├── simulation/        # training & evaluation in the extended NASim simulator
│   ├── nasim/         #   extended NASim (installed via `pip install -e .`)
│   ├── scripts/       #   train_marl.py, evaluate_vs_baselines.py, crosseval_*.py
│   └── analysis/      #   metric extraction + figure generation
├── real-testbed/      # evaluation on a live KVM / Snort / Metasploit testbed
│   ├── realeval_testbed/   #   evaluate.py entry point + IDS / tool integrations
│   ├── snort_rules/        #   Snort SSH detection rules
│   └── SETUP_GUIDE.md      #   full host provisioning guide
├── best_models/       # sample trained checkpoints (IPPO/MAPPO × scenario 1/2)
├── figures/           # architecture diagrams
└── LICENSE.md         # MIT (derived from upstream NASim)
```

## Responsible Use

This code is released for **research and educational purposes only**. The
`real-testbed/` component drives offensive security tooling (Nmap, Metasploit,
and SSH brute-force traffic generators) and must be run **only against systems
you own or are explicitly authorized to test**, inside an isolated lab network
(the defaults target the private libvirt range `192.168.122.0/24`). Do not point
it at production or third-party systems. The authors accept no liability for
misuse.

## References

This repository accompanies the following paper:
* T. C. Nguyen and R. Beuran, "CMARL-ACD: Competitive Multi-Agent Reinforcement
  Learning for Autonomous Cyber Defense Under IDS Uncertainty Conditions,"
  *Computers & Security* (under review), 2026.

The simulator extends
[`Jjschwartz/NetworkAttackSimulator`](https://github.com/Jjschwartz/NetworkAttackSimulator).
See [`LICENSE.md`](LICENSE.md) (MIT; derived from upstream NASim).
