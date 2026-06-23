# CMARL-ACD — Real-Network Testbed Evaluation

This file documents the **evaluation-only** component of CMARL-ACD that uses a real network testbed. The evaluation loads an
**already-trained** defender (and optionally attacker) policy and runs it
against live KVM virtual machines, with a real **Snort** IDS, **Metasploit** +
**Nmap** attacker tooling, **iptables** blocking, and **Docker** decoys. It does
**not** train the agents.

> The training / simulation codebase lives in the sibling
> [`../simulation/`](../simulation/) directory. See the
> [top-level README](../README.md) for an overview of both components.

## Layout

```
.
├── realeval_testbed/         # the real-testbed evaluation package
│   ├── evaluate.py           #   entry point: load a trained policy, run on the testbed
│   ├── ids_integrator/       #   real Snort fast-alert tail + parse
│   ├── tool_executors/       #   attacker (Nmap + Metasploit) / defender (iptables + decoy)
│   ├── utils/                #   msf_rpc_manager, iptables_manager, command_executor, parsers
│   ├── kvm_hooks/            #   KVM/libvirt-backed environment
│   ├── normal_user_simulator/#   Normal User Scheduler (benign SSH traffic)
│   ├── security_scripts/     #   deploy_decoy.sh / cleanup_decoys.sh (Docker honeypots)
│   ├── config/               #   VM/IP mappings, namespaces (credentials via env vars)
│   └── nasim/                #   real-env NASim variant (process_real_ids_alert)
├── best_models/              # -> ../best_models (shared checkpoints, IPPO/MAPPO × scenario 1/2)
├── snort_rules/local.rules   # Snort SSH detection rules
├── logger.py                 # shared logging
├── users.txt / passwords.txt # lab attack wordlists (synthetic placeholders)
├── run.sh / run_interactive.sh
├── SETUP_GUIDE.md            # full host setup
├── requirements.txt
└── result/                   # evaluation output JSON (git-ignored)
```

## Entry point

The script `realeval_testbed/evaluate.py` loads the trained policy for a scenario from
`best_models/<SCENARIO>/` and evaluates it on the testbed. It takes the argument 
`--scenario` (one of `IPPO_scenario1`, `IPPO_scenario2`, `MAPPO_scenario1`, or
`MAPPO_scenario2`).

* Option 1: Run from the repository root directory; `run.sh` sets `PYTHONPATH` and cd's into `realeval_testbed/`:
  ```bash
  sudo VICTIM_VM_USER=<vm_user> VICTIM_VM_PASS=<vm_pass> \
      ./run.sh --scenario IPPO_scenario2 --episodes 2 -c
  ```
* Option 2: Run the evaluation script directly:
  ```bash
  sudo VICTIM_VM_USER=<vm_user> VICTIM_VM_PASS=<vm_pass> \
      PYTHONPATH="$PWD:$PWD/realeval_testbed" \
      python realeval_testbed/evaluate.py --scenario IPPO_scenario2 --episodes 2
  ```

Outputs are written to `result/kvm_simulation_results_<scenario>.json`.

## Setup

The testbed needs **root** and a provisioned **Linux** host: KVM victim VMs, a
`virbr0` bridge, attacker/normal-user network namespaces, Snort (with
`snort_rules/local.rules` included), `msfrpcd`, Docker, and iptables. See
[`SETUP_GUIDE.md`](SETUP_GUIDE.md). Snort is started automatically by
`evaluate.py` via `restart_snort()`. There is no macOS/Windows path — the
evaluator shells out to `snort` / `iptables` / `ip netns` / `virsh`.

Python **3.9–3.12** (torch 2.7.0 / numpy 2.0.2 have no 3.13+ wheels):

```bash
python3 -m venv .venv && source .venv/bin/activate   # or: uv venv --python 3.12 .venv
pip install -r requirements.txt
```

The file `requirements.txt` includes everything the entry point imports — `torch`,
`torchrl`, `tensordict` (to load the `best_models/` policies), plus `paramiko`
and `pymetasploit3` (SSH to the victim VMs / Metasploit RPC). KVM is driven
through the `virsh` CLI, so no `libvirt-python` binding is required.

## Environment variables

| Variable | Purpose | Default |
|----------|---------|---------|
| `VICTIM_VM_USER` / `VICTIM_VM_PASS` | SSH credentials for the victim VMs | `vmuser` / `vmpass` (placeholders) |
| `MODELS_BASE_DIR` | Checkpoint root | repo `best_models/` |
| `SCENARIO` | Default scenario | `IPPO_scenario1` |

No real credentials are included in the repository; set `VICTIM_VM_USER`/`VICTIM_VM_PASS` as appropriate for your
testbed. The wordlists (`users.txt`/`passwords.txt`) are synthetic placeholders.
