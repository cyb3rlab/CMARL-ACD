# Best Models Collection

This directory contains the best performing defender models and their corresponding strongest attackers from comprehensive cross-evaluation analysis.

## Directory Structure

```
best_models/
├── IPPO_scenario1/
├── IPPO_scenario2/
├── MAPPO_scenario1/
└── MAPPO_scenario2/
```

## Model Details

### IPPO Scenario 1 (1M frames training)
- **Best Defender**: 100K frames 
  - Worst Case Score: 9.45
  - Exploitability Score: 0.00 (best possible)
- **Strongest Attacker**: 100K frames
  - Same model as defender (self-play scenario)
- **Files**:
  - `defender_100K_policy.pth` / `defender_100K_critic.pth`
  - `attacker_100K_policy.pth` / `attacker_100K_critic.pth`

### IPPO Scenario 2 (3M frames training)  
- **Best Defender**: 600K frames
  - Worst Case Score: -29.66
  - Exploitability Score: 0.00 (best in this scenario)
- **Strongest Attacker**: 1.5M frames
  - This attacker achieved the worst case score against best defender
- **Files**:
  - `defender_600K_policy.pth` / `defender_600K_critic.pth`
  - `attacker_1500K_policy.pth` / `attacker_1500K_critic.pth`

### MAPPO Scenario 1 (1M frames training)
- **Best Defender**: 100K frames
  - Worst Case Score: 9.45  
  - Exploitability Score: 0.00 (best possible)
- **Strongest Attacker**: 100K frames
  - Same model as defender (self-play scenario)
- **Files**:
  - `defender_100K_policy.pth` / `defender_100K_critic.pth`
  - `attacker_100K_policy.pth` / `attacker_100K_critic.pth`

### MAPPO Scenario 2 (3M frames training)
- **Best Defender**: 1.1M frames
  - Worst Case Score: -64.81
  - Exploitability Score: 0.00 (best in this scenario)
- **Strongest Attacker**: 800K frames  
  - This attacker achieved the worst case score against best defender
- **Files**:
  - `defender_1100K_policy.pth` / `defender_1100K_critic.pth`
  - `attacker_800K_policy.pth` / `attacker_800K_critic.pth`

## Key Insights

1. **Scenario 1 Performance**: Both IPPO and MAPPO achieve identical performance with 100K frame models (score: 9.45)

2. **Scenario 2 Comparison**: 
   - MAPPO performs better than IPPO (worst case: -64.81 vs -29.66)
   - MAPPO requires more training (1.1M frames vs 600K frames)

3. **Training Efficiency**: Early models (100K-600K frames) often outperform heavily trained models, suggesting potential overfitting or environment-specific adaptation

4. **Self-Play in Scenario 1**: The best defender and strongest attacker are the same model, indicating balanced self-play dynamics

## Usage

These models can be loaded using TorchRL framework for:
- Further evaluation against new opponents
- Transfer learning to related scenarios  
- Analysis of learned strategies and policies
- Benchmarking new training approaches

## Analysis Source

Models were selected based on comprehensive cross-evaluation analysis using the `analyze_cross_evaluation_results.py` script with exploitability scoring methodology.