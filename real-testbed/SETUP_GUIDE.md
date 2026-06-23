# NetworkAttackSimulator - Complete Setup & Running Guide

## 📋 **System Requirements Check**

### **Quick Automated Check**
Run this script first to verify all components:
```bash
./check_system.sh
```

For detailed manual verification, use the commands below:

### **1. Python Environment**
```bash
# Check Python version (Required: Python 3.9–3.12; torch 2.7.0 has no 3.13+ wheels)
python3 --version
# Expected: Python 3.9 to 3.12

# Check virtual environment
ls -la .venv/
# Should contain: bin/, include/, lib/, pyvenv.cfg

# Test virtual environment activation
source .venv/bin/activate && python --version
# Should show a 3.9–3.12 interpreter
```

### **2. KVM Virtual Machines**
```bash
# Check if all required VMs are running
sudo virsh list --all
# Required VMs should be in 'running' state:
# - vm_192_168_122_10 (subnet1)
# - vm_192_168_122_20 (subnet2)
# - vm_192_168_122_30 (subnet3)
# - vm_192_168_122_31 (subnet3)
# - vm_192_168_122_40 (subnet4)

# Start VMs if not running
sudo virsh start vm_192_168_122_10
sudo virsh start vm_192_168_122_20
sudo virsh start vm_192_168_122_30
sudo virsh start vm_192_168_122_31
sudo virsh start vm_192_168_122_40
```

### **3. Network Namespaces**
```bash
# Check if network namespaces exist
sudo ip netns list
# Required namespaces:
# - attacker_ns (id: 0)
# - normal_user_1_ns (id: 1)
# - normal_user_2_ns (id: 2)
# - normal_user_3_ns (id: 3)
# - normal_user_4_ns (id: 4)

# Test network connectivity from attacker namespace
sudo ip netns exec attacker_ns ping -c 2 192.168.122.1
# Should get successful ping responses
```

### **4. Trained Models**
```bash
# Check available scenarios
ls -la best_models/
# Should contain directories: IPPO_scenario1, IPPO_scenario2, MAPPO_scenario1, MAPPO_scenario2

# Verify model files exist
ls -la best_models/IPPO_scenario1/
# Should contain:
# - attacker_100K_policy.pth
# - attacker_100K_critic.pth
# - defender_100K_policy.pth
# - defender_100K_critic.pth
```

### **5. System Dependencies**
```bash
# Check if Metasploit is available
which msfconsole
which msfrpcd
# Should return paths to Metasploit binaries

# Check if Snort is installed and configured
sudo snort -V
# Should show Snort version

# Verify our custom Snort rules are in place
sudo ls -la /etc/snort/rules/local.rules
# Should exist with our vulnerability detection rules

# Test Snort configuration
sudo snort -T -c /etc/snort/snort.conf 2>&1 | tail -3
# Expected: "Snort successfully validated the configuration!"
```

### **6. Network Bridges & Routing**
```bash
# Check KVM bridges
brctl show
# Should show the libvirt default bridge: virbr0

# Check IP forwarding
cat /proc/sys/net/ipv4/ip_forward
# Should return: 1

# Verify iptables rules for VM internet access
sudo iptables -t nat -L POSTROUTING | grep MASQUERADE
# Should show MASQUERADE rules for VM subnets
```

---

## 🚀 **Running the Simulation - Corrected Workflow**

### **Pre-Flight Checks**
Before running any simulation, ensure all systems are ready:

```bash
# 1. Navigate to project directory
cd <REPO_ROOT>

# 2. Quick system status check
echo "=== System Status Check ==="
echo "VMs Status:"
sudo virsh list --state-running | grep vm_
echo -e "\nNetwork Namespaces:"
sudo ip netns list
echo -e "\nSnort Configuration:"
sudo snort -T -c /etc/snort/snort.conf 2>&1 | tail -1

# 3. Check if simulation is already running
pgrep -f "evaluate.py" && echo "⚠️  Evaluation already running!" || echo "✅ Ready to start a new evaluation"
```

### **Method 1: Interactive Mode (Recommended for First Time)**

```bash
# Start interactive configuration
./run_interactive.sh

# Follow the prompts:
# 1. Select Scenario (1-4)
#    - IPPO_scenario1 (recommended for testing)
#    - IPPO_scenario2
#    - MAPPO_scenario1
#    - MAPPO_scenario2
#
# 2. Choose Attacker Type
#    - Random Attacker (faster, good for testing)
#    - Trained Attacker (more realistic)
#
# 3. Set Number of Episodes (default: 3)
#    - Start with 1 episode for testing
#
# 4. Enable Console Mode? (y/n)
#    - Yes: Captures Metasploit console output
#    - No: Faster execution
#
# 5. Specify Output File? (y/n)
#    - Yes: Custom JSON output file
#    - No: Default timestamped file
```

### **Method 2: Command Line Mode**

```bash
# Basic test run (1 episode, random attacker)
./run.sh --scenario IPPO_scenario1 --attacker-type random --episodes 1 -c

# Full simulation run (trained agents, multiple episodes)
./run.sh --scenario IPPO_scenario1 --attacker-type trained --episodes 3 -c -o simulation_results.json

# Background execution with log monitoring
./run.sh --scenario IPPO_scenario1 --episodes 5 -c &
LOG_PID=$!
echo "Simulation PID: $LOG_PID"

# Monitor logs in real-time (run in another terminal)
tail -f realeval_testbed/logs/orchestrator_$(date +%Y%m%d)*.log
```

### **Method 3: With Explicit Sudo (If Required)**

```bash
# Some operations may require sudo for VM/network management
sudo ./run.sh --scenario IPPO_scenario1 --episodes 1 -c

# For debugging with elevated privileges
sudo -E ./run.sh --scenario IPPO_scenario1 --episodes 1 -c
```

---

## 📊 **Parallel Monitoring Setup**

### **1. Start Snort Detection (Terminal 1)**
```bash
cd <REPO_ROOT>
(Snort is started automatically by evaluate.py via restart_snort)
# This will monitor for our custom vulnerability rules
```

### **2. Start Simulation (Terminal 2)**
```bash
cd <REPO_ROOT>
./run.sh --scenario IPPO_scenario1 --attacker-type trained --episodes 3 -c
```

### **3. Monitor Multi-Component Logs (Terminal 3)**
```bash
cd <REPO_ROOT>

# Wait for logs to be created, then run:
LOG_DIR="./realeval_testbed/logs"
LATEST=$(ls -t "$LOG_DIR"/*.log | head -1 | sed 's/.*_\([0-9]*_[0-9]*\)\.log/\1/')

# Create tmux session with 6 panes for all components
tmux new-session -d -s "simulation_monitor" -x 200 -y 50 \
    \; set-option -g pane-border-status top \
    \; set-option -g pane-border-format "#[fg=cyan,bold]#{pane_title}#[default]" \
    \; send-keys "printf '\\033]2;ORCHESTRATOR\\033\\\\' && tail -f $LOG_DIR/orchestrator_${LATEST}.log" Enter \
    \; split-window -h \
    \; send-keys "printf '\\033]2;ATTACKER\\033\\\\' && tail -f $LOG_DIR/attacker_${LATEST}.log" Enter \
    \; split-window -h \
    \; send-keys "printf '\\033]2;DEFENDER\\033\\\\' && tail -f $LOG_DIR/defender_${LATEST}.log" Enter \
    \; select-pane -t 0 \
    \; split-window -v \
    \; send-keys "printf '\\033]2;NORMAL_USER\\033\\\\' && tail -f $LOG_DIR/normal_user_${LATEST}.log" Enter \
    \; select-pane -t 2 \
    \; split-window -v \
    \; send-keys "printf '\\033]2;IDS\\033\\\\' && tail -f $LOG_DIR/ids_${LATEST}.log" Enter \
    \; select-pane -t 4 \
    \; split-window -v \
    \; send-keys "printf '\\033]2;ENVIRONMENT\\033\\\\' && tail -f $LOG_DIR/environment_${LATEST}.log" Enter \
    \; select-layout tiled \
    \; attach-session
```

---

## 🎯 **Command Reference**

### **Available Scenarios**
| Scenario | Description | Use Case |
|----------|-------------|----------|
| `IPPO_scenario1` | Independent PPO - Basic | Testing, quick runs |
| `IPPO_scenario2` | Independent PPO - Advanced | More complex interactions |
| `MAPPO_scenario1` | Multi-Agent PPO - Basic | Cooperative learning |
| `MAPPO_scenario2` | Multi-Agent PPO - Advanced | Complex multi-agent scenarios |

### **Command Options**
```bash
# Show all available actions and exit
./run.sh --show-detail-action

# Test specific actions
./run.sh --test-attacker-action 5 --test-defender-action 3

# Save results to a JSON file
./run.sh --scenario IPPO_scenario1 --output-file results.json --episodes 1

# Use a custom checkpoint directory (via the MODELS_BASE_DIR environment variable)
MODELS_BASE_DIR=/custom/path/to/best_models ./run.sh --scenario IPPO_scenario1
```

### **Debugging Commands**
```bash
# Check virtual environment
source .venv/bin/activate && which python

# Test imports
cd realeval_testbed && python -c "from utils.component_logger import ComponentLogger; print('✅ Imports OK')"

# Check system components
sudo virsh list --all                    # VM status
sudo ip netns list                       # Network namespaces
sudo iptables -L                        # Firewall rules
sudo systemctl status libvirtd          # KVM service
```

---

## 🔧 **Troubleshooting**

### **Common Issues & Solutions**

**1. ModuleNotFoundError: No module named 'realeval_testbed'**
```bash
# Solution: Use run.sh script (sets PYTHONPATH automatically)
./run.sh --help
# Do NOT run evaluate.py directly without setting PYTHONPATH; use run.sh instead.
```

**2. VMs not responding**
```bash
# Check VM status
sudo virsh list --all
# Restart non-running VMs
sudo virsh start vm_192_168_122_10
```

**3. Network namespace issues**
```bash
# Check namespaces exist
sudo ip netns list
# Test connectivity
sudo ip netns exec attacker_ns ping -c 2 192.168.122.1
```

**4. Snort detection not working**
```bash
# Test Snort configuration
sudo snort -T -c /etc/snort/snort.conf
# Check if rules are loaded
sudo snort -T -c /etc/snort/snort.conf 2>&1 | grep "local.rules"
```

**5. Permission denied errors**
```bash
# Use sudo for VM operations
sudo ./run.sh --scenario IPPO_scenario1 --episodes 1
```

---

## 📈 **Expected Output & Results**

### **Successful Simulation Output**
```
Starting Network Attack Simulator...
PYTHONPATH: <REPO_ROOT>:
Current directory: <REPO_ROOT>/realeval_testbed
[ComponentLogger] Logging system initialized with timestamp: 20250914_HHMMSS
=== STARTING NASIM KVM SIMULATION WITH TRAINED DEFENDER ===

Episode 1/3: Running...
Step 1: Attacker=SubnetScan, Defender=DecoyServices (R_att=-1.00, R_def=-0.50)
Step 2: Attacker=ServiceScan, Defender=BlockTraffic (R_att=-1.00, R_def=-2.00)
...
Episode 1 completed: Total steps=15, Attacker reward=-25.0, Defender reward=45.0

Results saved to: kvm_simulation_results_IPPO_scenario1.json
```

### **Log File Locations**
```
realeval_testbed/logs/
├── orchestrator_20250914_HHMMSS.log    # Main coordination
├── attacker_20250914_HHMMSS.log        # Attack actions & results  
├── defender_20250914_HHMMSS.log        # Defense actions & results
├── environment_20250914_HHMMSS.log     # NASim framework logs
├── ids_20250914_HHMMSS.log            # Snort IDS alerts
└── normal_user_20250914_HHMMSS.log     # Benign user activity
```

### **JSON Results Structure**
```json
{
  "simulation_metadata": {
    "scenario": "IPPO_scenario1",
    "attacker_type": "trained",
    "episodes_completed": 3,
    "timestamp": "2025-09-14T15:55:12"
  },
  "episodes": [
    {
      "episode_id": 1,
      "steps": 15,
      "attacker_total_reward": -25.0,
      "defender_total_reward": 45.0,
      "final_observation": {...},
      "actions_taken": [...]
    }
  ]
}
```

---

## ✅ **Quick Start Checklist**

- [ ] Python 3.9–3.12 virtual environment activated
- [ ] All 5 VMs running (`sudo virsh list`)
- [ ] Network namespaces present (`sudo ip netns list`)
- [ ] Trained models available (`ls best_models/IPPO_scenario1/`)
- [ ] Snort configuration valid (`sudo snort -T -c /etc/snort/snort.conf`)
- [ ] Custom vulnerability rules loaded (`ls /etc/snort/rules/local.rules`)
- [ ] Run initial test: `./run.sh --show-detail-action`
- [ ] Execute simulation: `./run.sh --scenario IPPO_scenario1 --episodes 1 -c`
- [ ] Monitor with Snort: `(Snort is started automatically by evaluate.py via restart_snort)` (parallel terminal)

---

**🎉 You're ready to run the NetworkAttackSimulator with full vulnerability detection capabilities!**

**Start with:** `./run_interactive.sh` for your first guided execution.
