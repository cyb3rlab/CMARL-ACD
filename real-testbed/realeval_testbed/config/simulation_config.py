# config/simulation_config.py

# --- Network Namespace Information ---
import os


ATTACKER_NAMESPACE = "attacker_ns"
NORMAL_USER_NAMESPACES = [
    "normal_user_1_ns",
    "normal_user_2_ns",
    "normal_user_3_ns",
    "normal_user_4_ns",
]  # Maximum of 4 normal users

# --- KVM Network Information ---
KVM_BRIDGE_INTERFACE = "virbr0" # KVM bridge interface (usually virbr0)

ATTACKER_IPS = [
    "192.168.122.50"  # IP of attacker_ns
]
NORMAL_USER_IPS = [
    "192.168.122.51", # IP of normal_user_1_ns
    "192.168.122.52",  # IP of normal_user_2_ns
    "192.168.122.53",
    "192.168.122.54"
]

# --- Victim VM Information ---
# Mapping: (subnet_id_nasim, host_id_nasim) -> "ip_thuc_te_vm"
# Must match the NASim scenario (e.g., "tiny-small")
# This IP address must be within the IP range the namespaces can route to (e.g., 192.168.122.0/24)
VICTIM_VMS_MAPPING = {
    # For the "tiny-small" scenario, hosts may include (1,0), (2,0), (3,0), (3,1), (4,0)
    # Replace with the actual IPs of the VMs you created on KVM
    (1, 0): "192.168.122.10", # Subnet1-host0
    (2, 0): "192.168.122.20", # Subnet2-host0
    (3, 0): "192.168.122.30", # Subnet3-host0,
    (3, 1): "192.168.122.31", # Subnet3-host1
    (4, 0): "192.168.122.40", # Subnet4-host0
}

# Probability that a normal user selects each NASim address when interacting
# Values are expressed as percentages summing to 100
NORMAL_USER_TARGET_WEIGHTS = {
    (1, 0): 70,
    (2, 0): 10,
    (3, 0): 10,
    (3, 1): 5,
    (4, 0): 5,
}

# SSH login credentials for the victim VMs
# Mapping: (subnet_id_nasim, host_id_nasim) -> {"user": "u", "pass": "p", "key_path": "/path", "port": 22}
# Credentials read from the VICTIM_VM_USER / VICTIM_VM_PASS environment variables
# so they are not hardcoded. Defaults are placeholders for a local lab VM.
_VM_USER = os.environ.get("VICTIM_VM_USER", "vmuser")
_VM_PASS = os.environ.get("VICTIM_VM_PASS", "vmpass")
_VM_CRED = {"user": _VM_USER, "pass": _VM_PASS, "ssh_port": 22}
VICTIM_VM_CREDENTIALS = {
    (1, 0): dict(_VM_CRED),
    (2, 0): dict(_VM_CRED),
    (3, 0): dict(_VM_CRED),
    (3, 1): dict(_VM_CRED),
    (4, 0): dict(_VM_CRED),
}

# VM Name Mapping - Pre-computed mapping for performance
VM_NAME_MAPPING = {
    (1, 0): "vm_192_168_122_10",
    (2, 0): "vm_192_168_122_20",
    (3, 0): "vm_192_168_122_30",
    (3, 1): "vm_192_168_122_31",
    (4, 0): "vm_192_168_122_40",
}

def get_vm_name_from_nasim_addr(host_id: tuple) -> str:
    """Convert NASim address to KVM VM name format.
    
    Args:
        host_id: Tuple of (subnet_id, host_id)
        
    Returns:
        VM name in format 'vm_192_168_122_10'
        
    Raises:
        ValueError: If no VM mapping exists for the given host_id
    """
    vm_name = VM_NAME_MAPPING.get(host_id)
    if vm_name:
        return vm_name
    
    # Fallback to IP conversion if not in pre-computed mapping
    ip = VICTIM_VMS_MAPPING.get(host_id)
    if not ip:
        raise ValueError(f"No VM mapping found for host {host_id}")
    
    return f"vm_{ip.replace('.', '_')}"

# --- Tool Configuration ---
# Path to the scripts on the VM (e.g., for the Defender)
REMOTE_SCRIPTS_PATH = "/opt/security_scripts" # Location of scripts such as deploy_decoy.sh

# Configuration for the Attacker Executor (e.g., IP range information for NASim subnets)
# Mapping: subnet_id_nasim -> "actual_subnet_ip_range" (used for SubnetScan)
NASIM_SUBNET_RANGES_MAPPING = {
    1: "192.168.122.0/24",
    2: "192.168.122.0/24",
    3: "192.168.122.0/24",
    4: "192.168.122.0/24",
}

# Default timeout for commands
DEFAULT_COMMAND_TIMEOUT = 120 # Seconds

# Path to the files containing the username and password lists for Metasploit
USERS_FILE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'users.txt'))
PASSWORDS_FILE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'passwords.txt'))

# Configuration for creating the NASim environment (taken from Step 2)
NASIM_SCENARIO_NAME = "tiny-small"
NASIM_SEED = 42
NASIM_FULLY_OBS = False
NASIM_FLAT_ACTIONS = True
NASIM_FLAT_OBS = False # Use a 2D matrix

# NASimEnv will fall back to its default values for these parameters
# if you strictly follow evaluate.py when calling make_benchmark.
# See Step 2 for details.
# However, if you want these values to take effect, you must ensure
# they are passed correctly into the NASimEnv constructor.
# For example, to use these values, you should initialize NASimEnv directly
# after loading the scenario, instead of relying solely on the limited parameters of make_benchmark.
# For the purposes of Step 3, we assume NASimEnv has been initialized with the desired configuration.

# Defender parameters (e.g., if you initialize NASimEnv directly)
PENALTY_DEFENDER_BLOCKS_WRONGLY = 40.0
R_MAX_PENALTY_TIME = 10.0

# Other reward/penalty parameters and normal user settings (customize if desired)
REWARD_FACTOR_DEFENDER_CORRECT_BLOCK = 0.5
ALPHA_PENALTY_TIME = 1.0
BETA_PENALTY_TIME = 0.1
REWARD_DEFENDER_DECOY_TRIGGERED = 20.0
NUM_NORMAL_USERS = 4  # Desired value
NORMAL_USER_ACTION_RATE = 0.3  # Desired value
