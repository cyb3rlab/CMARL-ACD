# normal_user_simulator/scheduler.py
import time
import random
import threading
from typing import List, Dict, Optional, Tuple, Any

# Import component logger
from utils.component_logger import ComponentLogger

# Import from other files in the project
from utils.command_executor import execute_local_command_in_ns
from config.simulation_config import (
    NORMAL_USER_NAMESPACES, # List of normal user namespace names
    NORMAL_USER_IPS,        # Corresponding list of IPs (to determine which namespace uses which IP)
    VICTIM_VMS_MAPPING,     # Mapping (subnet,host) -> real IP
    DEFAULT_COMMAND_TIMEOUT,
    NORMAL_USER_TARGET_WEIGHTS
)


# Map each namespace name to its IP (if needed, or assume corresponding order)
# It is better to explicitly configure which namespace uses which IP
NORMAL_USER_NS_TO_IP_MAP = dict(zip(NORMAL_USER_NAMESPACES, NORMAL_USER_IPS))


class NormalUserScheduler:
    def __init__(self,
                 action_interval_min_sec: float = 5.0,
                 action_interval_max_sec: float = 20.0):
        """
        action_interval_min_sec: Minimum wait time between actions (seconds).
        action_interval_max_sec: Maximum wait time.
        """
        self.action_interval_min = action_interval_min_sec
        self.action_interval_max = action_interval_max_sec
        self.logger = ComponentLogger.get_normal_user_logger()
        self.victim_nasim_addresses = list(VICTIM_VMS_MAPPING.keys()) # List of (subnet,host)
        self.running = False
        self.thread: Optional[threading.Thread] = None

        if not self.victim_nasim_addresses:
            self.logger.warning("VICTIM_VMS_MAPPING is empty. Normal users will have no targets.")
        
        self.logger.info(f"Initialized. Action interval: {action_interval_min_sec}-{action_interval_max_sec}s.")
        self.logger.info(f"Normal User Namespaces: {NORMAL_USER_NAMESPACES}")
        self.logger.info(f"Targetable Victim NASim Addrs: {self.victim_nasim_addresses}")

    def _get_random_victim_vm_ip(self) -> Optional[str]:
        """Select a victim VM IP based on the configured weights."""
        if not self.victim_nasim_addresses:
            return None

        # Get the available addresses that are present in the weight table
        available_addrs = [addr for addr in self.victim_nasim_addresses
                           if addr in NORMAL_USER_TARGET_WEIGHTS]
        if not available_addrs:
            random_nasim_addr = random.choice(self.victim_nasim_addresses)
        else:
            weights = [NORMAL_USER_TARGET_WEIGHTS[addr] for addr in available_addrs]
            random_nasim_addr = random.choices(available_addrs, weights=weights, k=1)[0]

        return VICTIM_VMS_MAPPING.get(random_nasim_addr)

    def _choose_and_execute_action(self, ns_name: str):
        """Select and execute a random action for a normal user namespace."""
        target_vm_ip = self._get_random_victim_vm_ip()
        if not target_vm_ip:
            self.logger.warning(f"[{ns_name}] No victim VM available to perform an action.")
            return

        # Select a random behavior
        behaviors = ["ssh_fail"]
        chosen_behavior = random.choice(behaviors)

        command_parts: List[str] = []

        self.logger.info(f"[{ns_name}] Selected action '{chosen_behavior}' targeting VM IP: {target_vm_ip}")

        if chosen_behavior == "ssh_fail":
            # Assume the script is in the same directory as the scheduler or has a specific path
            # An accurate absolute or relative path to the script is required
            script_path = "normal_user_simulator/behavior_scripts/ssh_bruteforce_attempt.py"
            # Username and port can be taken from VICTIM_VM_CREDENTIALS or hardcoded for the normal user
            username = "admin" # Or a non-existent user / regular user
            port = 22 # Or the SSH port of target_vm_ip
            wrong_passwords = ["password", "123456", "admin", random.choice(["apple", "banana", "carrot"])]

            command_parts = [
                "python3", script_path,
                target_vm_ip, username, str(port)
            ] + wrong_passwords

        if command_parts:
            self.logger.info(f"[{ns_name}] Preparing to execute: {' '.join(command_parts)}")
            stdout, stderr, rc = execute_local_command_in_ns(
                ns_name, command_parts, timeout_seconds=DEFAULT_COMMAND_TIMEOUT
            )
            if rc == 0:
                self.logger.info(f"[{ns_name}] Action '{chosen_behavior}' succeeded (tool ran OK). STDOUT: {stdout[:100]}...")
            else:
                self.logger.error(f"[{ns_name}] Action '{chosen_behavior}' failed (tool error). RC={rc}. STDERR: {stderr[:100]}...")
        else:
            self.logger.warning(f"[{ns_name}] No command was generated for behavior '{chosen_behavior}'.")


    def _scheduler_loop(self):
        """Main scheduler loop, running in a separate thread."""
        while self.running:
            try:
                if not NORMAL_USER_NAMESPACES or not self.victim_nasim_addresses:
                    self.logger.warning("No normal user namespaces or victim VMs. Pausing.")
                    time.sleep(10) # Wait longer if there is nothing to do
                    continue

                # Select a random normal user namespace to act
                current_ns_name = random.choice(NORMAL_USER_NAMESPACES)
                self.logger.info(f"It is namespace's turn: {current_ns_name}")

                self._choose_and_execute_action(current_ns_name)

                # Wait a random amount of time before performing the next action
                sleep_time = random.uniform(self.action_interval_min, self.action_interval_max)
                self.logger.info(f"Will wait {sleep_time:.2f} seconds for the next action.")

                # Check the self.running flag more frequently during sleep
                # so the thread can be stopped quickly if requested.
                for _ in range(int(sleep_time)): # Check every second
                    if not self.running: break
                    time.sleep(1)
                if not self.running: break

            except Exception as e:
                self.logger.error(f"Error in scheduler loop: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(5) # Wait a bit before retrying if an error occurs

        self.logger.info("Scheduler loop has stopped.")

    def start(self):
        """Start the scheduler in a new thread."""
        if self.running:
            self.logger.warning("Scheduler is already running.")
            return

        self.logger.info("Starting...")
        self.running = True
        # Run _scheduler_loop in a daemon thread so it exits automatically when the main program ends
        self.thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self.thread.start()

    def stop(self):
        """Stop the scheduler."""
        if not self.running:
            self.logger.warning("Scheduler is not running.")
            return

        self.logger.info("Stopping...")
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=self.action_interval_max + 5) # Wait for the thread to finish

        if self.thread and self.thread.is_alive():
            self.logger.warning("Scheduler thread did not stop in time.")
        else:
            self.logger.info("Stopped.")
        self.thread = None


if __name__ == "__main__":
    # Example of how to use NormalUserScheduler
    # Make sure config.simulation_config.py is defined correctly
    # and the network namespaces (e.g. normal_user_1_ns) have been created and configured with IPs (Step 1).

    # Simulate VICTIM_VMS_MAPPING if the config is not available for testing
    if not VICTIM_VMS_MAPPING:
        print("VICTIM_VMS_MAPPING is empty, using a placeholder value for the scheduler test.")
        VICTIM_VMS_MAPPING[(1,0)] = "192.168.122.101" # Placeholder; replace with the real VM IP

    if not NORMAL_USER_NAMESPACES:
        print("NORMAL_USER_NAMESPACES is empty, using a placeholder value for the scheduler test.")
        NORMAL_USER_NAMESPACES.append("normal_user_1_ns")
        # And make sure NORMAL_USER_IPS has a corresponding value as well
        if not NORMAL_USER_IPS: NORMAL_USER_IPS.append("192.168.122.51")


    print("Initializing NormalUserScheduler...")
    scheduler = NormalUserScheduler(action_interval_min_sec=3, action_interval_max_sec=10)
    scheduler.start()

    try:
        # Keep the main program running so the scheduler has time to operate
        # In a real application this would be the orchestrator's main loop
        while True:
            time.sleep(10)
            print("(Main program is still running...)")
    except KeyboardInterrupt:
        print("\nReceived stop signal (Ctrl+C)...")
    finally:
        scheduler.stop()
        print("NormalUserScheduler example finished.")