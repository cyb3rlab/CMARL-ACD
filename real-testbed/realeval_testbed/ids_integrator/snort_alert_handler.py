# ids_integrator/snort_alert_handler.py
import time
import re
from typing import Dict, List, Optional, Tuple, Any, Callable

# Import component logger
from utils.component_logger import ComponentLogger

# Imports from the NASim and config modules
from realeval_testbed.nasim.envs.environment import IDSAlertDict # TypedDict definition
from config.simulation_config import VICTIM_VMS_MAPPING, ATTACKER_NAMESPACE #
# Assume you have IP definitions for the normal user namespaces in config
# For example: from config.simulation_config import NORMAL_USER_IPS_RANGES_OR_LIST
# NORMAL_USER_IPS_RANGES_OR_LIST = {"normal_user_1_ns": "192.168.122.51", ...}
# Or you need another way to determine the normal user's IP
from config.simulation_config import ATTACKER_IPS # Assumed to be a list of attacker IPs
from config.simulation_config import NORMAL_USER_IPS # Assumed to be a list of normal user IPs

# Type definition for the alert-processing callback function
AlertCallback = Callable[[IDSAlertDict], None]

SNORT_ALERT_LOG_PATH = "/var/log/snort/snort.alert.fast" # Adjust to the actual alert file path

class SnortAlertHandler:
    def __init__(self, alert_callback: AlertCallback,
                 victim_ips_to_nasim_map: Dict[str, Tuple[int, int]],
                 attacker_ips: List[str],
                 normal_user_ips: List[str]):
        """
        Initialize the Snort alert handler.
        alert_callback: Function that will be called when a valid IDSAlertDict is produced.
        victim_ips_to_nasim_map: Dict mapping the real IP of a victim VM to a NASim address.
        attacker_ips: List of source IPs of attacker_ns.
        normal_user_ips: List of source IPs of normal_user_X_ns.
        """
        self.alert_callback = alert_callback
        self.victim_ips_to_nasim_map = victim_ips_to_nasim_map
        self.attacker_ips = attacker_ips
        self.normal_user_ips = normal_user_ips
        self.logger = ComponentLogger.get_ids_logger()
        self.last_processed_timestamp: Optional[float] = None # To avoid reprocessing old alerts (when reading a file)
        self.logger.info("Initialized.")
        self.logger.info(f"Monitoring Snort log: {SNORT_ALERT_LOG_PATH}")
        self.logger.info(f"Victim IP Map: {self.victim_ips_to_nasim_map}")
        self.logger.info(f"Attacker IPs: {self.attacker_ips}")
        self.logger.info(f"Normal User IPs: {self.normal_user_ips}")


    def _parse_fast_alert_line(self, line: str) -> Optional[Dict[str, Any]]:
        """
        Parse a single line from Snort's alert.fast log file.
        Sample alert.fast format:
        MM/DD-HH:MM:SS. iniziale [**] [GID:SID:Rev] Alert message [**] [Classification: X] [Priority: Y] {Proto} SRC_IP:SRC_PORT -> DST_IP:DST_PORT
        Example: 05/28-14:30:01.123456  [**] [1:2010934:5] ET POLICY PE EXE or DLL Windows file download HTTP [**] [Classification: Potentially Bad Traffic] [Priority: 2] {TCP} 192.168.122.50:54321 -> 192.168.122.101:80
        """
        line = line.strip()
        if not line:
            return None

        # Regex to extract the basic information.
        # Consider using the ([GID:SID:Rev]) and {Proto} fields as anchors.
        match = re.match(
            r"^(?P<timestamp>\d{2}/\d{2}-\d{2}:\d{2}:\d{2}\.\d{6})\s+" # Timestamp
            r".*?\[\*\*\]\s+\[(?P<rule_id>\d+:\d+:\d+)\]\s+"           # GID:SID:Rev
            r"(?P<message>.*?)\s+\[\*\*\]\s+"                         # Message
            r"(?:\[Classification:\s*(?P<classification_text>.*?)\]\s+)?" # Classification (optional)
            r"(?:\[Priority:\s*(?P<priority>\d+)\]\s+)?"               # Priority (optional)
            r"\{(?P<protocol>\w+)\}\s+"                               # Protocol (TCP, UDP, ICMP)
            r"(?P<src_ip>[\d\.]+)(?::(?P<src_port>\d+))?\s*->\s*"      # Source IP and optional Port
            r"(?P<dst_ip>[\d\.]+)(?::(?P<dst_port>\d+))?$",            # Dest IP and optional Port
            line
        )

        if match:
            alert_data = match.groupdict()
            # Convert port to int if present
            if alert_data.get("src_port"): alert_data["src_port"] = int(alert_data["src_port"])
            if alert_data.get("dst_port"): alert_data["dst_port"] = int(alert_data["dst_port"])
            return alert_data
        else:
            # print(f"[SnortAlertHandler] Could not parse alert line: {line}")
            return None

    def _determine_source_role_and_classification(self, src_ip: str) -> Tuple[str, str]:
        """Determine the role of the source IP and classify the alert."""
        if src_ip in self.attacker_ips:
            return "attacker", "Confirmed Malicious (Attacker)"
        elif src_ip in self.normal_user_ips:
            return "normal_user", "Potential False Positive (Normal User)"
        else:
            # Source IP not in the known lists: another attacker, an undefined normal
            # user, or external traffic.
            return "unknown_external", "Suspicious (Unknown Source)"

    def _map_port_to_service_name(self, port: Optional[int], protocol: Optional[str]) -> Optional[str]:
        """Map port and protocol to a standard NASim service name."""
        if port is None or protocol is None:
            return None

        protocol = protocol.lower()
        # This is an example; you need a more complete mapping table
        if protocol == "tcp":
            if port == 80 or port == 8080: return "http"
            if port == 443: return "https" # NASim may only have "http"
            if port == 22: return "ssh"
            if port == 21 or port == 20: return "ftp"
            if port == 23: return "telnet"
            if port == 25 or port == 587: return "smtp"
            if port == 53: return "dns"
            if port == 139 or port == 445: return "smb"
            if port == 111 or port == 135: return "rpc" # Portmapper/MS RPC
            # ... add other ports
        elif protocol == "udp":
            if port == 53: return "dns"
            if port == 161: return "snmp"
            # ...
        return f"{protocol}_port_{port}" # Return a generic form if no mapping is found

    def process_snort_alert(self, raw_alert_data: Dict[str, Any]) -> Optional[IDSAlertDict]:
        """
        Process alert data parsed from Snort and build an IDSAlertDict.
        """
        src_ip = raw_alert_data.get("src_ip")
        dst_ip = raw_alert_data.get("dst_ip") # IP of the victim VM

        if not src_ip or not dst_ip:
            return None

        # 1. Determine the role of the source IP and classify the alert
        source_role, ids_classification = self._determine_source_role_and_classification(src_ip)

        # 2. Map the destination IP (victim VM) to a NASim address (subnet, host_id)
        target_nasim_addr: Optional[Tuple[int, int]] = self.victim_ips_to_nasim_map.get(dst_ip)
        if not target_nasim_addr:
            # If the destination IP is not a known victim VM, it can be skipped or handled differently
            self.logger.warning(f"Destination IP {dst_ip} is not in the victim VM mapping. Skipping alert.")
            return None

        # 3. Determine the service involved
        service_involved = self._map_port_to_service_name(
            raw_alert_data.get("dst_port"),
            raw_alert_data.get("protocol")
        )

        # 4. Build the IDSAlertDict
        # 'assigned_to_ip' will be filled in by NASimEnv.process_real_ids_alert() when it assigns to a slot (IP1-IP5)
        alert_dict: IDSAlertDict = {
            "alert_type": f"SNORT:{raw_alert_data.get('rule_id', 'UNKNOWN_RULE')}",
            "target": target_nasim_addr,
            "action_details": raw_alert_data.get("message", "No Snort message."),
            "original_action_type": "network_traffic_alert", # Or try to infer from the rule message
            "classification": ids_classification,
            "service_involved": service_involved,
            "source_ip": src_ip,
            "role": source_role,
            "assigned_to_ip": None # Will be filled in by NASimEnv
        }
        return alert_dict

    def monitor_log_file(self, log_file_path: str = SNORT_ALERT_LOG_PATH):
        """
        Monitor Snort's log file (e.g., alert.fast) to detect new alerts.
        This is a simple implementation (tailing the file).
        In practice, more sophisticated mechanisms such as UDS or Barnyard2 + DB can be used.
        """
        self.logger.info(f"Starting to monitor log file: {log_file_path}")
        try:
            with open(log_file_path, 'r') as f:
                # Move to the end of the file to read only new lines
                f.seek(0, 2)
                while True: # Infinite loop to monitor the file
                    line = f.readline()
                    if not line: # No new line
                        time.sleep(0.5) # Wait a moment and try again
                        continue

                    self.logger.info(f"New line from log: {line.strip()}")
                    parsed_line = self._parse_fast_alert_line(line)
                    if parsed_line:
                        final_alert_dict = self.process_snort_alert(parsed_line)
                        if final_alert_dict:
                            self.logger.info(f"Processed into IDSAlertDict: {final_alert_dict}")
                            # Call the callback to send the alert to DefenderKVMEnv
                            self.alert_callback(final_alert_dict)
        except FileNotFoundError:
            self.logger.error(f"Snort log file not found at: {log_file_path}")
        except KeyboardInterrupt:
            self.logger.info("Stopped monitoring the log.")
        except Exception as e:
            self.logger.error(f"Error while monitoring the log: {e}")

# --- Logic to run SnortAlertHandler (example) ---
def example_alert_processor_callback(alert: IDSAlertDict):
    """Example callback function to receive an IDSAlertDict."""
    logger = ComponentLogger.get_ids_logger()
    logger.info(f"Received Alert: {alert}")
    # In a real system, this function would call defender_kvm_env.process_real_ids_alert(alert)
    # For example:
    # if defender_environment_instance:
    #     defender_environment_instance.process_real_ids_alert(alert)

if __name__ == "__main__":
    # --- Prepare the configuration for the example ---
    # 1. Build the victim VM IP -> NASim address mapping
    # VICTIM_VMS_MAPPING from config.py is (subnet,host) -> ip
    # We need to invert it for the handler: ip -> (subnet,host)
    current_victim_ips_to_nasim_map = {ip: nasim_addr for nasim_addr, ip in VICTIM_VMS_MAPPING.items()}

    # 2. Get the list of Attacker and Normal User IPs (from config.py)
    # Assume ATTACKER_IPS and NORMAL_USER_IPS are already defined in config/simulation_config.py
    # For example:
    # ATTACKER_IPS = ["192.168.122.50"] # IP of attacker_ns
    # NORMAL_USER_IPS = ["192.168.122.51", "192.168.122.52"] # IPs of normal_user_X_ns

    # Initialize the handler
    handler = SnortAlertHandler(
        alert_callback=example_alert_processor_callback,
        victim_ips_to_nasim_map=current_victim_ips_to_nasim_map,
        attacker_ips=ATTACKER_IPS,
        normal_user_ips=NORMAL_USER_IPS
    )

    # Start monitoring the log file (this is a blocking loop)
    # In a real application, you would run it in a separate thread or process.
    logger = ComponentLogger.get_ids_logger()
    logger.info("Running the SnortAlertHandler example. Press Ctrl+C to stop.")
    logger.info(f"Make sure Snort is running and writing logs to: {SNORT_ALERT_LOG_PATH}")
    logger.info("You can try generating traffic so Snort produces alerts, e.g., nmap from attacker_ns to a victim VM.")
    # For testing, you can manually write an alert line into the SNORT_ALERT_LOG_PATH file
    # Example alert.fast lines:
    # 05/28-15:00:00.123456  [**] [1:1000001:1] Test Attacker Alert [**] {TCP} 192.168.122.50:12345 -> 192.168.122.101:80
    # 05/28-15:01:00.123456  [**] [1:1000002:1] Test Normal User Alert [**] {UDP} 192.168.122.51:54321 -> 192.168.122.102:53

    handler.monitor_log_file()