# tool_executors/defender_tool_executor.py
from typing import Tuple, Dict, Any, Optional, List
import shlex

# Import from NASim files and utils, config
from realeval_testbed.nasim.envs.action import IPBlock, DecoyServices, ToogleServices, ToggleMonitoring, Action
from realeval_testbed.nasim.envs.environment import IPMappingInfo
from utils.command_executor import (
    execute_local_command,
    execute_console_command_on_vm,
    ensure_remote_file_console,
    _sudo_command,
)
from utils.result_parser import parse_iptables_block_result, parse_remote_script_execution_result
from config.simulation_config import KVM_BRIDGE_INTERFACE, REMOTE_SCRIPTS_PATH
from utils.component_logger import ComponentLogger
import logging

logger = logging.getLogger(__name__)

class DefenderToolExecutor:
    def __init__(self,
                 # No need for defender_sim_instance if ip_mapping is passed into execute_ip_block
                 victim_vms_mapping: Dict[Tuple[int, int], str], # Still needed to map target NASim -> IP
                 victim_vms_credentials: Dict[Tuple[int, int], Dict[str, Any]],
                 defender_config: Optional[Dict[str, Any]] = None):
        self.victim_vms_mapping = victim_vms_mapping
        self.victim_vms_credentials = victim_vms_credentials
        self.config = defender_config if defender_config is not None else {}
        self.logger = ComponentLogger.get_defender_logger()
        self.logger.info("Initialized.")
        # self._ensure_scripts_on_vms()

    def _ensure_scripts_on_vms(self) -> None:
        """Copy required scripts to each victim VM if missing."""
        from pathlib import Path

        scripts_dir = Path(__file__).resolve().parents[1] / "security_scripts"
        deploy_local = scripts_dir / "deploy_decoy.sh"
        cleanup_local = scripts_dir / "cleanup_decoys.sh"

        for nasim_addr, ip in self.victim_vms_mapping.items():
            creds = self.victim_vms_credentials.get(nasim_addr, {})
            user = creds.get("user")
            if not user:
                continue
            result = ensure_remote_file_console(
                nasim_addr,
                user,
                str(deploy_local),
                f"{REMOTE_SCRIPTS_PATH}/deploy_decoy.sh",
                password=creds.get("pass"),
                timeout_seconds=120,
                logger=self.logger,
            )
            self.logger.info(f"Ensure deploy_decoy.sh on {ip}: {'OK' if result else 'FAIL'}")
            result = ensure_remote_file_console(
                nasim_addr,
                user,
                str(cleanup_local),
                f"{REMOTE_SCRIPTS_PATH}/cleanup_decoys.sh",
                password=creds.get("pass"),
                timeout_seconds=120,
                logger=self.logger,
            )
            self.logger.info(f"Ensure cleanup_decoys.sh on {ip}: {'OK' if result else 'FAIL'}")

    def _get_real_ip_and_creds(self, nasim_target: Tuple[int, int]) \
            -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        real_ip = self.victim_vms_mapping.get(nasim_target)
        creds = self.victim_vms_credentials.get(nasim_target)
        if not real_ip:
            self.logger.warning(f"Real IP not found for NASim target {nasim_target}")
        if not creds:
            self.logger.warning(f"Credentials not found for NASim target {nasim_target}")
        return real_ip, creds

    def execute_ip_block(self,
                         target_ip_alias: str,
                         current_ip_mapping: Dict[str, IPMappingInfo]
                         ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Execute the IPBlock action using the iptables command.
        Returns: (tool_os_success, message, results_dict_including_parsed_data)
        results_dict["parsed_data"] will contain:
            "actual_ip_blocked", "role_of_blocked_ip", "iptables_success", "iptables_message"
        """
        self.logger.info(f"Executing IPBlock for alias: {target_ip_alias}")
        actual_ip_to_block: Optional[str] = None
        role_of_blocked_ip: Optional[str] = None
        parsed_data: Dict[str, Any] = {
            "actual_ip_blocked": None,
            "role_of_blocked_ip": None,
            "iptables_success": False,
            "iptables_message": "Alias not found or has no IP."
        }

        ip_info = current_ip_mapping.get(target_ip_alias)
        if ip_info and ip_info.get("ip"):
            actual_ip_to_block = ip_info["ip"]
            role_of_blocked_ip = ip_info.get("role")
            parsed_data["actual_ip_blocked"] = actual_ip_to_block
            parsed_data["role_of_blocked_ip"] = role_of_blocked_ip

            iptables_cmd_parts = ["sudo", "iptables", "-I", "FORWARD", "1", "-i", KVM_BRIDGE_INTERFACE, "-s", actual_ip_to_block, "-j", "DROP"]
            logger.debug(f"  iptables command: {' '.join(iptables_cmd_parts)}")
            stdout, stderr, tool_rc = execute_local_command(iptables_cmd_parts, logger=self.logger)
            iptables_parser_result = parse_iptables_block_result(stdout, stderr, tool_rc)
            
            parsed_data["iptables_success"] = iptables_parser_result.get("success", False)
            parsed_data["iptables_message"] = iptables_parser_result.get("message", stderr)
            
            tool_os_success = (tool_rc == 0)  # iptables command ran successfully at the OS level
            message = f"IPBlock for {actual_ip_to_block} (alias {target_ip_alias}): {parsed_data['iptables_message']}"
            self.logger.info(message)
            self.logger.debug(f"stdout: {stdout}")
            self.logger.debug(f"stderr: {stderr} (rc={tool_rc})")
            return tool_os_success, message, {"stdout": stdout, "stderr": stderr, "return_code": tool_rc, "parsed_data": parsed_data}
        else:
            self.logger.warning(f"Cannot block alias '{target_ip_alias}', IP not found in mapping.")
            # Tool could not run because there was no IP, but this is not an OS error of the iptables tool
            return False, parsed_data["iptables_message"], {"parsed_data": parsed_data, "return_code": -1}


    def _execute_on_vm_action(self,
                             action: Action, # DecoyServices, ToogleServices, ToggleMonitoring
                             script_name_template: str # e.g.: "deploy_decoy.sh {}" or "toggle_service.sh {}"
                            ) -> Tuple[bool, str, Dict[str, Any]]:
        if not isinstance(action.target, tuple):
            msg = f"Target for {action.name} must be a tuple, got {action.target}" # type: ignore
            self.logger.warning(msg)
            return False, msg, {"parsed_data": {"error": msg}}

        real_target_ip, ssh_creds = self._get_real_ip_and_creds(action.target)
        if not (real_target_ip and ssh_creds and ssh_creds.get("user")):
            msg = f"Missing IP/Credentials for {action.name} on {action.target}." # type: ignore
            self.logger.warning(msg)
            return False, msg, {"parsed_data": {"error": msg}}

        ssh_cmd_str_arg = ""
        if isinstance(action, DecoyServices):
            svc = getattr(action, "service_type", None)
            if not svc:
                self.logger.warning(
                    "DecoyServices action missing service_type, defaulting to 'http'"
                )
                svc = "http"
            ssh_cmd_str_arg = svc
        elif isinstance(action, ToogleServices):
            if action.service_name:
                ssh_cmd_str_arg = action.service_name
            else:
                msg = f"{action.name} requires service_name."  # type: ignore
                self.logger.warning(msg)
                return False, msg, {"parsed_data": {"error": msg}}
        # ToggleMonitoring does not need an arg

        # Use shlex.quote to keep the parameter safe
        script_arg = shlex.quote(ssh_cmd_str_arg) if ssh_cmd_str_arg else ""
        # Build the command safely to avoid sending an empty parameter
        remote_script = f"{REMOTE_SCRIPTS_PATH}/{script_name_template.split()[0]}"
        if script_arg:
            remote_script += f" {script_arg}"
        if isinstance(action, ToggleMonitoring):
            remote_script = f"{REMOTE_SCRIPTS_PATH}/toggle_host_monitoring.sh"
        ssh_cmd_str = _sudo_command(remote_script, ssh_creds.get("pass"))


        self.logger.info(f"Console {action.name} to {action.target}: {ssh_cmd_str}")  # type: ignore
        stdout, stderr, exit_status = execute_console_command_on_vm(
            action.target,
            ssh_cmd_str,
            ssh_creds["user"],
            ssh_creds.get("pass"),
            logger=self.logger,
        )
        parsed_script_result = parse_remote_script_execution_result(action.name, stdout, stderr, exit_status)  # type: ignore
        tool_os_success = parsed_script_result.get("success", False)
        message = parsed_script_result.get("message", f"Error executing {action.name}")  # type: ignore

        self.logger.info(message)
        self.logger.debug(f"stdout: {stdout}")
        self.logger.debug(f"stderr: {stderr} (exit={exit_status})")

        return tool_os_success, message, {"stdout": stdout, "stderr": stderr, "exit_status": exit_status, "parsed_data": parsed_script_result}

    def execute_decoy_services_on_vm(self, action: DecoyServices) -> Tuple[bool, str, Dict[str, Any]]:
        return self._execute_on_vm_action(action, "deploy_decoy.sh {}")

    def check_decoy_services_running_on_ip(self, target_ip: str) -> Dict[str, Any]:
        """
        Check the status of decoy services running on the target IP

        Args:
            target_ip: IP address of the target to check

        Returns:
            Dict containing information about the decoy service status:
            {
                "success": bool,
                "running_services": List[str],  # list of running services
                "containers": List[str],        # list of containers
                "error": str (if there is an error)
            }
        """
        # Find the nasim_addr corresponding to target_ip
        target_nasim_addr = None
        for nasim_addr, ip in self.victim_vms_mapping.items():
            if ip == target_ip:
                target_nasim_addr = nasim_addr
                break
        
        if not target_nasim_addr:
            return {
                "success": False,
                "running_services": [],
                "containers": [],
                "error": f"nasim_addr not found for IP {target_ip}"
            }

        # Get credentials for the target
        real_ip, ssh_creds = self._get_real_ip_and_creds(target_nasim_addr)
        if not (real_ip and ssh_creds and ssh_creds.get("user")):
            return {
                "success": False,
                "running_services": [],
                "containers": [],
                "error": f"Missing IP/Credentials for target {target_nasim_addr}"
            }

        # Command to check the running decoy containers
        check_cmd = "docker ps --format '{{.Names}}' | grep '^decoy_'"
        ssh_cmd_str = _sudo_command(check_cmd, ssh_creds.get("pass"))
        
        try:
            self.logger.info(f"Checking decoy status on {target_ip}: {ssh_cmd_str}")
            stdout, stderr, exit_status = execute_console_command_on_vm(
                target_nasim_addr,
                ssh_cmd_str,
                ssh_creds["user"],
                ssh_creds.get("pass"),
                logger=self.logger,
            )
            
            running_services = []
            containers = []
            
            if exit_status == 0 and stdout:
                # Parse output to get the list of containers
                for line in stdout.strip().split('\n'):
                    line = line.strip()
                    if line and line.startswith('decoy_'):
                        containers.append(line)
                        # Extract service type from container name (e.g.: decoy_ssh -> ssh)
                        service_type = line.replace('decoy_', '')
                        running_services.append(service_type)
            
            self.logger.info(f"Decoy check result for {target_ip}: containers={containers}, services={running_services}")
            
            return {
                "success": True,
                "running_services": running_services,
                "containers": containers,
                "stdout": stdout,
                "stderr": stderr,
                "exit_status": exit_status
            }
            
        except Exception as e:
            error_msg = f"Error while checking decoy status on {target_ip}: {str(e)}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "running_services": [],
                "containers": [],
                "error": error_msg
            }

    def cleanup_decoy_containers(self) -> None:
        """Remove any decoy containers from all victim VMs."""
        import traceback
        import inspect
        
        # Log caller information to debug who called cleanup
        stack = inspect.stack()
        caller_info = f"Called from: {stack[1].filename}:{stack[1].lineno} in {stack[1].function}()"
        if len(stack) > 2:
            caller_info += f" -> {stack[2].filename}:{stack[2].lineno} in {stack[2].function}()"
        
        self.logger.info(f"🧹 [DefenderToolExecutor] Starting cleanup of decoy containers...")
        self.logger.info(f"📍 [DefenderToolExecutor] {caller_info}")
        
        for nasim_addr, ip in self.victim_vms_mapping.items():
            creds = self.victim_vms_credentials.get(nasim_addr, {})
            user = creds.get("user")
            if not user:
                continue
            cmd = _sudo_command(f"{REMOTE_SCRIPTS_PATH}/cleanup_decoys.sh", creds.get("pass"))
            stdout, stderr, rc = execute_console_command_on_vm(
                nasim_addr,
                cmd,
                user,
                creds.get("pass"),
                logger=self.logger,
            )
            self.logger.info(f"Cleanup decoys on {ip} exit {rc}")
            if stdout:
                self.logger.debug(f"stdout: {stdout}")
            if stderr:
                self.logger.debug(f"stderr: {stderr}")
        
        self.logger.info("✅ [DefenderToolExecutor] Completed cleanup of decoy containers.")
