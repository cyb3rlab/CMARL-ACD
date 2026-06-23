# utils/result_parser.py
from typing import Dict, Any, List, Optional
import xml.etree.ElementTree as ET
import re  # Use regex for some simple parsing cases
import logging

# Logger uses the project's shared configuration
logger = logging.getLogger(__name__)

# Import AccessLevel from the NASim utils module
from realeval_testbed.nasim.envs.utils import AccessLevel

def parse_nmap_service_scan_xml(nmap_xml_output: str, target_ip_scanned: str) -> Dict[str, Any]:
    """
    Parse the XML output from an Nmap service scan (-oX).
    Return a dict with 'host_status' and 'open_ports' (in the form { "port/proto": "service_name_nasim"} ).
    """
    results: Dict[str, Any] = {"open_ports": {}, "host_status": "unknown", "target_ip": target_ip_scanned}
    try:
        root = ET.fromstring(nmap_xml_output)
        # Find the host element by iterating over all hosts instead of using XPath with a predicate
        host_element = None
        for host in root.findall(".//host"):
            addr_element = host.find("address[@addrtype='ipv4']")
            if addr_element is not None and addr_element.get("addr") == target_ip_scanned:
                host_element = host
                break
        if host_element is None: host_element = root.find("host")
        
        if host_element is None:
            if "Nmap done" in nmap_xml_output and "0 hosts up" in nmap_xml_output:
                results["host_status"] = "down"
                logger.debug(
                    "[Parser] Host %s determined to be down from Nmap output",
                    target_ip_scanned,
                )
                return results
            logger.warning(
                "[Parser] No <host> tag found for IP %s in Nmap XML output. Raw output: %s",
                target_ip_scanned,
                nmap_xml_output[:500] + "..." if len(nmap_xml_output) > 500 else nmap_xml_output
            )
            results["error"] = "Invalid Nmap XML or no host data for IP."
            results["raw_output"] = nmap_xml_output
            return results

        status_element = host_element.find("status")
        if status_element is not None:
            results["host_status"] = status_element.get("state", "unknown")

        ports_element = host_element.find("ports")
        if ports_element is not None:
            for port_element in ports_element.findall("port"):
                state_element = port_element.find("state")
                if state_element is not None and state_element.get("state") == "open":
                    portid = port_element.get("portid")
                    protocol = port_element.get("protocol")
                    service_name_nmap = "unknown"
                    service_element = port_element.find("service")
                    if service_element is not None:
                        service_name_nmap = service_element.get("name", "unknown").lower()
                    
                    # ---- Normalize Nmap service names to NASim service names ----
                    # Mapping based on NASim benchmark scenarios (ssh, ftp, http, samba, smtp)
                    nasim_service_name = service_name_nmap.lower()

                    # HTTP and its variants
                    if any(term in nasim_service_name for term in ["http", "www", "https", "http-proxy", "apache"]):
                        nasim_service_name = "http"
                    # SSH and its variants
                    elif any(term in nasim_service_name for term in ["ssh", "openssh"]):
                        nasim_service_name = "ssh"
                    # FTP and its variants
                    elif any(term in nasim_service_name for term in ["ftp", "vsftpd", "proftpd"]):
                        nasim_service_name = "ftp"
                    # SMTP and email services
                    elif any(term in nasim_service_name for term in ["smtp", "mail", "sendmail", "postfix", "exim"]):
                        nasim_service_name = "smtp"
                    # Samba/SMB and Windows file sharing
                    elif any(term in nasim_service_name for term in ["smb", "samba", "microsoft-ds", "netbios-ssn", "cifs"]):
                        nasim_service_name = "samba"
                    # Unrecognized services keep their original name from nmap
                    # This allows compatibility with extended scenarios in the future
                    #-----------------------------------------------------------
                    
                    results["open_ports"][f"{portid}/{protocol}"] = nasim_service_name
        
        logger.debug(
            "[Parser] Nmap Service Scan for %s: Host status: %s, Open ports: %s",
            target_ip_scanned,
            results["host_status"],
            results["open_ports"],
        )
        return results
    except ET.ParseError as e:
        logger.error(
            "[Parser] XML Parse Error for IP %s: %s. Raw output: %s",
            target_ip_scanned, str(e), 
            nmap_xml_output[:500] + "..." if len(nmap_xml_output) > 500 else nmap_xml_output
        )
        return {"open_ports": {}, "host_status": "unknown", "target_ip": target_ip_scanned, "error": "Nmap XML ParseError", "details": str(e), "raw_output": nmap_xml_output}
    except Exception as e:
        logger.error(
            "[Parser] Unknown parsing error for IP %s: %s. Raw output: %s",
            target_ip_scanned, str(e), 
            nmap_xml_output[:500] + "..." if len(nmap_xml_output) > 500 else nmap_xml_output
        )
        return {"open_ports": {}, "host_status": "unknown", "target_ip": target_ip_scanned, "error": "Unknown Nmap Service parsing error", "details": str(e), "raw_output": nmap_xml_output}


def parse_nmap_os_scan_xml(nmap_xml_output: str, target_ip_scanned: str) -> Dict[str, Any]:
    """Parse the XML output from an Nmap OS scan (-oX)."""
    results: Dict[str, Any] = {"os_details": [], "best_nasim_os": "unknown", "host_status": "unknown", "target_ip": target_ip_scanned}
    try:
        root = ET.fromstring(nmap_xml_output)
        # Find the host element by iterating over all hosts instead of using XPath with a predicate
        host_element = None
        for host in root.findall(".//host"):
            addr_element = host.find("address[@addrtype='ipv4']")
            if addr_element is not None and addr_element.get("addr") == target_ip_scanned:
                host_element = host
                break
        if host_element is None: host_element = root.find("host")

        if host_element is None:
            if "Nmap done" in nmap_xml_output and "0 hosts up" in nmap_xml_output:
                results["host_status"] = "down"
                return results
            return {"error": "Invalid Nmap XML or no host data for OS scan.", "raw_output": nmap_xml_output}

        status_element = host_element.find("status")
        if status_element is not None:
            results["host_status"] = status_element.get("state", "unknown")

        os_element = host_element.find("os")
        if os_element is not None:
            for osclass_element in os_element.findall(".//osclass"): # Find all osclass elements to get the family
                vendor = osclass_element.get("vendor", "").lower()
                os_family = osclass_element.get("osfamily", "").lower()
                accuracy = osclass_element.get("accuracy", "0")
                # Logic to normalize the OS family to a NASim OS
                nasim_os_candidate = "unknown"
                if "linux" in os_family: nasim_os_candidate = "linux"
                elif "windows" in os_family: nasim_os_candidate = "windows"
                # Add other OSes if present in NASim (e.g., 'macos', 'freebsd')
                
                results["os_details"].append({
                    "vendor": vendor, "family": os_family, 
                    "accuracy": int(accuracy), "nasim_candidate": nasim_os_candidate
                })
            
            if results["os_details"]:
                # Sort by accuracy in descending order
                sorted_os_details = sorted(results["os_details"], key=lambda x: x["accuracy"], reverse=True)
                # Take the highest-accuracy OS family that maps to a NASim OS
                for detail in sorted_os_details:
                    if detail["nasim_candidate"] != "unknown":
                        results["best_nasim_os"] = detail["nasim_candidate"]
                        break
        logger.debug(
            "[Parser] Nmap OS Scan for %s: Host status: %s, Best NASim OS: %s, Details: %s",
            target_ip_scanned,
            results["host_status"],
            results["best_nasim_os"],
            results["os_details"],
        )
        return results
    except ET.ParseError as e:
        return {"error": "Nmap OS XML ParseError", "details": str(e), "raw_output": nmap_xml_output}
    except Exception as e:
        return {"error": "Unknown Nmap OS parsing error", "details": str(e), "raw_output": nmap_xml_output}


def parse_nmap_subnet_scan_xml(nmap_xml_output: str, scanned_subnet_range: str) -> Dict[str, Any]:
    """
    Parse the XML output from an Nmap subnet scan (ping scan -sn -oX).
    Return a dict with 'discovered_hosts' (list of IPs detected as "up").
    """
    results: Dict[str, Any] = {"discovered_ips": [], "scanned_range": scanned_subnet_range}
    try:
        root = ET.fromstring(nmap_xml_output)
        for host_element in root.findall("host"):
            status_element = host_element.find("status")
            if status_element is not None and status_element.get("state") == "up":
                address_element = host_element.find("address[@addrtype='ipv4']")
                if address_element is not None:
                    results["discovered_ips"].append(address_element.get("addr"))
        logger.debug(
            "[Parser] Nmap Subnet Scan for range %s: Discovered IPs: %s",
            scanned_subnet_range,
            results["discovered_ips"],
        )
        return results
    except ET.ParseError as e:
        return {"error": "Nmap Subnet XML ParseError", "details": str(e), "raw_output": nmap_xml_output}
    except Exception as e:
        return {"error": "Unknown Nmap Subnet parsing error", "details": str(e), "raw_output": nmap_xml_output}


def parse_exploit_output(tool_output: str, exploit_name: str) -> Dict[str, Any]:
    """
    Parse the output from an exploit (e.g., Metasploit).
    """
    results: Dict[str, Any] = {"exploit_successful": False, "access_gained": AccessLevel.NONE, "session_opened": False}
    # Heavily dependent on the specific output of each exploit/Metasploit module.
    # For example: search for common indicators
    output_lower = tool_output.lower()

    if "session" in output_lower and "opened" in output_lower:
        results["exploit_successful"] = True
        results["session_opened"] = True
        # Try to determine the privilege level (very heuristic)
        if re.search(r"uid=0|euid=0|root shell|system shell|administrator privileges", output_lower):
            results["access_gained"] = AccessLevel.ROOT
        elif re.search(r"user shell|shell as user|low integrity", output_lower): # Needs more specific keywords
            results["access_gained"] = AccessLevel.USER
        else: # Default to user if there is a session but the privilege level is unclear
            results["access_gained"] = AccessLevel.USER

    elif "exploit completed, but no session was created" in output_lower:
        results["exploit_successful"] = False # Treat as failure if there is no session
    elif "exploit failed" in output_lower or "exploit likely failed" in output_lower:
        results["exploit_successful"] = False
    
    logger.debug(
        "[Parser] Exploit parse '%s': success=%s, access=%s",
        exploit_name,
        results["exploit_successful"],
        results["access_gained"].name if isinstance(results["access_gained"], AccessLevel) else results["access_gained"],
    )
    return results

# --- Parsing functions for the Defender ---
def parse_iptables_block_result(command_stdout: str, command_stderr: str, return_code: int) -> Dict[str, Any]:
    """Parse the result of an iptables command."""
    # The iptables -I command usually produces no output on success. Errors go to stderr.
    if return_code == 0 and not command_stderr:
        return {"success": True, "message": "The iptables rule appears to have been added successfully."}
    else:
        return {"success": False, "message": f"Error executing iptables. RC={return_code}", "stderr": command_stderr}

def parse_remote_script_execution_result(
    script_name: str,
    ssh_stdout: str,
    ssh_stderr: str,
    ssh_exit_status: Optional[int],
) -> Dict[str, Any]:
    """Parse the result of a generic SSH script execution."""

    success = False

    if ssh_exit_status == 0:
        success = True
    else:
        # Some scripts may not print an exit code or the exit code may be lost.
        # Try to infer success based on stdout content for known success patterns.
        lowered = ssh_stdout.lower()
        if (
            "deployed decoy service" in lowered
            or "already running. skipping deployment" in lowered
            or "all decoy containers removed" in lowered
        ):
            success = True

    if success:
        return {
            "success": True,
            "message": f"Script '{script_name}' executed successfully.",
            "stdout": ssh_stdout,
        }

    return {
        "success": False,
        "message": f"Script '{script_name}' execution failed. Exit: {ssh_exit_status}",
        "stderr": ssh_stderr,
        "stdout": ssh_stdout,
    }
