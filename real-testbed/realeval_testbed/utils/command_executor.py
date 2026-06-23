# utils/command_executor.py
import subprocess
import paramiko
import pexpect
import shlex  # Helps split command strings safely
import os
import re
import logging
import base64
from typing import Tuple, Optional, List

# Define a data type for command results for easier management
CommandResult = Tuple[str, str, int] # stdout, stderr, return_code
SSHCommandResult = Tuple[str, str, Optional[int]] # stdout, stderr, exit_status (may be None)

DEFAULT_TIMEOUT = 60 # Seconds

def _sudo_command(cmd: str, password: Optional[str]) -> str:
    """Return a command string wrapped with sudo. If *password* is provided,
    it will be echoed and piped to sudo with the ``-S`` flag so that
    non-interactive sudo works even when a password is required."""
    if password:
        # Using -n with -S ensures sudo fails fast if authentication fails
        # -p '' suppresses the password prompt from appearing on stderr
        quoted_pw = shlex.quote(password)
        return f"echo {quoted_pw} | sudo -S -p '' {cmd}"
    else:
        # -n prevents sudo from prompting for a password in case it is required
        return f"sudo -n {cmd}"

def execute_local_command(command_parts: List[str],
                          timeout_seconds: int = DEFAULT_TIMEOUT,
                          logger: Optional[logging.Logger] = None) -> CommandResult:
    """
    Execute a local command on the host machine.
    The command is passed as a list of parts.
    Returns (stdout, stderr, return_code).
    """
    command_display = ' '.join(command_parts)  # For logging
    msg = f"[CommandExecutor] Executing local: {command_display}"
    if logger:
        logger.info(msg)
    print(msg)
    try:
        process = subprocess.run(
            command_parts, # Command as a list of arguments
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False
        )
        return process.stdout.strip(), process.stderr.strip(), process.returncode
    except subprocess.TimeoutExpired:
        msg = f"[CommandExecutor] Command '{command_display}' timed out after {timeout_seconds} seconds."
        if logger:
            logger.error(msg)
        print(msg)
        return "", f"Timeout after {timeout_seconds}s", -100 # Custom error code for timeout
    except FileNotFoundError:
        msg = f"[CommandExecutor] Command not found: {command_parts[0]}"
        if logger:
            logger.error(msg)
        print(msg)
        return "", f"Command not found: {command_parts[0]}", -101
    except Exception as e:
        msg = f"[CommandExecutor] Error executing '{command_display}': {e}"
        if logger:
            logger.error(msg)
        print(msg)
        return "", str(e), -102

def execute_local_command_in_ns(namespace_name: str,
                                command_parts_in_ns: List[str],
                                timeout_seconds: int = DEFAULT_TIMEOUT,
                                logger: Optional[logging.Logger] = None) -> CommandResult:
    """
    Execute a command inside a specific network namespace.
    The command is passed as a list of parts.
    NOTE: The 'ip netns exec' command usually requires sudo privileges.
    Returns (stdout, stderr, return_code).
    """
    # Prepare environment without proxy settings
    env = os.environ.copy()
    # Remove proxy settings so commands inside the namespace do not use a proxy
    for proxy_var in ['http_proxy', 'https_proxy', 'ftp_proxy',
                      'HTTP_PROXY', 'HTTPS_PROXY', 'FTP_PROXY']:
        env.pop(proxy_var, None)

    # Build the full command with sudo and ip netns exec
    # Example: ["sudo", "ip", "netns", "exec", "attacker_ns", "nmap", "-F", "192.168.122.101"]
    full_command_parts = ["sudo", "ip", "netns", "exec", namespace_name] + command_parts_in_ns

    command_display_in_ns = ' '.join(command_parts_in_ns)  # For logging the original command in the ns
    msg = f"[CommandExecutor] Executing in NS '{namespace_name}': {command_display_in_ns}"
    if logger:
        logger.info(msg)
    print(msg)
    
    try:
        process = subprocess.run(
            full_command_parts,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            env=env  # Pass modified environment without proxy
        )
        return process.stdout.strip(), process.stderr.strip(), process.returncode
    except subprocess.TimeoutExpired:
        msg = f"[CommandExecutor] NS command '{command_display_in_ns}' timed out after {timeout_seconds} seconds."
        if logger:
            logger.error(msg)
        print(msg)
        return "", f"Timeout after {timeout_seconds}s for NS command", -100
    except FileNotFoundError: # May occur if 'sudo' or 'ip' is not found, or the command inside the ns
        msg = f"[CommandExecutor] Command not found (could be sudo, ip, or the command inside the NS): {' '.join(full_command_parts)}"
        if logger:
            logger.error(msg)
        print(msg)
        return "", f"Command not found in NS execution: {' '.join(full_command_parts)}", -101
    except Exception as e:
        msg = f"[CommandExecutor] Error executing NS command '{command_display_in_ns}': {e}"
        if logger:
            logger.error(msg)
        print(msg)
        return "", str(e), -102

def execute_ssh_command_on_vm(vm_ip: str,
                              username: str,
                              command_string: str,  # The SSH command stays a string because paramiko's exec_command takes a string
                              password: Optional[str] = None,
                              key_filename: Optional[str] = None,
                              timeout_seconds: int = DEFAULT_TIMEOUT,
                              logger: Optional[logging.Logger] = None) -> SSHCommandResult:
    """
    Execute a command on the victim VM via SSH.
    Prefers key-based authentication if key_filename is provided.
    Returns (stdout, stderr, exit_status).
    """
    msg = f"[CommandExecutor] SSH to {vm_ip} with user '{username}', command: {command_string}"
    if logger:
        logger.info(msg)
    print(msg)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        connect_timeout = timeout_seconds # Use the same timeout for connect and exec
        if key_filename:
            client.connect(vm_ip, username=username, key_filename=key_filename, timeout=connect_timeout)
        elif password:
            client.connect(vm_ip, username=username, password=password, timeout=connect_timeout)
        else:
            # If there is no key and no password, try connecting without a password (e.g. agent already configured)
            # Or you can treat this as an error if a password/key is required
            tmp_msg = f"[CommandExecutor] Trying SSH to {vm_ip} without a password or key file."
            if logger:
                logger.info(tmp_msg)
            print(tmp_msg)
            client.connect(vm_ip, username=username, password=None, allow_agent=True, look_for_keys=True, timeout=connect_timeout)
            # On failure this will raise AuthenticationException

        stdin, stdout, stderr = client.exec_command(command_string, timeout=timeout_seconds)
        stdout_data = stdout.read().decode(errors='ignore').strip() # errors='ignore' to handle invalid characters
        stderr_data = stderr.read().decode(errors='ignore').strip()
        exit_status = stdout.channel.recv_exit_status()
        return stdout_data, stderr_data, exit_status
    except paramiko.AuthenticationException:
        msg = f"SSH authentication error to {vm_ip} with user '{username}'."
        if logger:
            logger.error(f"[CommandExecutor] {msg}")
        print(f"[CommandExecutor] {msg}")
        return "", msg, None
    except paramiko.SSHException as ssh_ex:
        msg = f"SSH error to {vm_ip}: {ssh_ex}"
        if logger:
            logger.error(f"[CommandExecutor] {msg}")
        print(f"[CommandExecutor] {msg}")
        return "", msg, None
    except TimeoutError: # exec_command or connect may raise TimeoutError
        msg = f"Timeout ({timeout_seconds}s) while connecting/executing SSH '{command_string}' on {vm_ip}."
        if logger:
            logger.error(f"[CommandExecutor] {msg}")
        print(f"[CommandExecutor] {msg}")
        return "", msg, None
    except Exception as e:
        msg = f"Unknown error while SSH to {vm_ip}: {e}"
        if logger:
            logger.error(f"[CommandExecutor] {msg}")
        print(f"[CommandExecutor] {msg}")
        return "", msg, None
    finally:
        if client:
            client.close()


def ensure_remote_file(vm_ip: str,
                       username: str,
                       local_path: str,
                       remote_path: str,
                       password: Optional[str] = None,
                       key_filename: Optional[str] = None,
                       timeout_seconds: int = DEFAULT_TIMEOUT,
                       logger: Optional[logging.Logger] = None) -> bool:
    """Copy *local_path* to *remote_path* on the VM if the file does not exist."""
    msg = f"[CommandExecutor] Ensure remote file {remote_path} on {vm_ip}"
    if logger:
        logger.info(msg)
    print(msg)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        if key_filename:
            client.connect(vm_ip, username=username, key_filename=key_filename, timeout=timeout_seconds)
        else:
            client.connect(vm_ip, username=username, password=password, timeout=timeout_seconds)

        sftp = client.open_sftp()

        # First check if the file already exists
        try:
            sftp.stat(remote_path)
            exists = True
        except IOError:
            exists = False

        if exists:
            return True

        remote_dir = os.path.dirname(remote_path)

        # Ensure target directory exists using sudo
        try:
            client.exec_command(_sudo_command(f"mkdir -p {shlex.quote(remote_dir)}", password))
        except Exception:
            pass

        # Upload to a temporary location first in case of permission issues
        tmp_path = f"/tmp/{os.path.basename(remote_path)}"
        sftp.put(local_path, tmp_path)

        # Move file to destination and set execute permission using sudo
        client.exec_command(
            _sudo_command(
                f"mv {shlex.quote(tmp_path)} {shlex.quote(remote_path)} && chmod +x {shlex.quote(remote_path)}",
                password,
            )
        )
        if logger:
            logger.info(f"[CommandExecutor] Copied {remote_path} to VM {vm_ip}")
        return True
    except Exception as e:
        err_msg = f"[CommandExecutor] Failed to ensure remote file: {e}"
        if logger:
            logger.error(err_msg)
        print(err_msg)
        return False
    finally:
        try:
            client.close()
        except Exception:
            pass


def ensure_remote_file_console(host_id: Tuple[int, int],
                               username: str,
                               local_path: str,
                               remote_path: str,
                               password: Optional[str] = None,
                               timeout_seconds: int = DEFAULT_TIMEOUT,
                               logger: Optional[logging.Logger] = None) -> bool:
    """Ensure a file exists on the VM using virsh console for transfer."""
    domain_name = f"subnet{host_id[0]}-host{host_id[1]}"

    msg = f"[CommandExecutor] Ensure remote file {remote_path} on {domain_name}"
    if logger:
        logger.info(msg)
    print(msg)

    try:
        subprocess.run(["pkill", "-9", "-f", f"virsh console {domain_name}"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

    try:
        child = pexpect.spawn("virsh", ["console", domain_name], encoding="utf-8",
                              timeout=timeout_seconds)
        child.expect("Escape character", timeout=timeout_seconds)

        prompt_patterns = [r"[Ll]ogin:", r"[Pp]assword.*:", r"[#\$]"]
        for _ in range(3):
            child.sendline("")
            try:
                idx = child.expect(prompt_patterns, timeout=5)
                break
            except pexpect.TIMEOUT:
                continue
        else:
            idx = -1
            warn_msg = "[CommandExecutor] No login prompt, sending command anyway"
            if logger:
                logger.warning(warn_msg)
            print(warn_msg)

        if idx == 0:
            child.sendline(username)
            idx = child.expect([r"[Pp]assword.*:", r"[#\$]"], timeout=timeout_seconds)
            if idx == 0:
                child.sendline(password or "")
                child.expect(r"[#\$]", timeout=timeout_seconds)
        elif idx == 1:
            child.sendline(password or "")
            child.expect(r"[#\$]", timeout=timeout_seconds)

        child.sendline(f"test -f {shlex.quote(remote_path)} && echo EXISTS || echo MISSING")
        child.expect(r"[#\$]", timeout=timeout_seconds)
        status = child.before.strip().splitlines()[-1]
        if status == "EXISTS":
            child.sendline("exit")
            child.sendcontrol(']')
            child.close()
            return True

        import base64
        with open(local_path, "rb") as f:
            encoded = base64.encodebytes(f.read()).decode()

        child.sendline(
            f"cat <<'EOF' | base64 -d | sudo tee {shlex.quote(remote_path)} > /dev/null"
        )
        for line in encoded.splitlines():
            child.sendline(line)
        child.sendline("EOF")
        idx = child.expect([r"[Pp]assword.*:", r"[#\$]"], timeout=timeout_seconds)
        if idx == 0:
            child.sendline(password or "")
            child.expect(r"[#\$]", timeout=timeout_seconds)

        child.sendline(f"sudo chmod +x {shlex.quote(remote_path)}")
        idx = child.expect([r"[Pp]assword.*:", r"[#\$]"], timeout=timeout_seconds)
        if idx == 0:
            child.sendline(password or "")
            child.expect(r"[#\$]", timeout=timeout_seconds)

        child.sendline("exit")
        child.sendcontrol(']')
        child.close()
        return True
    except Exception as e:
        err_msg = f"[CommandExecutor] Failed to ensure remote file via console: {e}"
        if logger:
            logger.error(err_msg)
        print(err_msg)
        return False


def execute_console_command_on_vm(host_id: Tuple[int, int],
                                  command_string: str,
                                  username: str,
                                  password: Optional[str] = None,
                                  timeout_seconds: int = DEFAULT_TIMEOUT,
                                  logger: Optional[logging.Logger] = None) -> SSHCommandResult:
    """Execute a command on the VM via virsh console."""
    # Convert NASim address to VM name using helper function
    from config.simulation_config import get_vm_name_from_nasim_addr
    
    domain_name = get_vm_name_from_nasim_addr(host_id)

    # Kill any existing console processes for this domain to avoid 'active console session' errors
    try:
        subprocess.run(["pkill", "-9", "-f", f"virsh console {domain_name}"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        # Swallow errors here; failing to kill isn't fatal and will be logged if spawn fails
        pass

    msg = f"[CommandExecutor] Console {domain_name}: {command_string}"
    if logger:
        logger.info(msg)
    print(msg)

    try:
        child = pexpect.spawn("virsh", ["console", domain_name], encoding="utf-8", timeout=timeout_seconds)
        child.expect("Escape character", timeout=timeout_seconds)

        # Send a newline and wait for either a login prompt or an existing shell
        prompt_patterns = [r"[Ll]ogin:", r"[Pp]assword.*:", r"[#\$]"]
        for _ in range(3):
            child.sendline("")
            try:
                idx = child.expect(prompt_patterns, timeout=5)
                break
            except pexpect.TIMEOUT:
                continue
        else:
            idx = -1
            warn_msg = "[CommandExecutor] No login prompt, sending command anyway"
            if logger:
                logger.warning(warn_msg)
            print(warn_msg)

        if idx == 0:
            child.sendline(username)
            idx = child.expect([r"[Pp]assword.*:", r"[#\$]"], timeout=timeout_seconds)
            if idx == 0:
                child.sendline(password or "")
                child.expect(r"[#\$]", timeout=timeout_seconds)
        elif idx == 1:
            child.sendline(password or "")
            child.expect(r"[#\$]", timeout=timeout_seconds)

        child.sendline(command_string)
        child.expect(r"[#\$]", timeout=timeout_seconds)
        output = child.before.strip()

        # Retrieve exit code of the command
        child.sendline("echo $?")
        child.expect(r"[#\$]", timeout=timeout_seconds)
        exit_output = child.before.strip().splitlines()
        exit_status = None
        if exit_output:
            # Search lines in reverse for the last occurrence of a numeric
            # exit code. This accounts for colour codes or extra prompt text
            # that may follow the actual number.
            for line in reversed(exit_output):
                line = line.strip()
                match = re.search(r"(\d+)", line)
                if match:
                    try:
                        exit_status = int(match.group(1))
                        break
                    except ValueError:
                        pass

        child.sendline("exit")
        child.sendcontrol(']')
        child.close()
        return output, "", exit_status
    except Exception as e:
        err_msg = f"[CommandExecutor] Console error to {domain_name}: {e}"
        if logger:
            logger.error(err_msg)
        print(err_msg)
        return "", str(e), None
