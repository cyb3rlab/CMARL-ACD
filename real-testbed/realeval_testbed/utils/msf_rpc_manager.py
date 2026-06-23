import subprocess
import time
import os
from typing import Dict, Any, Optional, List
from pymetasploit3.msfrpc import MsfRpcClient
from utils.component_logger import ComponentLogger
from config.simulation_config import ATTACKER_IPS

class MsfRpcManager:
    """Simple wrapper to manage ``msfrpcd`` and execute modules over HTTPS.

    The RPC daemon listens on the attacker's IP address by default. Startup
    failures now capture and log ``msfrpcd`` stderr output to help diagnose
    connection issues. Connection attempts are retried for up to twenty seconds
    before giving up.
    """
    def __init__(
        self,
        namespace: str = "attacker_ns",
        user: str = "msf",
        password: str = "msf",
        host: Optional[str] = None,
        port: int = 55553,
        use_console: bool = False,
    ):
        if host is None:
            host = ATTACKER_IPS[0] if ATTACKER_IPS else "127.0.0.1"
        self.namespace = namespace
        self.user = user
        self.password = password
        self.host = host
        self.port = port
        self.process: Optional[subprocess.Popen] = None
        self.client: Optional[MsfRpcClient] = None
        self.logger = ComponentLogger.get_attacker_logger()
        self.last_start_attempt = 0.0
        self.start_cooldown = 10.0
        self.use_console = use_console
        self.logger.info(f"MsfRpcManager initialized with use_console={self.use_console}")

    def _terminate_existing_msfrpcd(self) -> None:
        """Check for running ``msfrpcd`` processes and terminate them.

        ``pkill`` occasionally fails to fully stop processes, which can leave the
        service running and block startup of a new instance. This method now
        waits briefly for termination and escalates to ``SIGKILL`` if needed.
        """
        try:
            result = subprocess.run(
                ["pgrep", "-f", "msfrpcd"], capture_output=True, text=True
            )
            pids = result.stdout.strip().split()
            if pids:
                self.logger.info(
                    f"Found existing msfrpcd instances: {', '.join(pids)}. Killing them."
                )
                subprocess.run(["pkill", "-f", "msfrpcd"])

                # Ensure the processes have terminated; try ``SIGKILL`` if they persist
                end_time = time.time() + 5
                while time.time() < end_time:
                    remaining = subprocess.run(
                        ["pgrep", "-f", "msfrpcd"], capture_output=True, text=True
                    ).stdout.strip()
                    if not remaining:
                        break
                    time.sleep(0.5)
                if remaining:
                    self.logger.info(
                        f"msfrpcd instances still running: {remaining}. Forcing kill."
                    )
                    for pid in remaining.split():
                        subprocess.run(["kill", "-9", pid])
        except Exception as e:
            self.logger.warning(f"Failed to terminate existing msfrpcd: {e}")

    @property
    def is_ready(self) -> bool:
        return self.client is not None

    def start_console(self) -> bool:
        if self.is_ready:
            return True
        # Ensure no lingering msfrpcd instances remain before starting
        self._terminate_existing_msfrpcd()
        current_time = time.time()
        if current_time - self.last_start_attempt < self.start_cooldown:
            self.logger.warning(
                f"msfrpcd start attempted {current_time - self.last_start_attempt:.1f}s ago; skipping"
            )
            return False
        self.last_start_attempt = current_time
        
        # Prepare environment without proxy settings
        env = os.environ.copy()
        for proxy_var in ['http_proxy', 'https_proxy', 'ftp_proxy',
                          'HTTP_PROXY', 'HTTPS_PROXY', 'FTP_PROXY']:
            env.pop(proxy_var, None)
        
        cmd = [
            "sudo", "ip", "netns", "exec", self.namespace,
            "msfrpcd", "-U", self.user, "-P", self.password,
            "-a", self.host, "-p", str(self.port), "-n", "-f"
        ]
        self.logger.info(f"Starting msfrpcd: {' '.join(cmd)}")
        self.process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=env  # Use environment without proxy
        )
        start_time = time.time()
        stderr_output = ""
        # wait up to 20 seconds for msfrpcd to be ready
        while time.time() - start_time < 20:
            if self.process.poll() is not None:
                stderr_output += self.process.stderr.read() or ""
                self.logger.error(
                    f"msfrpcd exited with code {self.process.returncode}; stderr: {stderr_output.strip()}"
                )
                return False
            try:
                self.client = MsfRpcClient(
                    self.password,
                    username=self.user,
                    server=self.host,
                    port=self.port,
                    ssl=True,
                )
                self.logger.info("msfrpcd connected via MsfRpcClient over HTTP")
                break
            except Exception:
                time.sleep(0.5)

        if not self.client:
            self.process.terminate()
            try:
                stdout, stderr = self.process.communicate(timeout=5)
            except Exception:
                self.process.kill()
                stdout, stderr = self.process.communicate()
            stderr_output += stderr or ""
            self.logger.error(
                f"Could not connect to msfrpcd within timeout. Stderr: {stderr_output.strip()}"
            )
            return False

        return True

    def shutdown(self):
        if self.client:
            try:
                self.client.logout()
            except Exception:
                pass
            self.client = None
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except Exception:
                self.process.kill()
        self.process = None
        self.last_start_attempt = 0.0

    def get_sessions(self) -> Dict[str, Any]:
        if not self.client:
            return {}
        return self.client.sessions.list

    def interact_with_session(
        self,
        session_id: str,
        command: str,
        end_strs: Optional[List[str]] = None,
        timeout: int = 20,
    ) -> (bool, str):
        """Execute ``command`` on ``session_id`` and return its output.

        ``end_strs`` allows callers to specify custom termination strings for
        ``run_with_output``. If not provided, this method falls back to the
        Metasploit console prompt which is typically ``msf6 >``.
        """

        if not self.client:
            return False, ""
        try:
            self.logger.info(
                f"Interacting with session {session_id}: executing '{command}'"
            )
            sess = self.client.sessions.session(session_id)
            if end_strs is None:
                console_prompt = self.client.consoles.console().read().get("prompt", "")
                console_prompt = console_prompt.strip() if console_prompt else "msf6 >"
                end_strs = [console_prompt]

            output = sess.run_with_output(command, end_strs, timeout=timeout)
            self.logger.info(
                f"Output from session {session_id}:\n{output.strip()}"
            )
            return True, output
        except Exception as e:
            self.logger.error(f"Session interaction failed: {e}")
            return False, ""

    def execute_exploit(
        self,
        module_path: str,
        options: Dict[str, str],
        payload_path: Optional[str] = None,
        payload_options: Optional[Dict[str, str]] = None,
    ):
        """Execute an exploit module and optionally supply a payload."""
        return self._execute_module(
            "exploit", module_path, options, payload_path, payload_options
        )

    def execute_auxiliary(self, module_path: str, options: Dict[str, str]):
        return self._execute_module("auxiliary", module_path, options)

    def _execute_module(
        self,
        mod_type: str,
        module_path: str,
        options: Dict[str, str],
        payload_path: Optional[str] = None,
        payload_options: Optional[Dict[str, str]] = None,
    ):
        if not self.client:
            return False, "", {}
        try:
            # module_path may be provided with the type prefix (e.g. "auxiliary/").
            # The RPC API expects the path without this prefix since the type is
            # supplied separately. Normalize the path to avoid errors like
            # "auxiliary/auxiliary/...".
            if module_path.startswith(f"{mod_type}/"):
                module_path = module_path[len(mod_type) + 1 :]

            self.logger.info(
                f"Executing {mod_type} module {module_path} with options: {options}"
            )
            mod = self.client.modules.use(mod_type, module_path)
            for k, v in options.items():
                mod[k] = v

            payload = None
            if payload_path:
                payload = self.client.modules.use("payload", payload_path)
                for k, v in (payload_options or {}).items():
                    payload[k] = v
                self.logger.info(
                    f"Using payload {payload_path} with options: {payload_options}"
                )

            # Capture current sessions to detect newly created ones
            pre_sessions = self.get_sessions().copy()

            # full path including module type for session correlation
            full_module_path = f"{mod_type}/{module_path}"

            result_output = ""
            if self.use_console:
                console = self.client.consoles.console()
                result_output = console.run_module_with_output(mod, payload=payload)
                console.destroy()
                self.logger.info(
                    f"{mod_type.capitalize()} module output:\n{result_output.strip()}"
                )
                res = {}
            else:
                res = mod.execute(payload=payload) if payload else mod.execute()
                result_output = str(res)
                self.logger.info(
                    f"{mod_type.capitalize()} module result: {result_output}"
                )
            result = {}

            # Verify that a session is opened for this job/auxiliary run
            session_found = False
            end_time = time.time() + 10  # wait up to 10 seconds
            while time.time() < end_time and not session_found:
                current_sessions = self.get_sessions()
                # Check for any new session not present before execution
                for sid, details in current_sessions.items():
                    if sid not in pre_sessions:
                        # Try to correlate with the exploit run by comparing the
                        # module path or exploit UUID. ``job_id`` is not stored
                        # in session details, so matching must rely on other
                        # fields.
                        if str(details.get("via_exploit")) == full_module_path:
                            result["session_id"] = sid
                            session_found = True
                            break
                if not session_found:
                    time.sleep(1)

            result["session_opened"] = session_found
            self.logger.info(
                f"Session opened: {session_found}, session_id: {result.get('session_id')}"
            )
            if not session_found:
                return False, result_output, result

            self.logger.info(f"Module {module_path} executed successfully")
            return True, result_output, result
        except Exception as e:
            self.logger.error(f"Failed to run {module_path}: {e}")
            return False, str(e), {}
