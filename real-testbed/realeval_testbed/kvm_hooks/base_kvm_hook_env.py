# kvm_hooks/base_kvm_hook_env.py (New file)
from typing import Tuple, Dict, Any, Optional, Union
import numpy as np
from numpy.typing import NDArray

# Import from the NASim files you provided
from realeval_testbed.nasim.envs import NASimEnv
from realeval_testbed.nasim.envs.action import Action, ActionResult # ActionResult is very important
from realeval_testbed.nasim.envs.observation import Observation
from realeval_testbed.nasim.envs.state import State
from realeval_testbed.nasim.envs.utils import AccessLevel
from realeval_testbed.nasim.scenarios.scenario import Scenario # For the scenario type hint

# Import tool executor (will be passed in)
# from tool_executors.attacker_tool_executor import AttackerToolExecutor
# from tool_executors.defender_tool_executor import DefenderToolExecutor

# Import the parser functions
from utils.result_parser import (
    parse_nmap_service_scan_xml, parse_nmap_os_scan_xml, parse_nmap_subnet_scan_xml,
    parse_exploit_output, parse_iptables_block_result, parse_remote_script_execution_result
)
# Import component logger for environment logging
from utils.component_logger import ComponentLogger
# Import the specific Actions for type checking
from realeval_testbed.nasim.envs.action import ServiceScan, OSScan, SubnetScan, Exploit, IPBlock, \
                                DecoyServices, ToogleServices, ToggleMonitoring, \
                                PrivilegeEscalation # Add PrivEsc if it needs handling


class BaseKVMHookEnv(NASimEnv):
    def __init__(self,
                 scenario: Scenario,
                 tool_executor_instance, # Will be an AttackerToolExecutor or DefenderToolExecutor
                 # Other NASimEnv parameters
                 fully_obs: bool = False,
                 flat_actions: bool = True,
                 flat_obs: bool = True,
                 # Add parameters from SimConfig if you want to customize them when creating NASimEnv
                 # For example: num_normal_users, service_fp_rates, reward/penalty values
                 **nasim_env_kwargs # To pass the remaining parameters to the NASimEnv constructor
                 ):
        super().__init__(scenario=scenario,  
                         fully_obs=fully_obs,
                         flat_actions=flat_actions,
                         flat_obs=flat_obs,
                         **nasim_env_kwargs)
        self.tool_executor = tool_executor_instance
        self.current_nasim_action_obj: Optional[Action] = None # Store the NASim action currently being processed
        # Initialize logger for the environment component
        self.logger = ComponentLogger.get_environment_logger()
        self.logger.info(f"Initializing BaseKVMHookEnv with scenario: {scenario.name}")

    def _translate_tool_output_to_action_result(self,
                                               original_nasim_action: Action,
                                               tool_execution_results: Dict[str, Any]
                                               ) -> ActionResult:
        """
        Convert the result from tool_executor (containing parsed_data) into a NASim ActionResult.
        This method will be overridden or extended by the subclasses (Attacker/Defender).
        """
        # Get parsed_data from tool_execution_results
        parsed_data = tool_execution_results.get("parsed_data", {})
        tool_succeeded_at_os_level = tool_execution_results.get("return_code") == 0 or \
                                     tool_execution_results.get("exit_status") == 0
        
        ar_success = False
        ar_value = 0.0
        ar_services, ar_os, ar_processes = {}, {}, {}
        ar_access = AccessLevel.NONE
        ar_discovered_hosts, ar_newly_discovered_hosts = {}, {}
        ar_connection_error, ar_permission_error, ar_undefined_error = False, False, False
        
        # Log the start of action result processing
        self.logger.info(f"Processing tool result for action: {type(original_nasim_action).__name__} -> target: {original_nasim_action.target}")

        current_target_access = AccessLevel.NONE
        if self.current_state and isinstance(original_nasim_action.target, tuple):
            try:
                current_target_access = self.current_state.get_host(original_nasim_action.target).access
            except KeyError:
                self.logger.warning(f"Target {original_nasim_action.target} not found in current_state when creating ActionResult.")
        ar_access = current_target_access

        if not tool_succeeded_at_os_level:
            ar_success = False
            ar_undefined_error = True
            self.logger.warning(f"Tool execution failed: return_code/exit_status != 0")
        elif "error" in parsed_data:
            ar_success = False
            ar_undefined_error = True
            self.logger.error(f"Parsing error: {parsed_data.get('error')}, details: {parsed_data.get('details')}")
        else: # Tool ran and parsed (if any) successfully
            self.logger.info(f"Tool executed successfully, processing result for {type(original_nasim_action).__name__}")
            # This logic will be heavily customized in the subclasses
            # This is just a generic example
            if isinstance(original_nasim_action, ServiceScan):
                if parsed_data.get("host_status") == "up":
                    ar_success = True
                    all_nasim_services = list(self.scenario.services)
                    found_services_map = {name: 1.0 for name in parsed_data.get("open_ports", {}).values()}
                    for srv in all_nasim_services:
                        ar_services[srv] = found_services_map.get(srv, 0.0)
                    self.logger.info(f"ServiceScan succeeded: detected {len(found_services_map)} services")
                else:
                    ar_connection_error = True
                    self.logger.warning(f"ServiceScan failed: host down or unreachable")

            elif isinstance(original_nasim_action, OSScan):
                if parsed_data.get("host_status") == "up":
                    ar_success = True
                    # Use scenario.os instead of os_list
                    all_nasim_os = list(self.scenario.os)
                    detected_os = parsed_data.get("best_nasim_os", "unknown")
                    for o_s in all_nasim_os:
                        ar_os[o_s] = 1.0 if o_s.lower() == detected_os.lower() else 0.0
                    self.logger.info(f"OSScan succeeded: detected OS {detected_os}")
                else:
                    ar_connection_error = True
                    self.logger.warning(f"OSScan failed: host down or unreachable")

            elif isinstance(original_nasim_action, Exploit):
                if parsed_data.get("exploit_successful"):
                    ar_success = True
                    ar_access = parsed_data.get("access_gained", current_target_access) # AccessLevel Enum
                    if isinstance(original_nasim_action.target, tuple) and self.current_state:
                        target_host_obj = self.current_state.get_host(original_nasim_action.target)
                        if ar_access > current_target_access: # type: ignore
                            ar_value = target_host_obj.value
                        # Get the host's current OS/Services if the exploit succeeded
                        ar_os = {k:v for k,v in target_host_obj.os.items()}
                        ar_services = {k:v for k,v in target_host_obj.services.items()}
                    self.logger.info(f"Exploit succeeded: access level = {ar_access}")
                else:
                    ar_undefined_error = True # Exploit ran but did not succeed
                    self.logger.warning(f"Exploit failed: could not exploit the vulnerability")

            elif isinstance(original_nasim_action, SubnetScan):
                ar_success = True # Running the tool means success; whether new hosts are found is the outcome
                # Map discovered_ips to NASim addresses and fill in ar_discovered_hosts, ar_newly_discovered_hosts
                # ... (complex logic, requires the self._map_real_ip_to_nasim_addr() method) ...
                # Example:
                # discovered_real_ips = parsed_data.get("discovered_ips", [])
                # for real_ip in discovered_real_ips:
                #     nasim_addr = self._map_real_ip_to_nasim_addr(real_ip) # This method is needed
                #     if nasim_addr:
                #         ar_discovered_hosts[nasim_addr] = True
                #         if not self.current_state.host_discovered(nasim_addr):
                #             ar_newly_discovered_hosts[nasim_addr] = True
                #             # Compute discovery_value for the reward, but ActionResult has no dedicated field
                #             # ar_value += self.current_state.get_host(nasim_addr).discovery_value
                discovered_count = len(parsed_data.get("discovered_ips", []))
                self.logger.info(f"SubnetScan completed: detected {discovered_count} hosts")
                pass


            # Logic for Defender actions
            elif isinstance(original_nasim_action, IPBlock):
                # parsed_data from parse_iptables_block_result contains "success"
                if parsed_data.get("success"):
                    ar_success = True
                    self.logger.info(f"IPBlock succeeded: IP blocked")
                    # The reward/penalty for IPBlock is computed in NASim's network.py when
                    # defender_sim.step() is called. The tool executor only reports command success;
                    # ar_value stays 0 here and network.py recomputes the real value.
                else:
                    ar_undefined_error = True
                    self.logger.warning(f"IPBlock failed: could not block IP")

            elif isinstance(original_nasim_action, (DecoyServices, ToogleServices, ToggleMonitoring)):
                # parsed_data from parse_remote_script_execution_result contains "success"
                if parsed_data.get("success"):
                    ar_success = True
                    self.logger.info(f"{type(original_nasim_action).__name__} succeeded")
                else:
                    ar_undefined_error = True
                    self.logger.warning(f"{type(original_nasim_action).__name__} failed")

            if tool_succeeded_at_os_level and not ar_success and not ar_connection_error and not ar_permission_error:
                ar_undefined_error = True # If the tool ran OK, but the result is not what the NASim action expected
                self.logger.warning(f"Tool ran successfully but the result was not as expected")

        return ActionResult(
            success=ar_success, value=ar_value,
            services=ar_services or None, os=ar_os or None, processes=ar_processes or None,
            access=ar_access, discovered=ar_discovered_hosts or None,
            connection_error=ar_connection_error, permission_error=ar_permission_error,
            undefined_error=ar_undefined_error, newly_discovered=ar_newly_discovered_hosts or None,
            extra_info=tool_execution_results
        )

    def _reflect_real_outcome_in_state(self,
                                       current_sim_state: State,
                                       original_nasim_action: Action,
                                       sim_action_result: ActionResult
                                       ) -> Tuple[State, float, bool]: # next_state, reward, done
        """
        Update the copy of State based on the ActionResult.
        Compute reward and done.
        This is where the logic of self.network.perform_action() is partially re-simulated
        or invoked in a controlled manner.
        """
        if current_sim_state is None:
            raise RuntimeError("current_sim_state is None in _reflect_real_outcome_in_state")

        self.logger.info(f"Reflecting the real outcome into the state: {type(original_nasim_action).__name__}")

        # Approach 1: Call self.network.perform_action with a "shadow state"
        # This may be the best way to reuse NASim's reward/done computation logic
        # and update the state consistently.
        # However, NASim's perform_action() also checks preconditions
        # and applies the action's randomness (prob), even though the real action has already happened.
        # We need a way to "force" the real outcome in.

        # Approach 2: Modify the state manually (like the _apply_changes_to_state logic in the old wrapper)
        # and then compute reward/done. This is the current approach.

        next_state = current_sim_state.copy()
        target_addr = original_nasim_action.target

        # Apply the basic state changes from sim_action_result
        if sim_action_result.success and isinstance(target_addr, tuple):
            try:
                host_vec = next_state.get_host(target_addr)

                # Discovered
                if not host_vec.discovered: host_vec.discovered = True

                # Services (if any)
                if sim_action_result.services:
                    for srv, status in sim_action_result.services.items(): # type: ignore
                        if srv in host_vec.service_idx_map:
                            srv_idx = host_vec._get_service_idx(host_vec.service_idx_map[srv])
                            host_vec.vector[srv_idx] = float(status)
                            if status == 1.0: next_state._host_discovered_services.setdefault(target_addr, set()).add(srv) # type: ignore
                # OS (if any)
                if sim_action_result.os:
                    for o, status in sim_action_result.os.items(): # type: ignore
                        if o in host_vec.os_idx_map:
                            os_idx = host_vec._get_os_idx(host_vec.os_idx_map[o])
                            host_vec.vector[os_idx] = float(status)
                # Access & Compromised (if any)
                if isinstance(sim_action_result.access, AccessLevel):
                    if sim_action_result.access > host_vec.access:
                        host_vec.access = sim_action_result.access
                    if sim_action_result.access > AccessLevel.NONE: # Any access level > NONE is considered compromised
                        host_vec.compromised = True

                next_state.update_host(target_addr, host_vec)

                # Update reachability if a successful Exploit led to a compromise
                if isinstance(original_nasim_action, Exploit) and host_vec.compromised:
                    self.network._update_reachable(next_state, target_addr)

            except KeyError:
                    self.logger.warning(f"Target host {target_addr} does not exist in next_state when reflecting the outcome.")

        # Handle SubnetScan
        if isinstance(original_nasim_action, SubnetScan) and sim_action_result.success:
            if sim_action_result.discovered:
                discovered_count = len(sim_action_result.discovered)
                self.logger.info(f"SubnetScan discovered {discovered_count} new hosts")
                for h_addr, _ in sim_action_result.discovered.items(): # type: ignore
                    try:
                        h_v = next_state.get_host(h_addr)
                        if not h_v.discovered : h_v.discovered = True
                        # Only mark as discovered here; reachability for subnetscan is handled
                        # in _perform_subnet_scan.
                        next_state.update_host(h_addr, h_v)
                    except KeyError: pass


        # Compute reward: the value from ActionResult (computed above, e.g. host_value) minus cost
        reward = sim_action_result.value - original_nasim_action.cost
        self.logger.info(f"Computing reward: {sim_action_result.value} - {original_nasim_action.cost} = {reward}")

        # Check done
        done = self.goal_reached(next_state) # Use NASimEnv's method
        if done:
            self.logger.info("Simulation goal reached, ending episode")

        return next_state, reward, done

    def step(self, action_from_agent: Union[Action, int]) \
            -> Tuple[Optional[NDArray[np.float32]], float, bool, bool, Dict[Any, Any]]:
        """
        Override NASimEnv's step method.
        action_from_agent: The NASim action chosen by the high-level agent (e.g. RL policy).
        """
        if self.current_state is None:
            raise RuntimeError("The environment must be reset before calling step().")

        if not isinstance(action_from_agent, Action):
            self.current_nasim_action_obj = self.action_space.get_action(action_from_agent)
        else:
            self.current_nasim_action_obj = action_from_agent

        self.logger.info(f"Received NASim Action: {self.current_nasim_action_obj}")

        # 1. Execute the NASim action with the tool in the real environment (KVM)
        # tool_executor will be provided by the subclass (AttackerKVMHookEnv or DefenderKVMHookEnv)
        # Assumes tool_executor has the execute_nasim_action(action_obj) method
        # and returns (bool_tool_os_success, str_message, dict_tool_results_with_parsed_data)
        tool_os_success, tool_msg, tool_results_dict = self.tool_executor.execute_nasim_action(
            self.current_nasim_action_obj
        )
        self.logger.info(f"Tool result: success_os_level={tool_os_success}, msg='{tool_msg}'")

        # 2. Translate the tool result into a NASim ActionResult object
        sim_action_result = self._translate_tool_output_to_action_result(
            self.current_nasim_action_obj, tool_results_dict
        )

        # 3. Reflect this outcome into the state of the simulated NASim environment
        #    and compute reward, done.
        next_state_after_real_action, reward, terminated = self._reflect_real_outcome_in_state(
            self.current_state, self.current_nasim_action_obj, sim_action_result
        )

        # Update the environment's main state
        self.current_state = next_state_after_real_action

        # 4. Create a new observation for the agent from the updated state
        # The agent role (attacker/defender) must be determined by the subclass
        agent_role_for_obs = self._get_agent_role() # The subclass implements this

        new_observation_object = self.current_state.get_observation(
            action=self.current_nasim_action_obj,
            action_result=sim_action_result,
            fully_obs=self.fully_obs,
            is_defender=(agent_role_for_obs == "defender")
        )

        # Update the corresponding last_observation
        if agent_role_for_obs == "attacker":
            self.last_attacker_obs = new_observation_object
            # After the attacker acts, update the defender's view
            self.last_defender_obs = self.current_state.get_observation(is_defender=True)

        elif agent_role_for_obs == "defender":
            self.last_defender_obs = new_observation_object
            # After the defender acts, update the attacker's view
            self.last_attacker_obs = self.current_state.get_observation(is_defender=False)


        # 5. Handle step limit and truncated
        self.steps += 1
        truncated = False
        if self.scenario.step_limit is not None and self.steps >= self.scenario.step_limit:
            truncated = True
            if not terminated: terminated = True # Done = terminated or truncated
            self.logger.warning(f"Step limit reached: {self.steps}/{self.scenario.step_limit}")

        # 6. Prepare the info dictionary
        info_dict = sim_action_result.info() # basic info from ActionResult
        info_dict.update(sim_action_result.get_extra_info()) # Add extra_info
        info_dict["action_mask"] = self.action_mask(agent_role=agent_role_for_obs)
        info_dict["tool_raw_output"] = tool_results_dict.get("stdout","") # Add raw output if desired
        info_dict["tool_raw_stderr"] = tool_results_dict.get("stderr","") # Add raw output if desired

        obs_to_return_np: Optional[NDArray[np.float32]] = None
        if new_observation_object:
            obs_to_return_np = new_observation_object.numpy_flat() if self.flat_obs else new_observation_object.numpy()

        self.logger.info(f"Step outcome: Reward={reward}, Terminated={terminated}, Truncated={truncated}")
        return obs_to_return_np, reward, terminated, truncated, info_dict # Fixed Dict[Any,Any] to Dict

    def _get_agent_role(self) -> str:
        """The subclass must override this to return 'attacker' or 'defender'."""
        raise NotImplementedError

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None, agent_role: str = "attacker", skip_cleanup: bool = False) -> Tuple[NDArray[np.float32], Dict[str, NDArray[np.bool_]]]: # type: ignore[type-arg]
        """Override reset to ensure the agent role is set correctly for the first reset."""
        # agent_role here is mainly so the initial action_mask is computed correctly.
        # The subclass will determine its primary role.
        actual_agent_role = self._get_agent_role()
        self.logger.info(f"Resetting environment for role: {actual_agent_role} (seed: {seed})")
        # Call the original NASimEnv's reset
        obs_np, info = super().reset(seed=seed, options=options, agent_role=actual_agent_role, skip_cleanup=skip_cleanup) # type: ignore
        # `last_attacker_obs` and `last_defender_obs` have already been updated in super().reset()
        return obs_np, info