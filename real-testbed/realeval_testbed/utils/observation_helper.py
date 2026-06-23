# utils/observation_helper.py
"""Helper functions for displaying NASim observations in a readable format."""

from typing import Optional
import logging
import numpy as np

from realeval_testbed.nasim.envs.environment import NASimEnv
from realeval_testbed.nasim.envs.observation import Observation as NASimObservation
from realeval_testbed.nasim.envs.host_vector import HostVector
from realeval_testbed.nasim.envs.utils import AccessLevel


def _print_readable_observation(
    obs_tensor: np.ndarray,
    env: NASimEnv,
    role: str,
    step_count: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
    print_to_console: bool = True,
) -> None:
    """Print observation details host by host and log if logger provided."""
    output_lines = []

    def _out(text: str) -> None:
        if print_to_console:
            print(text)
        output_lines.append(text)

    header = f"--- {role.upper()}'s Observation ---"
    if step_count is not None:
        header += f" (Step {step_count})"
    _out(f"\n{header}")

    if not isinstance(obs_tensor, np.ndarray) or obs_tensor.ndim != 2:
        _out(
            f"  Error: Observation is not a 2D NumPy array (type: {type(obs_tensor)})."
        )
        if logger:
            logger.info("\n".join(output_lines))
        return

    num_hosts = obs_tensor.shape[0] - 1  # Last row is aux information
    hv = HostVector

    if hv.address_space_bounds is None:
        _out(
            "  Warning: HostVector class attributes not initialized. Displaying raw rows."
        )
        for i in range(num_hosts):
            _out(f"Host Row {i} (Raw): {obs_tensor[i]}")
        if obs_tensor.shape[0] > num_hosts:
            _out(f"Auxiliary (Raw): {obs_tensor[-1]}")
        _out("-" * 30)
        if logger:
            logger.info("\n".join(output_lines))
        return

    host_address_map = {}
    if env.current_state and hasattr(env.network, "hosts_addresses"):
        try:
            host_idx_to_addr = {
                env.current_state.get_host_idx(addr): addr
                for addr in env.network.hosts_addresses
            }
            host_address_map = {
                i: host_idx_to_addr.get(i, f"Unknown_{i}") for i in range(num_hosts)
            }
        except Exception:
            host_address_map = {i: f"AddrError_{i}" for i in range(num_hosts)}
    else:
        host_address_map = {i: f"Host_{i}" for i in range(num_hosts)}

    for i in range(num_hosts):
        host_addr = host_address_map.get(i, f"Host_{i}")
        _out(f"\nHost {host_addr} (Row {i}):")
        row = obs_tensor[i]
        details = []

        if role.lower() == "attacker":
            if row[hv._discovered_idx] == 1.0:
                details.append("Discovered")
            if row[hv._reachable_idx] == 1.0:
                details.append("Reachable")
            if row[hv._compromised_idx] == 1.0:
                access_val = int(row[hv._access_idx])
                try:
                    access_name = AccessLevel(access_val).name
                except ValueError:
                    access_name = f"UnknownAccess({access_val})"
                details.append(f"Compromised (Access: {access_name})")
            if row[hv._discovered_idx] == 1.0:
                os_info = [
                    name
                    for name, idx in hv.os_idx_map.items()
                    if row[hv._os_idx_slice().start + idx] == 1.0
                ]
                if os_info:
                    details.append(f"OS: {', '.join(os_info)}")
                services_info = [
                    name
                    for name, idx in hv.service_idx_map.items()
                    if row[hv._service_idx_slice().start + idx] == 1.0
                ]
                if services_info:
                    details.append(f"Services: {', '.join(services_info)}")
                if row[hv._access_idx] >= AccessLevel.USER.value:
                    processes_info = [
                        name
                        for name, idx in hv.process_idx_map.items()
                        if row[hv._process_idx_slice().start + idx] == 1.0
                    ]
                    if processes_info:
                        details.append(f"Processes: {', '.join(processes_info)}")
            else:
                details.append("OS/Services/Processes: Hidden (Not Discovered)")
        elif role.lower() == "defender":
            details.append(f"Value: {row[hv._value_idx]}")
            details.append(f"Discovery Value: {row[hv._discovery_value_idx]}")
            access_val = int(row[hv._access_idx])
            try:
                access_name = AccessLevel(access_val).name
            except ValueError:
                access_name = f"UnknownAccess({access_val})"
            details.append(f"Access (DefenderView): {access_name}")
            os_info = [
                name
                for name, idx in hv.os_idx_map.items()
                if row[hv._os_idx_slice().start + idx] == 1.0
            ]
            if os_info:
                details.append(f"OS: {', '.join(os_info)}")
            services_info = [
                name
                for name, idx in hv.service_idx_map.items()
                if row[hv._service_idx_slice().start + idx] == 1.0
            ]
            if services_info:
                details.append(f"Services: {', '.join(services_info)}")
            processes_info = [
                name
                for name, idx in hv.process_idx_map.items()
                if row[hv._process_idx_slice().start + idx] == 1.0
            ]
            if processes_info:
                details.append(f"Processes: {', '.join(processes_info)}")
            if row[hv._monitoring_idx] == 1.0:
                details.append("Monitoring: ON")
            else:
                details.append("Monitoring: OFF")
            decoy_services = [
                name
                for name, idx in hv.service_idx_map.items()
                if row[hv._decoy_services_idx_slice().start + idx] == 1.0
            ]
            if decoy_services:
                details.append(f"Decoy Services: {', '.join(decoy_services)}")

            # Alerts for IP1 to IP5
            alert_slot_starts = [
                hv._alert1_start_idx,
                hv._alert2_start_idx,
                hv._alert3_start_idx,
                hv._alert4_start_idx,
                hv._alert5_start_idx,
            ]
            ip_labels = ["IP1", "IP2", "IP3", "IP4", "IP5"]

            if hv.num_services is None:
                details.append(
                    "Error: HostVector.num_services not initialized. Cannot display alerts."
                )
            elif hv.service_idx_map is None:
                details.append(
                    "Error: HostVector.service_idx_map not initialized. Cannot display alerts."
                )
            else:
                service_names_ordered = [""] * hv.num_services
                for name, idx in hv.service_idx_map.items():
                    if 0 <= idx < hv.num_services:
                        service_names_ordered[idx] = name
                    else:
                        if "warnings" not in locals():
                            warnings = []
                        warnings.append(
                            f"Service '{name}' has out-of-bounds index {idx} in service_idx_map."
                        )

                if "warnings" in locals() and warnings:
                    details.extend([f"Warning: {w}" for w in warnings])

                for i in range(5):
                    ip_label = ip_labels[i]
                    start_idx = alert_slot_starts[i]

                    if start_idx is None:
                        details.append(
                            f"Alert ({ip_label}): Configuration error (alert slot start_idx is None)."
                        )
                        continue

                    if hv.num_services == 0:
                        details.append(
                            f"Alert ({ip_label}): No services defined, thus No Alert."
                        )
                        continue

                    current_alert_slice = slice(start_idx, start_idx + hv.num_services)
                    alert_flags_for_slot = row[current_alert_slice]

                    active_alert_services = []

                    if len(alert_flags_for_slot) != hv.num_services:
                        details.append(
                            f"Alert ({ip_label}): Data shape mismatch for alert flags (expected {hv.num_services}, got {len(alert_flags_for_slot)})."
                        )
                        continue

                    for service_vector_idx in range(hv.num_services):
                        if alert_flags_for_slot[service_vector_idx] == 1.0:
                            service_name = service_names_ordered[service_vector_idx]
                            if service_name:
                                active_alert_services.append(service_name)
                            else:
                                active_alert_services.append(
                                    f"UnknownServiceAtIndex({service_vector_idx})"
                                )

                    if active_alert_services:
                        details.append(
                            f"Alert ({ip_label}): Active for services: {', '.join(active_alert_services)}"
                        )
                    else:
                        details.append(f"Alert ({ip_label}): No Alert")
        else:
            details.append(f"Generic row sample: {row[:5]}")

        if not details:
            _out("  (No significant information)")
        else:
            for d in details:
                _out(f"  - {d}")

    _out("\nAuxiliary Information:")
    if env.current_state and obs_tensor.shape[0] > num_hosts:
        try:
            obs_obj = NASimObservation.from_numpy(obs_tensor, env.current_state.shape())
            success = obs_obj.success
            errors = []
            if obs_obj.connection_error:
                errors.append("Connection")
            if obs_obj.permission_error:
                errors.append("Permission")
            if obs_obj.undefined_error:
                errors.append("Undefined")
            _out(f"  - Success: {success}")
            if errors:
                _out(f"  - Errors: {', '.join(errors)}")
            else:
                _out("  - Errors: None")
        except Exception as e:
            _out(f"  - Could not parse aux row: {e}")
            if obs_tensor.shape[0] > num_hosts:
                _out(f"  - Raw aux row: {obs_tensor[-1]}")
    elif obs_tensor.shape[0] > num_hosts:
        _out(f"  - Raw aux row: {obs_tensor[-1]}")
    _out("-" * 30)

    if logger:
        logger.info("\n".join(output_lines))
