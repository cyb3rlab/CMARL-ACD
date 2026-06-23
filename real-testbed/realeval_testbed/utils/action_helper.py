"""
Action debugging utilities for displaying available actions.
"""

import realeval_testbed.nasim as nasim
from config.simulation_config import (
    NASIM_SCENARIO_NAME,
    NASIM_SEED,
    NASIM_FULLY_OBS,
    NASIM_FLAT_ACTIONS,
    NASIM_FLAT_OBS,
    PENALTY_DEFENDER_BLOCKS_WRONGLY,
    R_MAX_PENALTY_TIME,
)
from realeval_testbed.nasim.envs.action import (
    ServiceScan,
    OSScan,
    SubnetScan,
    ProcessScan,
    Exploit,
    PrivilegeEscalation,
    IPBlock,
    DecoyServices,
    ToogleServices,
    ToggleMonitoring,
    NoOpAttacker,
    NoOpDefender,
)


def show_detail_action() -> None:
    """Print the list of attacker and defender actions along with their index."""
    env = nasim.make_benchmark(
        scenario_name=NASIM_SCENARIO_NAME,
        seed=NASIM_SEED,
        fully_obs=NASIM_FULLY_OBS,
        flat_actions=NASIM_FLAT_ACTIONS,
        flat_obs=NASIM_FLAT_OBS,
        penalty_defender_blocks_wrongly=PENALTY_DEFENDER_BLOCKS_WRONGLY,
        r_max_penalty_time=R_MAX_PENALTY_TIME,
    )
    try:
        actions = env.action_space.actions
        attacker_types = (
            ServiceScan,
            OSScan,
            SubnetScan,
            ProcessScan,
            Exploit,
            PrivilegeEscalation,
            NoOpAttacker,
        )
        defender_types = (
            IPBlock,
            DecoyServices,
            ToogleServices,
            ToggleMonitoring,
            NoOpDefender,
        )

        print("=== Attacker Actions ===")
        for idx, act in enumerate(actions):
            if isinstance(act, attacker_types):
                print(f"{idx}: {act}")

        print("\n=== Defender Actions ===")
        for idx, act in enumerate(actions):
            if isinstance(act, defender_types):
                print(f"{idx}: {act}")
    finally:
        env.close()