from typing import Any, Dict, Optional
import gymnasium as gym
from gymnasium.envs.registration import register

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from realeval_testbed.nasim.scenarios.scenario import Scenario
    from realeval_testbed.tool_executors.attacker_tool_executor import AttackerToolExecutor
    from realeval_testbed.tool_executors.defender_tool_executor import DefenderToolExecutor
from realeval_testbed.nasim.envs import NASimEnv # type: ignore[attr-defined]
from realeval_testbed.nasim.scenarios.benchmark import AVAIL_BENCHMARKS
from realeval_testbed.nasim.scenarios import \
    make_benchmark_scenario, load_scenario, generate_scenario


__all__ = ['make_benchmark', 'load', 'generate', 'make_benchmark_senario_from_name']


def make_benchmark(scenario_name: str,
                seed: Optional[int] = None,
                fully_obs: bool = False,
                flat_actions: bool = True,
                flat_obs: bool = True,
                render_mode: Optional[str] = None,
                penalty_defender_blocks_wrongly: float = 40,
                r_max_penalty_time: float = 20,
                attacker_executor: Optional["AttackerToolExecutor"] = None,
                defender_executor: Optional["DefenderToolExecutor"] = None,
                ) -> NASimEnv: # type: ignore
    """Make a new benchmark NASim environment.

    Parameters
    ----------
    scenario_name : str
        the name of the benchmark environment
    seed : int, optional
        random seed to use to generate environment (default=None)
    fully_obs : bool, optional
        the observability mode of environment, if True then uses fully
        observable mode, otherwise partially observable (default=False)
    flat_actions : bool, optional
        if true then uses a flat action space, otherwise will use
        parameterised action space (default=True).
    flat_obs : bool, optional
        if true then uses a 1D observation space. If False
        will use a 2D observation space (default=True)
    render_mode : str, optional
            The render mode to use for the environment.

    Returns
    -------
    NASimEnv
        a new environment instance

    Raises
    ------
    NotImplementederror
        if scenario_name does no match any implemented benchmark scenarios.
    """
    # Tạo executors mặc định nếu không được cung cấp
    if attacker_executor is None:
        from realeval_testbed.tool_executors.attacker_tool_executor import AttackerToolExecutor
        from realeval_testbed.config.simulation_config import VICTIM_VMS_MAPPING, NASIM_SUBNET_RANGES_MAPPING
        attacker_executor = AttackerToolExecutor(
            victim_vms_mapping=VICTIM_VMS_MAPPING,
            subnet_ranges_map=NASIM_SUBNET_RANGES_MAPPING
        )
    
    if defender_executor is None:
        from realeval_testbed.tool_executors.defender_tool_executor import DefenderToolExecutor
        from realeval_testbed.config.simulation_config import VICTIM_VMS_MAPPING, VICTIM_VM_CREDENTIALS
        defender_executor = DefenderToolExecutor(
            victim_vms_mapping=VICTIM_VMS_MAPPING,
            victim_vms_credentials=VICTIM_VM_CREDENTIALS
        )
    
    env_kwargs = {
                    "attacker_executor": attacker_executor,
                    "defender_executor": defender_executor,
                    "fully_obs": fully_obs,
                    "flat_actions": flat_actions,
                    "flat_obs": flat_obs,
                    "render_mode": render_mode,
                    "penalty_defender_blocks_wrongly": penalty_defender_blocks_wrongly,
                    "r_max_penalty_time": r_max_penalty_time
                }
    scenario = make_benchmark_scenario(scenario_name, seed)
    return NASimEnv(scenario, **env_kwargs) # type: ignore

def make_benchmark_senario_from_name(scenario_name: str,
                ) -> "Scenario":
    """Make a new benchmark NASim environment.

    Parameters
    ----------
    scenario_name : str
        the name of the benchmark environment
    seed : int, optional
        random seed to use to generate environment (default=None)
    fully_obs : bool, optional
        the observability mode of environment, if True then uses fully
        observable mode, otherwise partially observable (default=False)
    flat_actions : bool, optional
        if true then uses a flat action space, otherwise will use
        parameterised action space (default=True).
    flat_obs : bool, optional
        if true then uses a 1D observation space. If False
        will use a 2D observation space (default=True)
    render_mode : str, optional
            The render mode to use for the environment.

    Returns
    -------
    NASimEnv
        a new environment instance

    Raises
    ------
    NotImplementederror
        if scenario_name does no match any implemented benchmark scenarios.
    """
    scenario = make_benchmark_scenario(scenario_name)
    return scenario

def load(path: str,
         fully_obs: bool = False,
         flat_actions: bool = True,
         flat_obs: bool = True,
         name: Optional[str] = None,
         render_mode: Optional[str] = None) -> NASimEnv:
    """Load NASim Environment from a .yaml scenario file.

    Parameters
    ----------
    path : str
        path to the .yaml scenario file
    fully_obs : bool, optional
        The observability mode of environment, if True then uses fully
        observable mode, otherwise partially observable (default=False)
    flat_actions : bool, optional
        if true then uses a flat action space, otherwise will use
        parameterised action space (default=True).
    flat_obs : bool, optional
        if true then uses a 1D observation space. If False
        will use a 2D observation space (default=True)
    name : str, optional
        the scenarios name, if None name will be generated from path
        (default=None)
    render_mode : str, optional
            The render mode to use for the environment.

    Returns
    -------
    NASimEnv
        a new environment object
    """
    env_kwargs = {"fully_obs": fully_obs,
                  "flat_actions": flat_actions,
                  "flat_obs": flat_obs,
                  "render_mode": render_mode}
    scenario = load_scenario(path, name=name)
    return NASimEnv(scenario, **env_kwargs) # type: ignore


def generate(num_hosts: int,
             num_services: int,
             fully_obs: bool = False,
             flat_actions: bool = True,
             flat_obs: bool = True,
             render_mode: Optional[str] = None,
             **params: Any) -> NASimEnv:
    """Construct Environment from an auto generated network.

    Parameters
    ----------
    num_hosts : int
        number of hosts to include in network (minimum is 3)
    num_services : int
        number of services to use in environment (minimum is 1)
    fully_obs : bool, optional
        The observability mode of environment, if True then uses fully
        observable mode, otherwise partially observable (default=False)
    flat_actions : bool, optional
        if true then uses a flat action space, otherwise will use
        parameterised action space (default=True).
    flat_obs : bool, optional
        if true then uses a 1D observation space. If False
        will use a 2D observation space (default=True)
    render_mode : str, optional
            The render mode to use for the environment.
    params : dict, optional
        generator params (see :class:`ScenarioGenertor` for full list)

    Returns
    -------
    NASimEnv
        a new environment object
    """
    env_kwargs = {"fully_obs": fully_obs,
                  "flat_actions": flat_actions,
                  "flat_obs": flat_obs,
                  "render_mode": render_mode}
    scenario = generate_scenario(num_hosts, num_services, **params)
    return NASimEnv(scenario, **env_kwargs) # type: ignore


def _register(id: str, entry_point: str, kwargs: Dict[str, Any], nondeterministic: bool, force: bool = True) -> None:
    """Registers NASim as a Gymnasium Environment.

    Handles issues with re-registering gym environments.
    """
    if id in gym.envs.registry: # type: ignore
        if not force:
            return
        del gym.envs.registry[id] # type: ignore
    register(
        id=id,
        entry_point=entry_point,
        kwargs=kwargs,
        nondeterministic=nondeterministic
    )


for benchmark in AVAIL_BENCHMARKS:
    # PO - partially observable
    # 2D - use 2D Obs
    # VA - use param actions
    # tiny should yield Tiny and tiny-small should yield TinySmall
    for fully_obs in [True, False]:
        name = ''.join([g.capitalize() for g in benchmark.split("-")])
        if not fully_obs:
            name = f"{name}PO"

        _register(
            id=f"{name}-v0",
            entry_point='nasim.envs:NASimGymEnv',
            kwargs={
                "scenario": benchmark,
                "fully_obs": fully_obs,
                "flat_actions": True,
                "flat_obs": True
            },
            nondeterministic=True
        )

        _register(
            id=f"{name}2D-v0",
            entry_point='nasim.envs:NASimGymEnv',
            kwargs={
                "scenario": benchmark,
                "fully_obs": fully_obs,
                "flat_actions": True,
                "flat_obs": False
            },
            nondeterministic=True
        )

        _register(
            id=f"{name}VA-v0",
            entry_point='nasim.envs:NASimGymEnv',
            kwargs={
                "scenario": benchmark,
                "fully_obs": fully_obs,
                "flat_actions": False,
                "flat_obs": True
            },
            nondeterministic=True
        )

        _register(
            id=f"{name}2DVA-v0",
            entry_point='nasim.envs:NASimGymEnv',
            kwargs={
                "scenario": benchmark,
                "fully_obs": fully_obs,
                "flat_actions": False,
                "flat_obs": False
            },
            nondeterministic=True
        )

__version__ = "0.12.0"
