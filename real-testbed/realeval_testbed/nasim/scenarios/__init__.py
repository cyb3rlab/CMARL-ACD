from typing import Any, Optional, cast
from realeval_testbed.nasim.scenarios.utils import INTERNET
from typing import TYPE_CHECKING

# Kiểm tra kiểu tĩnh, chỉ import khi kiểm tra kiểu tĩnh
if TYPE_CHECKING:
    from realeval_testbed.nasim.scenarios.scenario import Scenario
from realeval_testbed.nasim.scenarios.loader import ScenarioLoader
from realeval_testbed.nasim.scenarios.generator import ScenarioGenerator
import realeval_testbed.nasim.scenarios.benchmark as benchmark


def make_benchmark_scenario(scenario_name: str, seed: Optional[int] = None) -> "Scenario":
    """Generate or Load a benchmark Scenario.

    Parameters
    ----------
    scenario_name : str
        the name of the benchmark environment
    seed : int, optional
        random seed to use to generate environment (default=None)

    Returns
    -------
    Scenario
        a new scenario instance

    Raises
    ------
    NotImplementederror
        if scenario_name does no match any implemented benchmark scenarios.
    """
    if scenario_name in benchmark.AVAIL_GEN_BENCHMARKS: # type: ignore[attr-defined]
        params = benchmark.AVAIL_GEN_BENCHMARKS[scenario_name] # type: ignore[attr-defined]
        params['seed'] = seed
        return generate_scenario(**params) # type: ignore
    elif scenario_name in benchmark.AVAIL_STATIC_BENCHMARKS: # type: ignore[attr-defined]
        scenario_def = benchmark.AVAIL_STATIC_BENCHMARKS[scenario_name] # type: ignore[attr-defined]
        return load_scenario(scenario_def["file"], name=scenario_name) # type: ignore
    else:
        raise NotImplementedError(
            f"Benchmark scenario '{scenario_name}' not available."
            f"Available scenarios are: {benchmark.AVAIL_BENCHMARKS}"
        )


def generate_scenario(num_hosts: int, num_services: int, **params: Any) -> "Scenario":
    """Generate Scenario from network parameters.

    Parameters
    ----------
    num_hosts : int
        number of hosts to include in network (minimum is 3)
    num_services : int
        number of services to use in environment (minimum is 1)
    params : dict, optional
        generator params (see :class:`ScenarioGenertor` for full list)

    Returns
    -------
    Scenario
        a new scenario object
    """
    generator = ScenarioGenerator()
    return generator.generate(num_hosts, num_services, **params)


def load_scenario(path: str, name: Optional[str] = None) -> "Scenario":
    """Load NASim Environment from a .yaml scenario file.

    Parameters
    ----------
    path : str
        path to the .yaml scenario file
    name : str, optional
        the scenarios name, if None name will be generated from path
        (default=None)

    Returns
    -------
    Scenario
        a new scenario object
    """
    loader = ScenarioLoader()
    return loader.load(path, name=name)


def get_scenario_max(scenario_name: str) -> Optional[float]:
    if scenario_name in benchmark.AVAIL_GEN_BENCHMARKS: # type: ignore[attr-defined]
        max_score_value = benchmark.AVAIL_GEN_BENCHMARKS[scenario_name]["max_score"] # type: ignore[attr-defined]
        return cast(Optional[float], max_score_value)
    elif scenario_name in benchmark.AVAIL_STATIC_BENCHMARKS:
        max_score_value = benchmark.AVAIL_STATIC_BENCHMARKS[scenario_name]["max_score"] # type: ignore[attr-defined, assignment]
        return cast(Optional[float], max_score_value)
    return None
