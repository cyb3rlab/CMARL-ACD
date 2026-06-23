from typing import Optional, Union
from realeval_testbed.nasim.envs.environment import NASimEnv
from realeval_testbed.nasim.scenarios.scenario import Scenario  # Import Scenario trực tiếp từ file định nghĩa
from realeval_testbed.nasim.scenarios import make_benchmark_scenario # make_benchmark_scenario vẫn có thể được import từ __init__.py



class NASimGymEnv(NASimEnv):
    """A wrapper around the NASimEnv compatible with gymnasium.make()

    See nasim.NASimEnv for details.
    """

    def __init__(self,
                 scenario: Union[str, Scenario],
                 fully_obs: bool = False,
                 flat_actions: bool = True,
                 flat_obs: bool = True,
                 render_mode: Optional[str] = None) -> None:
        """
        Parameters
        ----------
        scenario : str or or nasim.scenarios.Scenario
            either the name of benchmark environment (str) or a nasim Scenario
            instance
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
        """
        if not isinstance(scenario, Scenario):
            scenario = make_benchmark_scenario(scenario)
        super().__init__(scenario,
                         fully_obs=fully_obs,
                         flat_actions=flat_actions,
                         flat_obs=flat_obs,
                         render_mode=render_mode)
