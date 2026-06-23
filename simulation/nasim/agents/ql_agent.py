"""An example Tabular, epsilon greedy Q-Learning Agent.

This agent does not use an Experience replay (see the 'ql_replay_agent.py')

It uses pytorch 1.5+ tensorboard library for logging (HINT: these dependencies
can be installed by running pip install nasim[dqn])

To run 'tiny' benchmark scenario with default settings, run the following from
the nasim/agents dir:

$ python ql_agent.py tiny

To see detailed results using tensorboard:

$ tensorboard --logdir runs/

To see available hyperparameters:

$ python ql_agent.py --help

Notes
-----

This is by no means a state of the art implementation of Tabular Q-Learning.
It is designed to be an example implementation that can be used as a reference
for building your own agents and for simple experimental comparisons.
"""
import random
from typing import Any, Dict, List, Optional, Tuple, cast
from nasim.envs.action import FlatActionSpace
from nasim.envs.environment import NASimEnv
import numpy as np
from pprint import pprint
from numpy.typing import NDArray

import nasim

try:
    from torch.utils.tensorboard import SummaryWriter # type: ignore[attr-defined]
except ImportError as e:
    from gymnasium import error
    raise error.DependencyNotInstalled(
        f"{e}. (HINT: you can install tabular_q_learning_agent dependencies "
        "by running 'pip install nasim[dqn]'.)"
    )


class TabularQFunction:
    """Tabular Q-Function """

    def __init__(self, num_actions: int) -> None:
        self.q_func: Dict[str, NDArray[np.float32]] = {}
        self.num_actions = num_actions

    def __call__(self, x: NDArray[np.float32], DEBUG: bool = False) -> NDArray[np.float32]:
        return self.forward(x, DEBUG)

    def forward(self, x: NDArray[np.float32], DEBUG: bool = False) -> NDArray[np.float32]:
        """Lấy hoặc khởi tạo mảng Q-values cho một state (observation) cụ thể.

        Phương thức này nhận vào một state (dưới dạng mảng NumPy),
        chuyển đổi nó thành một chuỗi để sử dụng làm key trong bảng Q.
        Nếu state chưa tồn tại trong bảng, nó sẽ được khởi tạo với
        Q-values bằng 0 cho tất cả các hành động. Cuối cùng, phương thức
        trả về mảng NumPy chứa các Q-values cho state đó.

        Parameters
        ----------
        x : NDArray[np.float32]
            State (observation) hiện tại, thường là một mảng NumPy 1D
            đại diện cho observation phẳng từ môi trường NASimEnv.
        DEBUG : bool, optional
            Nếu True, sẽ in cảnh báo khi trạng thái chưa tồn tại trong bảng Q (mặc định=False).

        Returns
        -------
        NDArray[np.float32]
            Một mảng NumPy 1D chứa các Q-values cho tất cả các hành động
            có thể thực hiện từ state 'x'. Kích thước của mảng này là
            'self.num_actions'.

        Raises
        ------
        TypeError
            Nếu đầu vào 'x' không phải là một np.ndarray.
        """
        # Kiểm tra kiểu dữ liệu đầu vào, đảm bảo là np.ndarray.
        # Mặc dù type hint là NDArray[np.float32], kiểm tra runtime vẫn hữu ích.
        if not isinstance(x, np.ndarray):
            raise TypeError(
                f"Expected numpy.ndarray, got {type(x)}"
            )

        # Chuyển đổi state (mảng NumPy) thành một chuỗi (string).
        # Đầu tiên, chuyển các phần tử thành kiểu int32 để đảm bảo định dạng chuỗi nhất quán
        # (ví dụ: loại bỏ '.0' nếu observation ban đầu là float).
        # Sau đó, chuyển toàn bộ mảng đã chuyển đổi thành một chuỗi duy nhất.
        # Chuỗi này sẽ được sử dụng làm key trong dictionary self.q_func.
        # '# type: ignore' được thêm vào vì mypy có thể không hoàn toàn hiểu phép gán lại x.
        x_str = str(x.astype(np.int32)) # type: ignore

        # Kiểm tra xem state (dưới dạng key string) đã tồn tại trong bảng Q chưa.
        if x_str not in self.q_func:
            # Nếu DEBUG bật, in cảnh báo khi trạng thái chưa tồn tại
            if DEBUG:
                print(f"CẢNH BÁO: Trạng thái {x_str} chưa tồn tại trong bảng Q và sẽ được khởi tạo.")
                
            # Nếu state chưa tồn tại, khởi tạo một entry mới trong bảng Q.
            # Giá trị khởi tạo là một mảng NumPy chứa các số 0.0,
            # với kích thước bằng số lượng hành động (self.num_actions) và kiểu float32.
            self.q_func[x_str] = np.zeros(self.num_actions, dtype=np.float32)

        # Trả về mảng NumPy chứa các Q-values cho state (key x_str) từ bảng Q.
        return self.q_func[x_str]

    def forward_batch(self, x_batch: List[NDArray[np.float32]]) -> NDArray[np.float32]:
        return np.asarray([self.forward(x) for x in x_batch])

    def update_batch(self, s_batch: List[NDArray[np.float32]], a_batch: List[int], delta_batch: List[float]) -> None:
        for s, a, delta in zip(s_batch, a_batch, delta_batch):
            q_vals = self.forward(s)
            q_vals[a] += delta

    def update(self, s: NDArray[np.float32], a: int, delta: float) -> None:
        q_vals = self.forward(s)
        q_vals[a] += delta

    def get_action(self, x: NDArray[np.float32]) -> int:
        return int(self.forward(x).argmax())

    def display(self) -> None:
        pprint(self.q_func)


class TabularQLearningAgent:
    """A Tabular. epsilon greedy Q-Learning Agent using Experience Replay """

    def __init__(self,
                 env: NASimEnv,
                 seed: Optional[int] = None,
                 lr: float = 0.001,
                 training_steps: int = 1000000,
                 final_epsilon: float = 0.05,
                 exploration_steps: int = 10000,
                 gamma: float = 0.99,
                 verbose: bool = True,
                 **kwargs: Any) -> None:

        # This implementation only works for flat actions
        assert env.flat_actions
        
        # Cast sang dạng FlatActionSpace
        env.action_space = cast(FlatActionSpace, env.action_space)
        
        self.verbose = verbose
        if self.verbose:
            print("\nRunning Tabular Q-Learning with config:")
            pprint(locals())

        # set seeds
        self.seed = seed
        if self.seed is not None:
            np.random.seed(self.seed)

        # envirnment setup
        self.env = env
        
        # Cast sang dạng FlatActionSpace
        self.env.action_space = cast(FlatActionSpace, self.env.action_space)

        self.num_actions = self.env.action_space.n
        self.obs_dim = self.env.observation_space.shape

        # logger setup
        self.logger = SummaryWriter() # type: ignore

        # Training related attributes
        self.lr = lr
        self.exploration_steps = exploration_steps
        self.final_epsilon = final_epsilon
        self.epsilon_schedule = np.linspace(
            1.0, self.final_epsilon, self.exploration_steps
        )
        self.discount = gamma
        self.training_steps = training_steps
        self.steps_done = 0

        # Q-Function
        self.qfunc = TabularQFunction(int(self.num_actions))

    def get_epsilon(self) -> float:
        if self.steps_done < self.exploration_steps:
            return self.epsilon_schedule[self.steps_done] # type: ignore
        return self.final_epsilon

    # >>> BƯỚC 5.1 (Cập nhật): get_egreedy_action với action_mask tùy chọn <<<
    def get_egreedy_action(self,
                           o: NDArray[np.float32],
                           epsilon: float,
                           # Đặt action_mask là Optional và mặc định là None
                           action_mask: Optional[NDArray[np.bool_]] = None
                           ) -> int:
        """Chọn hành động theo chiến lược epsilon-greedy.

        Nếu action_mask được cung cấp, chỉ chọn từ các hành động hợp lệ.
        Nếu action_mask là None, chọn từ tất cả các hành động.
        """
        # Quyết định thăm dò hay khai thác dựa trên epsilon.
        if random.random() < epsilon:
            # --- Logic Thăm dò (Exploration) ---
            # Kiểm tra xem action_mask có được cung cấp không.
            if action_mask is not None:
                # Nếu có mask, lấy các hành động hợp lệ.
                valid_action_indices = np.where(action_mask)[0]
                # Xử lý trường hợp không có hành động hợp lệ.
                if len(valid_action_indices) == 0:
                    print("Cảnh báo: Không có hành động hợp lệ nào từ mask! Chọn hành động 0.")
                    return 0 # Hoặc raise lỗi
                # Chọn ngẫu nhiên từ các hành động hợp lệ.
                action = int(random.choice(valid_action_indices))
            else:
                # Nếu không có mask, chọn ngẫu nhiên từ tất cả các hành động.
                action = random.randrange(int(self.num_actions))
        else:
            # --- Logic Khai thác (Exploitation) ---
            # Lấy Q-values cho observation hiện tại.
            q_values = self.qfunc.forward(o)
            # Kiểm tra xem action_mask có được cung cấp không.
            if action_mask is not None:
                # Nếu có mask, áp dụng mask để chọn hành động tốt nhất.
                masked_q_values = np.copy(q_values)
                # Đặt giá trị Q rất thấp cho các hành động không hợp lệ.
                masked_q_values[~action_mask] = -np.inf
                # Chọn hành động có Q-value cao nhất (đã mask).
                action = int(np.argmax(masked_q_values))
            else:
                # Nếu không có mask, chọn hành động có Q-value cao nhất từ tất cả.
                action = int(np.argmax(q_values))

        # Trả về chỉ số của hành động đã chọn.
        return action
    # >>> KẾT THÚC BƯỚC 5.1 (Cập nhật) <<<

    def optimize(self, s: NDArray[np.float32], a: int, next_s: NDArray[np.float32], r: float, done: bool) -> Tuple[float, float]:
        # get q_val for state and action performed in that state
        q_vals_raw = self.qfunc.forward(s)
        q_val: float = q_vals_raw[a]

        # get target q val = max val of next state
        target_q_val: float = self.qfunc.forward(next_s).max()
        target = r + self.discount * (1-done) * target_q_val

        # calculate error and update
        td_error = target - q_val
        td_delta = self.lr * td_error

        # optimize the model
        self.qfunc.update(s, a, td_delta)

        s_value: float = q_vals_raw.max()
        return td_error, s_value

    def train(self) -> None:
        if self.verbose:
            print("\nStarting training")

        num_episodes = 0
        training_steps_remaining = self.training_steps

        while self.steps_done < self.training_steps:
            ep_results = self.run_train_episode(training_steps_remaining)
            ep_return, ep_steps, goal = ep_results
            num_episodes += 1
            training_steps_remaining -= ep_steps

            self.logger.add_scalar("episode", num_episodes, self.steps_done) # type: ignore[no-untyped-call]
            self.logger.add_scalar( # type: ignore[no-untyped-call]
                "epsilon", self.get_epsilon(), self.steps_done
            )
            self.logger.add_scalar( # type: ignore[no-untyped-call]
                "episode_return", ep_return, self.steps_done
            )
            self.logger.add_scalar( # type: ignore[no-untyped-call]
                "episode_steps", ep_steps, self.steps_done
            )
            self.logger.add_scalar( # type: ignore[no-untyped-call]
                "episode_goal_reached", int(goal), self.steps_done
            )

            if num_episodes % 10 == 0 and self.verbose:
                print(f"\nEpisode {num_episodes}:")
                print(f"\tsteps done = {self.steps_done} / "
                      f"{self.training_steps}")
                print(f"\treturn = {ep_return}")
                print(f"\tgoal = {goal}")

        self.logger.close() # type: ignore[no-untyped-call]
        if self.verbose:
            print("Training complete")
            print(f"\nEpisode {num_episodes}:")
            print(f"\tsteps done = {self.steps_done} / {self.training_steps}")
            print(f"\treturn = {ep_return}")
            print(f"\tgoal = {goal}")

    # >>> BƯỚC 5.2: Cập nhật run_train_episode <<<
    def run_train_episode(self, step_limit: int) -> Tuple[float, int, bool]:
        s, info = self.env.reset()
        
        action_mask = info.get("action_mask")
        
        done = False
        env_step_limit_reached = False

        steps = 0
        episode_return = 0.0

        while not done and not env_step_limit_reached and steps < step_limit:
            a = self.get_egreedy_action(s, self.get_epsilon(), action_mask)

            next_s, r, done, env_step_limit_reached, info = self.env.step(a)
            next_action_mask = info.get("action_mask")
            self.steps_done += 1
            td_error, s_value = self.optimize(s, a, next_s, r, done)
            self.logger.add_scalar("td_error", td_error, self.steps_done) # type: ignore[no-untyped-call]
            self.logger.add_scalar("s_value", s_value, self.steps_done) # type: ignore[no-untyped-call]

            s = next_s
            action_mask = next_action_mask
            episode_return += r
            steps += 1

        return episode_return, steps, self.env.goal_reached()
    # >>> KẾT THÚC BƯỚC 5.2 <<<

    # >>> BƯỚC 5.3: Cập nhật run_eval_episode <<<
    def run_eval_episode(self,
                         env: Optional[NASimEnv] = None,
                         render: bool = False,
                         eval_epsilon: float = 0.05,
                         render_mode: str = "human") -> Tuple[float, int, bool]:
        if env is None:
            env = self.env
            
        # Kiểm tra xem có phải FlatActionSpace không
        if not env.flat_actions:
            raise ValueError(
                "This agent only supports flat action spaces."
            )
        
        env.action_space = cast(FlatActionSpace, env.action_space)

        original_render_mode = env.render_mode
        env.render_mode = render_mode

        s, info = env.reset()
        
        action_mask = info.get("action_mask")
        
        done = False
        env_step_limit_reached = False

        steps = 0
        episode_return = 0.0

        line_break = "="*60
        if render:
            print("\n" + line_break)
            print(f"Running EVALUATION using epsilon = {eval_epsilon:.4f}")
            print(line_break)
            env.render()
            input("Initial state. Press enter to continue..")

        while not done and not env_step_limit_reached:
            a = self.get_egreedy_action(s, eval_epsilon, action_mask)
            next_s, r, done, env_step_limit_reached, info = env.step(a)
            next_action_mask = info.get("action_mask")
            s = next_s
            action_mask = next_action_mask
            episode_return += r
            steps += 1
            if render:
                print("\n" + line_break)
                print(f"Step {steps}")
                print(line_break)
                print(f"Action Performed = {env.action_space.get_action(a)}")
                env.render()
                print(f"Reward = {r}")
                print(f"Done = {done}")
                print(f"Step limit reached = {env_step_limit_reached}")
                input("Press enter to continue..")

                if done or env_step_limit_reached:
                    print("\n" + line_break)
                    print("EPISODE FINISHED")
                    print(line_break)
                    print(f"Goal reached = {env.goal_reached()}")
                    print(f"Total steps = {steps}")
                    print(f"Total reward = {episode_return}")

        env.render_mode = original_render_mode
        return episode_return, steps, env.goal_reached()
    # >>> KẾT THÚC BƯỚC 5.3 <<<

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("env_name", type=str, help="benchmark scenario name")
    parser.add_argument("--render_eval", action="store_true",
                        help="Renders final policy")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default=0.001)")
    parser.add_argument("-t", "--training_steps", type=int, default=10000,
                        help="training steps (default=10000)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="(default=32)")
    parser.add_argument("--seed", type=int, default=0,
                        help="(default=0)")
    parser.add_argument("--replay_size", type=int, default=100000,
                        help="(default=100000)")
    parser.add_argument("--final_epsilon", type=float, default=0.05,
                        help="(default=0.05)")
    parser.add_argument("--init_epsilon", type=float, default=1.0,
                        help="(default=1.0)")
    parser.add_argument("-e", "--exploration_steps", type=int, default=10000,
                        help="(default=10000)")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="(default=0.99)")
    parser.add_argument("--quite", action="store_false",
                        help="Run in Quite mode")
    args = parser.parse_args()

    env = nasim.make_benchmark(
        args.env_name,
        args.seed,
        fully_obs=True,
        flat_actions=True,
        flat_obs=True
    )
    ql_agent = TabularQLearningAgent(
        env, verbose=args.quite, **vars(args)
    )
    ql_agent.train()
    ql_agent.run_eval_episode(render=args.render_eval)
