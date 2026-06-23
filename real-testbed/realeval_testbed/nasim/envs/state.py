from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple, Union, cast
from realeval_testbed.nasim.envs.action import Action, ActionResult
from realeval_testbed.nasim.envs.network import Network
from realeval_testbed.nasim.envs.utils import AccessLevel
import numpy as np
from numpy.typing import NDArray

from realeval_testbed.nasim.envs.host_vector import HostVector
from realeval_testbed.nasim.envs.observation import Observation

# Forward declaration để tránh circular import cho type hinting
if TYPE_CHECKING:
    from realeval_testbed.nasim.envs.network import Network
    from realeval_testbed.nasim.envs.environment import NASimEnv

class State:
    """Một trạng thái trong NASim Environment.

    Mỗi hàng trong tensor trạng thái đại diện cho trạng thái của một máy chủ 
    trong mạng. Để biết chi tiết về cách biểu diễn trạng thái của một máy chủ, 
    hãy xem :class:`HostVector`

    ...

    Thuộc tính
    ----------
    tensor : numpy.Array
        biểu diễn tensor của trạng thái mạng
    host_num_map : dict
        ánh xạ từ địa chỉ máy chủ đến số máy chủ (index) (được sử dụng
        để ánh xạ địa chỉ máy chủ đến hàng tương ứng trong tensor mạng)
    """

    def __init__(self, network_tensor: NDArray[np.float32], host_num_map: Dict[Tuple[int, int], int]):
        """Khởi tạo đối tượng State với tensor mạng và ánh xạ host.
        
        Parameters
        ----------
        network_tensor : np.ndarray[np.float32]
            biểu diễn tensor của trạng thái mạng dạng mảng 2D với kiểu dữ liệu float32,
            mỗi hàng tương ứng với một host và số cột bằng kích thước vector trạng thái
        host_num_map : Dict[Tuple[int, int], int]
            ánh xạ từ địa chỉ máy chủ (subnet_id, host_id) đến số thứ tự máy chủ
            (được sử dụng để ánh xạ địa chỉ máy chủ đến hàng tương ứng trong tensor mạng)
        """
        self.tensor = network_tensor
        self.host_num_map = host_num_map
        self._initial_services: Dict[Tuple[int, int], Dict[str, float]] = {}
        self._host_discovered_services: Dict[Tuple[int,int], Set[str]] = {}
        self._host_discovered_processes: Dict[Tuple[int,int], Set[str]] = {}

    @classmethod
    def tensorize(cls, network: "Network") -> "State":
        """Chuyển đổi mạng thành tensor để biểu diễn trạng thái.

        Phương thức này tạo ra một tensor chứa thông tin vector hóa của tất cả các host
        trong mạng. Mỗi hàng của tensor tương ứng với một host, và số cột bằng với kích thước
        vector trạng thái của host.

        Args:
            network: Đối tượng mạng chứa thông tin về các host và không gian địa chỉ

        Returns:
            Một đối tượng StateVector chứa tensor biểu diễn trạng thái và ánh xạ số host

        Chi tiết:
            - Đầu tiên, lấy host đầu tiên (1,0) để xác định kích thước vector
            - Tạo tensor rỗng với kích thước phù hợp
            - Điền thông tin vector hóa của từng host vào tensor
            - Trả về đối tượng StateVector với tensor và ánh xạ số host
        """
        h0 = network.hosts[(1, 0)]  # Lấy host đầu tiên từ network
        h0_vector = HostVector.vectorize(h0, network.address_space_bounds)  # Chuyển đổi host đầu tiên thành vector
        tensor = np.zeros( # type: ignore
            (len(network.hosts), h0_vector.state_size), # type: ignore
            dtype=np.float32
        )
        
        for host_addr, host in network.hosts.items():  # Duyệt qua từng host trong network
            host_num = network.host_num_map[host_addr]  # Lấy số thứ tự (index) của host từ map
            HostVector.vectorize(
                host, network.address_space_bounds, tensor[host_num]  # Chuyển đổi host thành vector và lưu vào tensor
            )
        return cls(tensor, network.host_num_map)  # Trả về đối tượng State mới với tensor và host_num_map

    @classmethod
    def generate_initial_state(cls, network: "Network") -> "State":
        cls.reset()
        state = cls.tensorize(network)
        # Lưu lại trạng thái dịch vụ ban đầu cho mỗi host
        state._initial_services = {
            host_addr: state.get_host(host_addr).services.copy()
            for host_addr in network.hosts
        }
        return network.reset(state)

    @classmethod
    def generate_random_initial_state(cls, network: "Network") -> "State":
        h0 = network.hosts[(1, 0)]
        h0_vector = HostVector.vectorize_random(
            h0, network.address_space_bounds
        )
        tensor = np.zeros( # type: ignore
            (len(network.hosts), h0_vector.state_size), # type: ignore
            dtype=np.float32
        )
        for host_addr, host in network.hosts.items():
            host_num = network.host_num_map[host_addr]
            HostVector.vectorize_random(
                host, network.address_space_bounds, tensor[host_num]
            )
        state = cls(tensor, network.host_num_map)
        # ensure host state set correctly
        return network.reset(state)

    @classmethod
    def from_numpy(cls, s_array: NDArray[np.float32], state_shape: Tuple[int, ...], host_num_map: Dict[Tuple[int, int], int]) -> "State":
        if s_array.shape != state_shape:
            s_array = s_array.reshape(state_shape)
        return State(s_array, host_num_map)

    @classmethod
    def reset(cls) -> None:
        """Reset any class attributes for state """
        HostVector.reset()

    @property
    def hosts(self) -> List[Tuple[Tuple[int, int], HostVector]]:
        hosts: List[Tuple[Tuple[int, int], HostVector]] = []
        for host_addr in self.host_num_map:
            hosts.append((host_addr, self.get_host(host_addr)))
        return hosts

    def copy(self) -> "State":
        new_tensor = np.copy(self.tensor)
        return State(new_tensor, self.host_num_map)

    def get_initial_observation(self, fully_obs: bool) -> Observation:
        """Lấy quan sát ban đầu của mạng.
    
        Parameters
        ----------
        fully_obs : bool
            Chế độ quan sát của môi trường (True: quan sát đầy đủ, False: quan sát một phần)
    
        Returns
        -------
        Observation
            Đối tượng observation chứa thông tin quan sát ban đầu
        """
        # Tạo đối tượng Observation trống với kích thước bằng với trạng thái hiện tại
        obs = Observation(self.shape())
        
        # Nếu là chế độ quan sát đầy đủ (fully observable)
        if fully_obs:
            # Điền toàn bộ thông tin từ trạng thái hiện tại vào observation
            # Agent sẽ biết được tất cả thông tin về mạng, bao gồm các máy chưa khám phá
            obs.from_state(self)
            return obs
    
        # Nếu là chế độ quan sát một phần (partially observable)
        # Chỉ điền thông tin của các máy chủ có thể tiếp cận (reachable)
        for host_addr, host in self.hosts:
            # Bỏ qua các máy chủ không thể tiếp cận
            if not host.reachable:
                continue
            
            # Chỉ lấy thông tin cơ bản: địa chỉ, khả năng tiếp cận, và trạng thái đã khám phá
            # Agent chỉ biết về các máy chủ có sẵn ban đầu, thông thường chỉ là máy chủ bắt đầu
            host_obs = host.observe(address=True,
                                    reachable=True,
                                    discovered=True)
            
            # Lấy chỉ mục của host trong tensor và cập nhật thông tin vào observation
            host_idx = self.get_host_idx(host_addr)
            obs.update_from_host(host_idx, host_obs)
        
        return obs

    def get_observation(
            self,
            action: Optional[Action] = None,           # Comment tiếng Việt: hành động vừa thực thi, có thể None
            action_result: Optional[ActionResult] = None,  # Comment tiếng Việt: kết quả của hành động, có thể None
            fully_obs: Optional[bool] = False,          # Comment tiếng Việt: quan sát đầy đủ hay không
            is_defender: Optional[bool] = False,         # Comment tiếng Việt: chế độ quan sát defender hay attacker
        ) -> Observation:
        """Get observation given last action and action result

        Parameters
        ----------
        action : Action
            last action performed
        action_result : ActionResult
            observation from performing action
        fully_obs : bool
            whether problem is fully observable or not
        is_defender : bool, optional
            whether the agent is a defender, by default False

        Returns
        -------
        Observation
            an observation object
        """
        from .environment import get_current_environment_instance
        obs = Observation(self.shape())
        
        if action_result:
            obs.from_action_result(action_result)
        
        current_env = get_current_environment_instance()
        
        # Nếu là defender, cung cấp thông tin đầy đủ trừ những trường dành riêng cho attacker
        if is_defender:
            # Cập nhật từng host trong observation để loại bỏ thông tin chỉ dành cho attacker
            for host_addr in self.host_num_map:
                host_idx = self.get_host_idx(host_addr)
                host_vec = self.get_host(host_addr) # host_vec is HostVector
                
                defender_host_obs = host_vec.observe(
                    address=True,
                    # Defender's view of compromised, reachable, discovered might be indirect (e.g., through alerts)
                    # For simplicity here, we are not showing these directly unless via alerts.
                    # The host.observe parameters for these are False by default if not specified.
                    compromised=False, # Defender doesn't directly see this unless through other means
                    reachable=False,   # Defender doesn't directly see this unless through other means
                    discovered=False,  # Defender doesn't directly see this unless through other means
                    value=True,
                    discovery_value=True,
                    services=True,
                    os=True,
                    processes=True, # Defender might see processes if they have access/tools
                    access=False,   # Defender doesn't see attacker's access level
                    monitoring=True, # Defender sees monitoring status
                    decoy_services=True, # Defender sees decoy status
                    alert_first_ip=True,
                    alert_second_ip=True,
                    alert_third_ip=True,  # ADDED
                    alert_fourth_ip=True, # ADDED
                    alert_fifth_ip=True,  # ADDED
                    is_attacker=False
                )
                obs.update_from_host(host_idx, defender_host_obs)
            return obs
            
        # Xử lý cho attacker như cũ
        if fully_obs:
            obs.from_state(self)
            return obs
        
        if current_env and current_env.last_attacker_obs:
            obs.tensor[:obs.aux_row] = np.copy(current_env.last_attacker_obs.tensor[:obs.aux_row])
            
        # Đây là logic cho trường hợp attacker bị blocked từ đối thủ
        if action_result is None or action is None:
            # Chỉ update các trường mà attacker luôn biết (dành cho trường hợp bị block từ đối thủ - update cho tất cả các host)
            base_obs_kwargs_attacker = dict(
                address=True, compromised=True, reachable=True, discovered=True,
                access=True, # Attacker knows their own access
                value=False, # Revealed on exploit
                discovery_value=False, # Revealed on scan
                services=False, # Revealed on scan
                processes=False, # Revealed on scan
                os=False, # Revealed on scan
                monitoring=False, # Attacker doesn't see monitoring status directly
                decoy_services=False, # Attacker might see decoys as real (handled by host.observe with is_attacker=True)
                alert_first_ip=False, alert_second_ip=False,
                alert_third_ip=False, alert_fourth_ip=False, alert_fifth_ip=False,
                is_attacker=True
            )
            
            for host_addr_loop in self.host_num_map:
                h_idx = self.get_host_idx(host_addr_loop)
                h_vec = self.get_host(host_addr_loop)
                # Update only if the host is discovered or reachable by attacker logic
                # The host.observe method applies the partial observability rules
                # current_host_tensor is from the potentially stale self.last_attacker_obs
                updated_host_obs = h_vec.observe(current_observation=obs.tensor[h_idx], **base_obs_kwargs_attacker)
                obs.update_from_host(h_idx, updated_host_obs)
            return obs
            
        if action.is_noop():
            return obs

        if not action_result.success:
            return obs

        # for attacker -> target is tuple
        if not isinstance(action.target, tuple):
            # Nếu action.target không phải là tuple, raise TypeError để báo lỗi rõ ràng
            raise TypeError(
                f"Expected action.target to be a tuple[int, int], but got {type(action.target)}"
            )

        t_idx, t_host = self.get_host_and_idx(action.target)
        obs_kwargs = dict(
            address=True,
            compromised=True, # Assumes attacker knows if their action compromised
            reachable=True,   # If action succeeded, target was reachable
            discovered=True,  # If action succeeded, target is discovered
            value=False,      # Default to False, specific actions set to True
            discovery_value=False, # Default to False
            services=False,   # Default to False
            processes=False,  # Default to False
            os=False,         # Default to False
            access=True,      # Attacker knows their access level on the target
            monitoring=False, # Attacker does not see monitoring status
            decoy_services=False, # Attacker sees decoys as real services (handled by host.observe)
            alert_first_ip=False, 
            alert_second_ip=False,
            alert_third_ip=False, # ADDED
            alert_fourth_ip=False,# ADDED
            alert_fifth_ip=False, # ADDED
            is_attacker=True
        )

        if action.is_exploit():
            # exploit action, so get all observations for host
            obs_kwargs["compromised"] = True
            obs_kwargs["services"] = True
            obs_kwargs["os"] = True
            obs_kwargs["access"] = True
            obs_kwargs["value"] = True
        elif action.is_privilege_escalation():
            obs_kwargs["compromised"] = True
            obs_kwargs["services"] = True
            obs_kwargs["os"] = True
            obs_kwargs["access"] = True
            obs_kwargs["value"] = True
        elif action.is_service_scan():
            obs_kwargs["services"] = True
        elif action.is_os_scan():
            obs_kwargs["os"] = True
        elif action.is_process_scan():
            obs_kwargs["processes"] = True
            obs_kwargs["access"] = True
        elif action.is_subnet_scan():
            for host_addr in action_result.discovered:
                discovered = action_result.discovered[host_addr]
                if not discovered:
                    continue
                d_idx, d_host = self.get_host_and_idx(host_addr)
                # Sử dụng get để tránh KeyError nếu newly_discovered không chứa host_addr
                obs_kwargs["discovered"] = action_result.newly_discovered.get(host_addr, False)
                d_obs = d_host.observe(
                    current_observation=obs.tensor[d_idx],
                    **obs_kwargs
                )
                obs.update_from_host(d_idx, d_obs)
            # this is for target host (where scan was performed on)
            obs_kwargs["compromised"] = True
        else:
            raise NotImplementedError(f"Action {action} not implemented")
        
        target_obs = t_host.observe(
            current_observation=obs.tensor[t_idx],
            **obs_kwargs)
        
        obs.update_from_host(t_idx, target_obs)
        return obs

    def shape_flat(self) -> Tuple[int, ...]:
        return self.numpy_flat().shape

    def shape(self) -> Tuple[int, int]:
        """Lấy shape (kích thước các chiều) của tensor trạng thái mạng."""
        # Giả sử network_tensor luôn là 2D
        shape_tuple = self.tensor.shape
        assert len(shape_tuple) == 2, "Network tensor shape is not 2D"
        return cast(Tuple[int, int], shape_tuple) # Dùng cast để chắc chắn

    def numpy_flat(self) -> NDArray[np.float32]:
        return self.tensor.flatten()

    def numpy(self) -> NDArray[np.float32]:
        return self.tensor

    def update_host(self, host_addr: Tuple[int, int], host_vector: HostVector) -> None:
        host_idx = self.host_num_map[host_addr]
        self.tensor[host_idx] = host_vector.vector
        self.hosts[host_idx] = (host_addr, host_vector)
        

    def get_host(self, host_addr: Tuple[int, int]) -> HostVector:
        host_idx = self.host_num_map[host_addr]
        return HostVector(self.tensor[host_idx])

    def get_host_idx(self, host_addr: Tuple[int, int]) -> int:
        return self.host_num_map[host_addr]

    def get_host_and_idx(self, host_addr: Tuple[int, int]) -> Tuple[int, HostVector]:
        host_idx = self.host_num_map[host_addr]
        return host_idx, HostVector(self.tensor[host_idx])

    def host_reachable(self, host_addr: Tuple[int, int]) -> float:
        return self.get_host(host_addr).reachable

    def host_compromised(self, host_addr: Tuple[int, int]) -> int:
        return self.get_host(host_addr).compromised

    def host_discovered(self, host_addr: Tuple[int, int]) -> float:
        return self.get_host(host_addr).discovered

    def host_has_access(self, host_addr: Tuple[int, int], access_level: AccessLevel) -> bool:
        return self.get_host(host_addr).access >= access_level

    def set_host_compromised(self, host_addr: Tuple[int, int]) -> None:
        self.get_host(host_addr).compromised = True

    def set_host_reachable(self, host_addr: Tuple[int, int]) -> None:
        self.get_host(host_addr).reachable = True

    def set_host_discovered(self, host_addr: Tuple[int, int]) -> None:
        self.get_host(host_addr).discovered = True

    # def get_host_value(self, host_address) -> float:
    #     return self.hosts[host_address].get_value() # NOTE: Hàm này có vẻ dùng không đúng cách

    def host_is_running_service(self, host_addr: Tuple[int, int], service: str) -> bool:
        return self.get_host(host_addr).is_running_service(service)

    def host_is_running_os(self, host_addr: Tuple[int, int], os: str) -> bool:
        return self.get_host(host_addr).is_running_os(os)

    def get_total_host_value(self) -> float:
        total_value: float = 0.0
        for host_addr in self.host_num_map:
            host = self.get_host(host_addr)
            total_value += host.value
        return total_value

    def state_size(self) -> int:
        return self.tensor.size

    def get_readable(self) -> List[Dict[str, Union[float, Tuple[int, int], int, bool, AccessLevel, str]]]:
        host_obs = []
        for host_addr in self.host_num_map:
            host = self.get_host(host_addr)
            readable_dict = host.readable()
            host_obs.append(readable_dict)
        return host_obs

    def __str__(self) -> str:
        output = "\n--- State ---\n"
        output += "Hosts:\n"
        for host in self.hosts:
            output += str(host) + "\n"
        return output

    def __hash__(self) -> int:
        return hash(str(self.tensor))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, State):
            return False
        return np.array_equal(self.tensor, other.tensor)

    def get_disabled_services_count(self) -> int:
        """Đếm tổng số dịch vụ bị tắt so với ban đầu."""
        disabled_count = 0
        for host_addr, host_vector in self.hosts:
            current_services = host_vector.services
            # Lấy trạng thái ban đầu (nếu có)
            initial_services = self._initial_services.get(host_addr, {})
            for service_name, service_status in current_services.items():
                # Chỉ đếm khi ban đầu dịch vụ chạy (1.0) nhưng nay đã tắt (0.0)
                if initial_services.get(service_name, 0.0) == 1.0 and service_status == 0.0:
                    disabled_count += 1
        return disabled_count

    def idx_to_host(self, idx: int) -> Tuple[int, int]:
        """Get host address by its index in the state tensor."""
        # Lặp qua host_num_map để tìm địa chỉ tương ứng với index
        for addr, i in self.host_num_map.items():
            if i == idx:
                return addr
        # Nếu không tìm thấy thì báo lỗi
        raise KeyError(f"No host with index {idx}")
    
    def service_discovered(self, target: Tuple[int,int], service: str) -> bool:
        return service in self._host_discovered_services.get(target, set())

    def process_discovered(self, target: Tuple[int,int], process: str) -> bool:
        return process in self._host_discovered_processes.get(target, set())
