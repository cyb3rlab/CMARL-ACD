# mypy: disable-error-code="unused-ignore"
import math
from pprint import pprint
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union, cast

if TYPE_CHECKING:
    from realeval_testbed.nasim.scenarios.generator import ScenarioDict, ExploitConfig, PrivescConfig
from realeval_testbed.nasim.scenarios.host import Host
import realeval_testbed.nasim.scenarios.utils as u


class Scenario:
    
    _e_map: Union[Dict[str, Dict[str, Dict[str, Union[str, int, float]]]], None]
    _pe_map : Union[Dict[str, Dict[str, Dict[str, Union[str, int, float]]]], None]

    def __init__(self, scenario_dict: "ScenarioDict", name: Optional[str]=None, generated: bool = False):
        """Khởi tạo đối tượng Scenario để quản lý kịch bản mô phỏng tấn công mạng.
        
        Constructor này thiết lập các thuộc tính cơ bản cho kịch bản, bao gồm
        thông tin cấu hình và bản đồ ánh xạ giữa địa chỉ máy chủ và chỉ số của chúng.
        
        Parameters
        ----------
        scenario_dict : dict
            Từ điển chứa toàn bộ thông tin cấu hình kịch bản (topology, services, exploits,...)
        name : str, optional
            Tên của kịch bản (mặc định là None)
        generated : bool, optional
            Cờ đánh dấu kịch bản được tạo tự động hay không (mặc định là False)
        """
        # Lưu trữ từ điển chứa toàn bộ thông tin cấu hình kịch bản
        self.scenario_dict = scenario_dict
        # Lưu tên kịch bản
        self.name = name
        # Đánh dấu kịch bản được tạo tự động hay được định nghĩa sẵn
        self.generated = generated
        
        # Cache cho bản đồ exploit và privilege escalation
        # Sẽ được khởi tạo khi truy cập lần đầu thông qua các property
        self._e_map = None
        self._pe_map = None
    
        # Tạo ánh xạ từ địa chỉ máy chủ (subnet, host) đến chỉ số của máy chủ đó
        # Được sử dụng để đảm bảo vị trí nhất quán của các máy chủ trong ma trận trạng thái và quan sát
        self.host_num_map = {}
        
        for host_num, host_addr in enumerate(self.hosts):
            self.host_num_map[host_addr] = host_num

    @property
    def step_limit(self) -> int:
        # Nếu như là None thì là raise exception
        stepLimit = self.scenario_dict.get(u.STEP_LIMIT)
        if stepLimit is None:
            raise Exception(
                "Step limit not set. Please set the step limit in the scenario file."
            )
        # Kiểm tra xem có phải là int không, nếu không phải int thì raise exception
        if not isinstance(stepLimit, int):
            raise Exception(
                "Step limit must be an integer. Please set the step limit in the scenario file."
            )
        return stepLimit

    @property
    def services(self) -> List[str]:
        # Kiểm tra xem có phải là List[str] không?
        services = self.scenario_dict.get(u.SERVICES, [])
        if not isinstance(services, list):
            raise Exception(
                "Services must be a list. Please set the services in the scenario file."
            )
        return services

    @property
    def num_services(self) -> int:
        return len(self.services)

    @property
    def os(self) -> List[str]:
        # Kiểm tra xem có phải là List[str] không?
        os = self.scenario_dict.get(u.OS, [])
        if not isinstance(os, list):
            raise Exception(
                "OS must be a list. Please set the OS in the scenario file."
            )
        return os

    @property
    def num_os(self) -> int:
        return len(self.os)

    @property
    def processes(self) -> List[str]:
        # Sử dụng .get() để trả về từ điển trống nếu khóa PROCESSES không tồn tại
        # Kiểm tra xem có phải là List[str] không?
        processes = self.scenario_dict.get(u.PROCESSES, [])
        if not isinstance(processes, list):
            raise Exception(
                "Processes must be a list. Please set the processes in the scenario file."
            )
        return processes
    
    @property
    def num_processes(self) -> int:
        return len(self.processes)
    
    @property
    def access_levels(self) -> int:
        return u.ROOT_ACCESS
    
    @property
    def exploits(self) -> Dict[str, "ExploitConfig"]:
        # Sử dụng .get() để trả về từ điển trống nếu khóa EXPLOITS không tồn tại
        return self.scenario_dict.get(u.EXPLOITS, {}) # type: ignore
    
    @property
    def privescs(self) -> Dict[str, "PrivescConfig"]:
        # Sử dụng .get() để trả về từ điển trống nếu khóa PRIVESCS không tồn tại
        return self.scenario_dict.get(u.PRIVESCS, {}) # type: ignore

    @property
    def exploit_map(self) -> Dict[str, Dict[str, Dict[str, Union[str, int, float]]]]:
        """A nested dictionary for all exploits in scenario.

        I.e. {service_name: {
                 os_name: {
                     name: e_name,
                     cost: e_cost,
                     prob: e_prob,
                     access: e_access
                 }
             }
        """
        if self._e_map is None:
            e_map: Dict[str, Dict[str, Dict[str, Union[str, int, float]]]] = {}
            for e_name, e_def in self.exploits.items():
                srv_name = e_def[u.EXPLOIT_SERVICE] # type: ignore
                if srv_name not in e_map:
                    e_map[srv_name] = {}
                srv_map = e_map[srv_name]

                os = e_def[u.EXPLOIT_OS] # type: ignore
                if os not in srv_map:
                    srv_map[os] = { # type: ignore
                        "name": e_name,
                        u.EXPLOIT_SERVICE: srv_name,
                        u.EXPLOIT_OS: os,
                        u.EXPLOIT_COST: e_def[u.EXPLOIT_COST], # type: ignore
                        u.EXPLOIT_PROB: e_def[u.EXPLOIT_PROB], # type: ignore
                        u.EXPLOIT_ACCESS: e_def[u.EXPLOIT_ACCESS] # type: ignore
                    }
            self._e_map = e_map
        return self._e_map

    @property
    def privesc_map(self) -> Dict[str, Dict[str, Dict[str, Union[str, int, float]]]]:
        """A nested dictionary for all privilege escalation actions in scenario.

        I.e. {process_name: {
                 os_name: {
                     name: pe_name,
                     cost: pe_cost,
                     prob: pe_prob,
                     access: pe_access
                 }
             }
        """
        if self._pe_map is None:
            pe_map: Dict[str, Dict[str, Dict[str, Union[str, int, float]]]] = {}
            for pe_name, pe_def in self.privescs.items():
                proc_name = pe_def[u.PRIVESC_PROCESS] # type: ignore
                if proc_name not in pe_map:
                    pe_map[proc_name] = {}
                proc_map = pe_map[proc_name]

                os = pe_def[u.PRIVESC_OS] # type: ignore
                if os not in proc_map:
                    proc_map[os] = { # type: ignore
                        "name": pe_name,
                        u.PRIVESC_PROCESS: proc_name,
                        u.PRIVESC_OS: os,
                        u.PRIVESC_COST: pe_def[u.PRIVESC_COST], # type: ignore
                        u.PRIVESC_PROB: pe_def[u.PRIVESC_PROB], # type: ignore
                        u.PRIVESC_ACCESS: pe_def[u.PRIVESC_ACCESS] # type: ignore
                    }
            self._pe_map = pe_map
        return self._pe_map

    @property
    def subnets(self) -> List[int]:
        # Lấy subnets từ scenario_dict, nếu không có thì trả về list rỗng
        subnets = self.scenario_dict.get(u.SUBNETS, [])
        # Ép kiểu về List[int] để đảm bảo đúng type hint
        return cast(List[int], subnets)
    
    @property
    def topology(self) -> List[List[float]]:
        # Lấy topology từ scenario_dict
        topology = self.scenario_dict.get(u.TOPOLOGY)
        if topology is None:
            raise Exception(
                "Topology not set. Please set the topology in the scenario file."
            )
        # Ép kiểu topology về List[List[float]] để Mypy không báo lỗi
        return cast(List[List[float]], topology)
    
    @property
    def sensitive_hosts(self) -> Dict[Tuple[int, int], float]:
        # Lấy dữ liệu từ scenario_dict, nếu không có thì trả về dict rỗng
        sensitive_hosts = self.scenario_dict.get(u.SENSITIVE_HOSTS, {})
        # Ép kiểu về Dict[Tuple[int, int], float] để đảm bảo đúng type hint
        return cast(Dict[Tuple[int, int], float], sensitive_hosts)
    
    @property
    def sensitive_addresses(self) -> List[Tuple[int, int]]:
        # Sử dụng danh sách keys của sensitive_hosts (đã được sửa để trả về {} nếu không tồn tại)
        return list(self.sensitive_hosts.keys())
    
    @property
    def firewall(self) -> Dict[Tuple[int, int], List[str]]:
        # Lấy firewall từ scenario_dict, nếu không có thì trả về dict rỗng
        firewall = self.scenario_dict.get(u.FIREWALL, {})
        # Ép kiểu về Dict[Tuple[int, int], List[str]] để đảm bảo đúng type hint
        return cast(Dict[Tuple[int, int], List[str]], firewall)
    
    @property
    def hosts(self) -> Dict[Tuple[int, int], Host]:
        # Sử dụng .get() để trả về từ điển trống nếu khóa HOSTS không tồn tại
        return self.scenario_dict.get(u.HOSTS, {}) # type: ignore
    
    @property
    def address_space(self) -> List[Tuple[int, int]]:
        # Sử dụng danh sách keys của hosts (đã được sửa để trả về {} nếu không tồn tại)
        return list(self.hosts.keys())
    
    @property
    def service_scan_cost(self) -> float:
        # Sử dụng .get() với giá trị mặc định là 1.0 nếu khóa SERVICE_SCAN_COST không tồn tại
        return self.scenario_dict.get(u.SERVICE_SCAN_COST, 1.0) # type: ignore
    
    @property
    def os_scan_cost(self) -> float:
        # Sử dụng .get() với giá trị mặc định là 1.0 nếu khóa OS_SCAN_COST không tồn tại
        return self.scenario_dict.get(u.OS_SCAN_COST, 1.0) # type: ignore
    
    @property
    def subnet_scan_cost(self) -> float:
        # Sử dụng .get() với giá trị mặc định là 1.0 nếu khóa SUBNET_SCAN_COST không tồn tại
        return self.scenario_dict.get(u.SUBNET_SCAN_COST, 1.0) # type: ignore
    
    @property
    def process_scan_cost(self) -> float:
        # Sử dụng .get() với giá trị mặc định là 1.0 nếu khóa PROCESS_SCAN_COST không tồn tại
        return self.scenario_dict.get(u.PROCESS_SCAN_COST, 1.0) # type: ignore

    @property
    def address_space_bounds(self) -> Tuple[int, int]:
        bounds = self.scenario_dict.get(u.ADDRESS_SPACE_BOUNDS)
        if bounds is not None and isinstance(bounds, tuple):
            return bounds
        return len(self.subnets), max(self.subnets)

    @property
    def host_value_bounds(self) -> Tuple[float, float]:
        """The min and max values of host in scenario

        Returns
        -------
        (float, float)
            (min, max) tuple of host values
        """
        min_value = math.inf
        max_value = -math.inf
        for host in self.hosts.values():
            min_value = min(min_value, host.value)
            max_value = max(max_value, host.value)
        return (min_value, max_value)

    @property
    def host_discovery_value_bounds(self) -> Tuple[float, float]:
        """The min and max discovery values of hosts in scenario

        Returns
        -------
        (float, float)
            (min, max) tuple of host values
        """
        min_value = math.inf
        max_value = -math.inf
        for host in self.hosts.values():
            min_value = min(min_value, host.discovery_value)
            max_value = max(max_value, host.discovery_value)
        return (min_value, max_value)

    def display(self) -> None:
        pprint(self.scenario_dict)

    def get_action_space_size(self) -> int:
        num_exploits = len(self.exploits)
        num_privescs = len(self.privescs)
        # OSScan, ServiceScan, SubnetScan, ProcessScan
        num_scans = 4
        actions_per_host = num_exploits + num_privescs + num_scans
        return len(self.hosts) * actions_per_host

    def get_state_space_size(self) -> int:
        # compromised, reachable, discovered
        host_aux_bin_features = 3
        num_bin_features = (
            host_aux_bin_features
            + self.num_os
            + self.num_services
            + self.num_processes
        )
        # access
        num_tri_features = 1
        host_states: int = 2**num_bin_features * 3**num_tri_features
        return len(self.hosts) * host_states

    def get_state_dims(self) -> Tuple[int, int]:
        # compromised, reachable, discovered, value, discovery_value, access
        host_aux_features = 6
        if self.address_space_bounds is None:
            raise Exception("Address space bounds not set")
        host_state_size = (
            self.address_space_bounds[0]
            + self.address_space_bounds[1]
            + host_aux_features
            + self.num_os
            + self.num_services
            + self.num_processes
        )
        return len(self.hosts), host_state_size

    def get_observation_dims(self) -> Tuple[int, int]:
        state_dims = self.get_state_dims()
        return state_dims[0]+1, state_dims[1]

    def get_description(self) -> Dict[str, Union[str, int, Tuple[int, int], None]]:
        description: Dict[str, Union[str, int, Tuple[int, int], None]] = {
            "Name": self.name,
            "Type": "generated" if self.generated else "static",
            "Subnets": len(self.subnets),
            "Hosts": len(self.hosts),
            "OS": self.num_os,
            "Services": self.num_services,
            "Processes": self.num_processes,
            "Exploits": len(self.exploits),
            "PrivEscs": len(self.privescs),
            "Actions": self.get_action_space_size(),
            "Observation Dims": self.get_observation_dims(),
            "States": self.get_state_space_size(),
            "Step Limit": self.step_limit
        }
        return description
