""" This module contains the HostVector class.

This is the main class for storing and updating the state of a single host
in the NASim environment.
"""

from nasim.scenarios.host import Host
import numpy as np

from nasim.envs.utils import ALERT_LEVELS, AccessLevel, alert_level_idx_map
from nasim.envs.action import Action, ActionResult, DecoyServices, ToogleServices, Exploit, PrivilegeEscalation, ProcessScan, ToggleMonitoring
from nasim.logger import logger
from typing import Dict, List, Optional, Set, Tuple, Union
from numpy.typing import NDArray
from typing import cast

class HostVector:
    """ A Vector representation of a single host in NASim.

    Each host is represented as a vector (1D numpy array) for efficiency and to
    make it easier to use with deep learning agents. The vector is made up of
    multiple features arranged in a consistent way.

    Features in the vector, listed in order, are:

    1. subnet address - one-hot encoding with length equal to the number
                        of subnets
    2. host address - one-hot encoding with length equal to the maximum number
                      of hosts in any subnet
    3. compromised - bool
    4. reachable - bool
    5. discovered - bool
    6. value - float
    7. discovery value - float
    8. access - int
    9. OS - bool for each OS in scenario (only one OS has value of true)
    10. services running - bool for each service in scenario
    11. processes running - bool for each process in scenario

    Notes
    -----
    - The size of the vector is equal to:

        #subnets + max #hosts in any subnet + 6 + #OS + #services + #processes.

    - Where the +6 is for compromised, reachable, discovered, value,
      discovery_value, and access features
    - The vector is a float vector so True/False is actually represented as
      1.0/0.0.

    """
    
    # Class properties that are the same for all hosts
    # these are set when calling vectorize method
    # the bounds on address space (used for one hot encoding of host address)
    address_space_bounds: Optional[Tuple[int, int]] = None
    # number of OS in scenario
    num_os: Optional[int] = None
    # map from OS name to its index in host vector
    os_idx_map: Dict[str, int] = {}
    # number of services in scenario
    num_services: Optional[int] = None
    # map from service name to its index in host vector
    service_idx_map: Dict[str, int] = {}
    # number of processes in scenario
    num_processes: Optional[int] = None
    # map from process name to its index in host vector
    process_idx_map: Dict[str, int] = {}
    # size of state for host vector (i.e. len of vector)
    state_size: Optional[int] = None

    # vector position constants
    # to be initialized
    _subnet_address_idx: int = 0
    _host_address_idx: Optional[int] = None
    _compromised_idx: Optional[int] = None
    _reachable_idx: Optional[int] = None
    _discovered_idx: Optional[int] = None
    _value_idx: Optional[int] = None
    _discovery_value_idx: Optional[int] = None
    _access_idx: Optional[int] = None
    _os_start_idx: Optional[int] = None
    _service_start_idx: Optional[int] = None
    _process_start_idx: Optional[int] = None
    # chỉ số cho các thuộc tính bổ sung về bảo mật
    _monitoring_idx: Optional[int] = None
    _decoy_services_start_idx: Optional[int] = None
    
    # Thêm các chỉ số bắt đầu cho alert vectors (sẽ được tính trong _update_vector_idxs)
    _alert1_start_idx: Optional[int] = None
    _alert2_start_idx: Optional[int] = None
    # ===== BẮT ĐẦU THAY ĐỔI 1.1: Thêm thuộc tính mới cho _alertX_start_idx =====
    _alert3_start_idx: Optional[int] = None
    _alert4_start_idx: Optional[int] = None
    _alert5_start_idx: Optional[int] = None
    # ===== KẾT THÚC THAY ĐỔI 1.1 =====

    def __init__(self, vector: NDArray[np.float32]):
        self.vector = vector

    @classmethod
    def vectorize(cls, host: "Host", address_space_bounds: Tuple[int, int], vector: Optional[NDArray[np.float32]] = None) -> "HostVector":
        """Chuyển đổi thông tin của một host thành vector số học.
        
        Phương thức này chuyển đổi các thuộc tính của một host (như địa chỉ, trạng thái, các dịch vụ, 
        hệ điều hành và quy trình) thành một vector số học để sử dụng trong mô hình học máy.
        
        Parameters:
        -----------
        host : Host
            Đối tượng host cần chuyển đổi thành vector.
        address_space_bounds : tuple
            Giới hạn của không gian địa chỉ (số lượng subnet và host trong mỗi subnet).
        vector : numpy.ndarray, optional
            Vector đã có sẵn để cập nhật. Nếu không được cung cấp, một vector mới sẽ được tạo.
            
        Returns:
        --------
        HostVector
            Một instance của lớp HostVector chứa thông tin của host dưới dạng vector.
            
        Notes:
        ------
        Vector kết quả có cấu trúc như sau:
        - Các phần tử đầu tiên biểu diễn địa chỉ subnet (one-hot encoding)
        - Tiếp theo là địa chỉ host (one-hot encoding)
        - Sau đó là các trạng thái: compromised, reachable, discovered
        - Tiếp theo là giá trị của host, giá trị khi phát hiện và mức độ truy cập
        - Tiếp theo là thông tin về hệ điều hành, dịch vụ và quy trình
        - Cuối cùng là thông tin về trạng thái giám sát, dịch vụ giả mạo và mức tin cậy
        """
        # Kiểm tra xem đã khởi tạo các thông số cơ bản chưa
        if cls.address_space_bounds is None:
            # Nếu chưa khởi tạo, gọi phương thức _initialize để thiết lập 
            # các thông số về giới hạn không gian địa chỉ, ánh xạ OS, dịch vụ và tiến trình
            # Đây là bước cần thiết trước khi chuyển đổi thông tin host thành vector
            cls._initialize(
                address_space_bounds, host.services, host.os, host.processes
            )
            
        # Đảm bảo rằng các biến đã được khởi tạo
        assert cls.num_services is not None, "num_services chưa được khởi tạo"
        assert cls._decoy_services_start_idx is not None, "_decoy_services_start_idx chưa được khởi tạo"
        assert cls.state_size is not None, "state_size chưa được khởi tạo"
        assert cls._host_address_idx is not None, "_host_address_idx chưa được khởi tạo"
        # Kiểm tra xem _alert1_start_idx và _alert2_start_idx đã khởi tạo hay chưa
        assert cls._alert1_start_idx is not None, "_alert1_start_idx chưa được khởi tạo"
        assert cls._alert2_start_idx is not None, "_alert2_start_idx chưa được khởi tạo"
        # ===== BẮT ĐẦU THAY ĐỔI 1.4: Kiểm tra các _alertX_start_idx mới =====
        assert cls._alert3_start_idx is not None, "_alert3_start_idx chưa được khởi tạo"
        assert cls._alert4_start_idx is not None, "_alert4_start_idx chưa được khởi tạo"
        assert cls._alert5_start_idx is not None, "_alert5_start_idx chưa được khởi tạo"
        # ===== KẾT THÚC THAY ĐỔI 1.4 =====
            
        # Tạo vector mới hoặc sử dụng vector đã được cung cấp
        if vector is None:
            # Nếu không có vector, tạo vector mới với kích thước state_size và giá trị 0
            vector = np.zeros(cls.state_size, dtype=np.float32)
        else:
            # Nếu vector được cung cấp, kiểm tra kích thước để đảm bảo tính nhất quán
            assert len(vector) == cls.state_size
            
        if vector is None:
            raise ValueError("Khởi tạo vector không thành công")
    
        # Điền thông tin địa chỉ vào vector sử dụng mã hóa one-hot
        # Subnet address: đặt giá trị 1 tại vị trí tương ứng với địa chỉ subnet của host
        vector[cls._subnet_address_idx + host.address[0]] = 1
        # Host address: đặt giá trị 1 tại vị trí tương ứng với địa chỉ host trong subnet
        vector[cls._host_address_idx + host.address[1]] = 1
        
        # Điền các thông tin trạng thái cơ bản của host
        vector[cls._compromised_idx] = int(host.compromised)  # Trạng thái đã bị xâm nhập
        vector[cls._reachable_idx] = int(host.reachable)      # Trạng thái có thể tiếp cận
        vector[cls._discovered_idx] = int(host.discovered)    # Trạng thái đã được khám phá
        
        # Điền thông tin về giá trị và mức truy cập
        vector[cls._value_idx] = host.value                   # Giá trị khi chiếm quyền root
        vector[cls._discovery_value_idx] = host.discovery_value  # Giá trị khi phát hiện
        vector[cls._access_idx] = host.access                 # Mức độ quyền truy cập
        
        # Điền thông tin về hệ điều hành
        for os_num, (os_key, os_val) in enumerate(host.os.items()):
            # _get_os_idx trả về vị trí trong vector cho hệ điều hành dựa trên os_num
            vector[cls._get_os_idx(os_num)] = int(os_val)  # Chuyển boolean thành 0/1
        
        # Điền thông tin về các dịch vụ đang chạy
        for srv_num, (srv_key, srv_val) in enumerate(host.services.items()):
            # _get_service_idx trả về vị trí trong vector cho dịch vụ dựa trên srv_num
            vector[cls._get_service_idx(srv_num)] = int(srv_val)  # Chuyển boolean thành 0/1
        
        # Điền thông tin về các tiến trình đang chạy
        host_procs = host.processes.items()
        for proc_num, (proc_key, proc_val) in enumerate(host_procs):
            # _get_process_idx trả về vị trí trong vector cho tiến trình dựa trên proc_num
            vector[cls._get_process_idx(proc_num)] = int(proc_val)  # Chuyển boolean thành 0/1
        
        # # Mặc định, trạng thái giám sát là False (0.0)
        # vector[cls._monitoring_idx] = getattr(host, 'monitoring', 0.0)
        # NOTE: thử đặt là mặc định là 1
        vector[cls._monitoring_idx] = getattr(host, 'monitoring', 1.0)
        
        # Mặc định, không có dịch vụ giả mạo nào đang chạy
        for srv_num in range(cls.num_services):
            vector[cls._decoy_services_start_idx + srv_num] = 0.0
            
        # ===== BẮT ĐẦU THAY ĐỔI 1.5: Khởi tạo giá trị mặc định cho 5 cột cảnh báo =====
        # Khởi tạo tất cả 5 * num_services cờ cảnh báo mới thành 0.0 (False)
        alert_slots_start_indices = [
            cls._alert1_start_idx,
            cls._alert2_start_idx,
            cls._alert3_start_idx,
            cls._alert4_start_idx,
            cls._alert5_start_idx
        ]
        for start_idx in alert_slots_start_indices:
            if start_idx is not None and cls.num_services is not None:
                vector[start_idx : start_idx + cls.num_services] = 0.0
        # ===== KẾT THÚC THAY ĐỔI 1.5 =====
        
        # Tạo và trả về đối tượng HostVector mới với vector đã điền thông tin
        return cls(vector)

    @classmethod
    def vectorize_random(cls, 
                    host: "Host", 
                    address_space_bounds: Tuple[int, int], 
                    vector: Optional[NDArray[np.float32]] = None) -> "HostVector":
        """Tạo một vector host với các dịch vụ, hệ điều hành và tiến trình được thiết lập ngẫu nhiên.
        
        Phương thức này đầu tiên tạo một vector host bình thường từ thông tin của host cung cấp,
        sau đó ghi đè các thông tin về dịch vụ, hệ điều hành, và tiến trình bằng các giá trị ngẫu nhiên.
        Điều này hữu ích để tạo các host ngẫu nhiên cho việc thử nghiệm hoặc khởi tạo mạng đa dạng.
        
        Parameters
        ----------
        host : Host
            Đối tượng host cơ sở để lấy thông tin cơ bản (như địa chỉ, trạng thái xâm nhập...)
        address_space_bounds : tuple
            Giới hạn của không gian địa chỉ (số lượng subnet và host trong mỗi subnet)
        vector : numpy.ndarray, optional
            Vector đã có sẵn để cập nhật. Nếu không có, một vector mới sẽ được tạo
            
        Returns
        -------
        HostVector
            Đối tượng HostVector với các thuộc tính dịch vụ, hệ điều hành và tiến trình được thiết lập ngẫu nhiên
            
        Note
        ----
        Phương thức này giữ nguyên các thuộc tính cơ bản của host như địa chỉ, trạng thái xâm nhập,
        khả năng tiếp cận, giá trị, và quyền truy cập, chỉ thay đổi các thông tin về cấu hình kỹ thuật.
        """
        # Tạo vector host cơ bản từ thông tin host đã cung cấp
        hvec = cls.vectorize(host, address_space_bounds, vector)
        
        # Thiết lập ngẫu nhiên các dịch vụ
        for srv_num in cls.service_idx_map.values():
            # Tạo giá trị ngẫu nhiên 0 hoặc 1 (False/True) cho từng dịch vụ
            srv_val = np.random.randint(0, 2)
            # Cập nhật trạng thái dịch vụ trong vector
            hvec.vector[cls._get_service_idx(srv_num)] = srv_val

        # Thiết lập ngẫu nhiên hệ điều hành
        # Chỉ một hệ điều hành được chọn ngẫu nhiên (chỉ một OS có thể chạy trên một host)
        chosen_os = np.random.choice(list(cls.os_idx_map.values()))
        for os_num in cls.os_idx_map.values():
            # Đặt giá trị 1 cho OS được chọn, 0 cho các OS khác
            # int(os_num == chosen_os) chuyển đổi biểu thức boolean thành 0/1
            hvec.vector[cls._get_os_idx(os_num)] = int(os_num == chosen_os)

        # Thiết lập ngẫu nhiên các tiến trình
        for proc_num in cls.process_idx_map.values():
            # Tạo giá trị ngẫu nhiên 0 hoặc 1 (False/True) cho từng tiến trình
            proc_val = np.random.randint(0, 2)
            # Cập nhật trạng thái tiến trình trong vector
            hvec.vector[cls._get_process_idx(proc_num)] = proc_val
        
        return hvec

    @property
    def compromised(self) -> int:
        return int(self.vector[self._compromised_idx])

    @compromised.setter
    def compromised(self, val: bool) -> None:
        self.vector[self._compromised_idx] = int(val)

    @property
    def discovered(self) -> float:
        return float(self.vector[self._discovered_idx])

    @discovered.setter
    def discovered(self, val: float) -> None:
        self.vector[self._discovered_idx] = val

    @property
    def reachable(self) -> float:
        return float(self.vector[self._reachable_idx])

    @reachable.setter
    def reachable(self, val: bool) -> None:
        self.vector[self._reachable_idx] = int(val)

    @property
    def address(self) -> Tuple[int, int]:
        return (
            int(self.vector[self._subnet_address_idx_slice()].argmax()),
            int(self.vector[self._host_address_idx_slice()].argmax())
        )

    @property
    def value(self) -> float:
        return float(self.vector[self._value_idx])

    @property
    def discovery_value(self) -> float:
        return float(self.vector[self._discovery_value_idx])

    @property
    def access(self) -> AccessLevel:
        return AccessLevel(int(self.vector[self._access_idx]))

    @access.setter
    def access(self, val: AccessLevel) -> None:
        self.vector[self._access_idx] = int(val)

    @property
    def services(self) -> Dict[str, float]:
        services: Dict[str, float] = {}
        for srv, srv_num in self.service_idx_map.items():
            services[srv] = float(self.vector[self._get_service_idx(srv_num)])
        return services

    @property
    def os(self) -> Dict[str, float]:
        os: Dict[str, float] = {}
        for os_key, os_num in self.os_idx_map.items():
            os[os_key] = float(self.vector[self._get_os_idx(os_num)])
        return os

    @property
    def processes(self) -> Dict[str, float]:
        processes: Dict[str, float] = {}
        for proc, proc_num in self.process_idx_map.items():
            processes[proc] = float(self.vector[self._get_process_idx(proc_num)])
        return processes

    @property
    def monitoring(self) -> float:
        """Trạng thái giám sát của host (1.0 = đang được giám sát, 0.0 = không giám sát)"""
        return float(self.vector[self._monitoring_idx])

    @monitoring.setter
    def monitoring(self, val: float) -> None:
        """Thiết lập trạng thái giám sát cho host"""
        self.vector[self._monitoring_idx] = val

    @property
    def decoy_services(self) -> Dict[str, float]:
        """Lấy thông tin về các dịch vụ giả mạo đang chạy trên host dưới dạng từ điển"""
        decoys = {}
        assert self._decoy_services_start_idx is not None, "_decoy_services_start_idx chưa được khởi tạo"
        # Sử dụng cùng tên dịch vụ như services thực, có thể điều chỉnh tùy nhu cầu
        # Chỉ hỗ trợ decoy các dịch vụ mà có trong danh sách các dịch vụ hiện tại
        for srv, srv_num in self.service_idx_map.items():
            decoys[srv] = self.vector[self._decoy_services_start_idx + srv_num] # Encode dạng one hot vector
        return decoys

    def set_decoy_service(self, service_name: str, value: bool = True) -> None:
        """Thiết lập một dịch vụ giả mạo cụ thể trên host
        
        Parameters
        ----------
        service_name : str
            Tên dịch vụ giả mạo cần thiết lập
        value : bool, mặc định=True
            True để bật dịch vụ giả mạo, False để tắt
        """
        assert self._decoy_services_start_idx is not None, "_decoy_services_start_idx chưa được khởi tạo"
        if service_name in self.service_idx_map:
            srv_num = self.service_idx_map[service_name]
            self.vector[self._decoy_services_start_idx + srv_num] = float(bool(value))
        else:
            raise KeyError(f"Dịch vụ '{service_name}' không tồn tại trong service_idx_map")

    
    @classmethod
    def _decoy_services_idx_slice(cls) -> slice:
        """Lấy slice cho vector các dịch vụ giả mạo (decoy services)."""
        # Comment tiếng Việt: Đảm bảo các chỉ số bắt đầu và kết thúc đã được khởi tạo.
        assert cls._decoy_services_start_idx is not None, "_decoy_services_start_idx chưa được khởi tạo"
        assert cls._alert1_start_idx is not None, "_alert1_start_idx chưa được khởi tạo"
        # Comment tiếng Việt: Slice bắt đầu từ chỉ số của decoy service đầu tiên
        # và kết thúc ngay trước chỉ số của alert1 đầu tiên.
        return slice(cls._decoy_services_start_idx, cls._alert1_start_idx)
    # --- Kết thúc helper methods ---
    
    # START: New Getter/Setter for service-based boolean alerts
    def get_alert_status_for_service_in_slot(self, slot_index: int, service_name: str) -> bool:
        """
        Gets the boolean alert status for a specific service in a specific alert slot.

        Parameters
        ----------
        slot_index : int
            The index of the alert slot (0-4).
        service_name : str
            The name of the service.

        Returns
        -------
        bool
            True if an alert is active for the service in the slot, False otherwise.
        """
        if not (0 <= slot_index <= 4):
            raise ValueError("slot_index must be between 0 and 4.")
        if service_name not in self.service_idx_map:
            raise KeyError(f"Service '{service_name}' not found in service_idx_map.")
        if self.num_services is None:
            raise ValueError("num_services has not been initialized.")

        slot_start_indices = [
            self._alert1_start_idx,
            self._alert2_start_idx,
            self._alert3_start_idx,
            self._alert4_start_idx,
            self._alert5_start_idx
        ]
        
        start_idx = slot_start_indices[slot_index]
        if start_idx is None:
            raise ValueError(f"Alert slot {slot_index} start index not initialized.")
            
        service_offset = self.service_idx_map[service_name]
        alert_flag_index = start_idx + service_offset
        
        return bool(self.vector[alert_flag_index])

    def set_alert_status_for_service_in_slot(self, slot_index: int, service_name: str, status: bool) -> None:
        """
        Sets the boolean alert status for a specific service in a specific alert slot.

        Parameters
        ----------
        slot_index : int
            The index of the alert slot (0-4).
        service_name : str
            The name of the service.
        status : bool
            The new alert status (True for active, False for inactive).
        """
        if not (0 <= slot_index <= 4):
            raise ValueError("slot_index must be between 0 and 4.")
        if service_name not in self.service_idx_map:
            raise KeyError(f"Service '{service_name}' not found in service_idx_map.")
        if self.num_services is None:
            raise ValueError("num_services has not been initialized.")

        slot_start_indices = [
            self._alert1_start_idx,
            self._alert2_start_idx,
            self._alert3_start_idx,
            self._alert4_start_idx,
            self._alert5_start_idx
        ]
        
        start_idx = slot_start_indices[slot_index]
        if start_idx is None:
            raise ValueError(f"Alert slot {slot_index} start index not initialized.")
            
        service_offset = self.service_idx_map[service_name]
        alert_flag_index = start_idx + service_offset
        
        self.vector[alert_flag_index] = float(status)

    def is_running_service(self, srv: str) -> bool:
        """Kiểm tra xem dịch vụ cụ thể có đang chạy trên host hay không.
        
        Phương thức này sử dụng mapping từ tên dịch vụ đến vị trí của nó trong vector
        để kiểm tra trạng thái của dịch vụ đó (đang chạy hoặc không chạy).
        
        Parameters
        ----------
        srv : str
            Tên dịch vụ cần kiểm tra (ví dụ: "HTTP", "SSH", "FTP")
            
        Returns
        -------
        bool
            True nếu dịch vụ đang chạy trên host, False nếu không
            
        Raises
        ------
        KeyError
            Nếu tên dịch vụ không tồn tại trong service_idx_map
            
        Example
        -------
        >>> host.is_running_service("HTTP")
        True  # Nếu dịch vụ HTTP đang chạy trên host
        """
        # Lấy chỉ số của dịch vụ trong ánh xạ dịch vụ
        srv_num = self.service_idx_map[srv]
        # Tính vị trí của dịch vụ trong vector và chuyển đổi giá trị thành boolean
        return bool(self.vector[self._get_service_idx(srv_num)])
    
    def is_running_os(self, os: str) -> bool:
        """Kiểm tra xem hệ điều hành cụ thể có đang chạy trên host hay không.
        
        Phương thức này sử dụng mapping từ tên hệ điều hành đến vị trí của nó trong vector
        để kiểm tra xem host có đang chạy hệ điều hành đó hay không.
        
        Parameters
        ----------
        os : str
            Tên hệ điều hành cần kiểm tra (ví dụ: "Windows", "Linux")
            
        Returns
        -------
        bool
            True nếu host đang chạy hệ điều hành đã chỉ định, False nếu không
            
        Raises
        ------
        KeyError
            Nếu tên hệ điều hành không tồn tại trong os_idx_map
            
        Note
        ----
        Mỗi host chỉ có thể chạy một hệ điều hành tại một thời điểm, vì vậy
        nếu gọi is_running_os với nhiều hệ điều hành khác nhau, chỉ một trong số đó
        sẽ trả về True.
        """
        # Lấy chỉ số của hệ điều hành trong ánh xạ OS
        os_num = self.os_idx_map[os]
        # Tính vị trí của hệ điều hành trong vector và chuyển đổi giá trị thành boolean
        return bool(self.vector[self._get_os_idx(os_num)])
    
    def is_running_process(self, proc: str) -> bool:
        """Kiểm tra xem một tiến trình cụ thể có đang chạy trên host hay không.
        
        Phương thức này sử dụng mapping từ tên tiến trình đến vị trí của nó trong vector
        để kiểm tra trạng thái của tiến trình đó (đang chạy hoặc không chạy).
        
        Parameters
        ----------
        proc : str
            Tên tiến trình cần kiểm tra (ví dụ: "Apache", "MySQL")
            
        Returns
        -------
        bool
            True nếu tiến trình đang chạy trên host, False nếu không
            
        Raises
        ------
        KeyError
            Nếu tên tiến trình không tồn tại trong process_idx_map
            
        Note
        ----
        Tiến trình được sử dụng chủ yếu trong các hành động escalate_privilege (leo thang đặc quyền),
        nơi một số tiến trình cụ thể có thể chứa lỗ hổng cho phép nâng cao quyền truy cập.
        """
        # Lấy chỉ số của tiến trình trong ánh xạ process
        proc_num = self.process_idx_map[proc]
        # Tính vị trí của tiến trình trong vector và chuyển đổi giá trị thành boolean
        return bool(self.vector[self._get_process_idx(proc_num)])

    def perform_action(self, action: Action, DEBUG: Optional[bool] = False) -> Tuple["HostVector", ActionResult]:
        """Perform given action against this host
    
        Arguments
        ---------
        action : Action
            the action to perform
        DEBUG : bool
            whether to print debug information
    
        Returns
        -------
        HostVector
            the resulting state of host after action
        ActionObservation
            the result from the action
        """
        # Lưu tên hàm để sử dụng trong các thông báo debug
        function_name = "perform_action"
        
        # In thông tin debug về hành động đang được thực hiện
        if DEBUG:
            logger.debug(f"[DEBUG - {function_name}] Thực hiện hành động: {action.name} trên host: {self.address}")
        
        next_state = self.copy()
        
        if action.is_service_scan():
            # Comment tiếng Việt: Lấy danh sách các dịch vụ thật và dịch vụ giả mạo
            real_services = self.services
            decoy_services_status = self.decoy_services

            # Comment tiếng Việt: Kết hợp để trả về trong ActionResult (không thay đổi next_state.vector cho services thật)
            combined_services = real_services.copy()
            for srv, active in decoy_services_status.items():
                if bool(active):
                    combined_services[srv] = 1.0

            # Comment tiếng Việt: Tạo ActionResult với danh sách services quan sát được
            result = ActionResult(True, 0, services=combined_services)
            
            return next_state, result
        # >>> KẾT THÚC SỬA ĐỔI <<<
    
        if action.is_os_scan():
            if DEBUG:
                logger.debug(f"[DEBUG - {function_name}] Quét hệ điều hành thành công, tìm thấy: {list(self.os.keys())}")
            return next_state, ActionResult(True, 0, os=self.os)
    
        if action.is_exploit():
            # cast action to exploit
            action = cast(Exploit, action)
            if DEBUG:
                logger.debug(f"[DEBUG - {function_name}] Đang khai thác dịch vụ: {action.service}" + 
                      (f" trên OS: {action.os}" if action.os else ""))
            
            # if self.is_running_service(action.service) and \
            #    (action.os is None or self.is_running_os(action.os)):
            if self.is_running_service(action.service):
                # service and os is present so exploit is successful
                value: float = 0
                next_state.compromised = True
                
                # Lấy mức quyền hiện tại và mức quyền mới
                current_access = self.access
                new_access = AccessLevel(action.access)
                
                # Chỉ cập nhật quyền nếu quyền mới cao hơn quyền hiện tại
                if new_access > current_access:
                    next_state.access = new_access
                    # Chỉ cấp điểm khi nâng cấp quyền (từ NONE->USER, NONE->ROOT, USER->ROOT)
                    value = self.value
                    if DEBUG:
                        logger.debug(f"[DEBUG - {function_name}] Khai thác thành công! Nâng quyền từ {current_access} lên {new_access} - nhận giá trị: {value}")
                else:
                    # Không nhận thêm reward nếu quyền không được nâng cấp
                    if DEBUG:
                        logger.debug(f"[DEBUG - {function_name}] Khai thác thành công! Nhưng không nâng cao hơn quyền {current_access} hiện tại - không nhận thêm giá trị")
                
                result = ActionResult(
                    True,
                    value=value,
                    services=self.services,
                    os=self.os,
                    access=new_access
                )
                return next_state, result
            elif DEBUG:
                if not self.is_running_service(action.service):
                    logger.debug(f"[DEBUG - {function_name}] Khai thác thất bại - dịch vụ {action.service} không chạy trên host")
                elif action.os is not None and not self.is_running_os(action.os):
                    logger.debug(f"[DEBUG - {function_name}] Khai thác thất bại - host không chạy OS {action.os}")
    
    
        # >>> BƯỚC 1 & 2: Thêm khối xử lý cho hành động phòng thủ <<<
        # Đặt các khối này TRƯỚC khi kiểm tra quyền truy cập chung (Do cách hành động phòng thủ không cần yêu cầu kiểm tra quyền)
        # Giả định action.is_decoy_services() tồn tại
        if action.is_decoy_services():
            # Comment tiếng Việt: Cần cast sang DecoyServices để truy cập action.service_type
            action = cast(DecoyServices, action)
            if DEBUG:
                logger.debug(f"[DEBUG - {function_name}] Đang xử lý DecoyServices cho '{action.service_type}' trên host {self.address}")
            
            # Kiểm tra service_type có hợp lệ không
            if action.service_type in self.service_idx_map:
                # Sử dụng phương thức set_decoy_service đã có để thêm dịch vụ giả mạo
                next_state.set_decoy_service(action.service_type, True)
                
                if DEBUG:
                    logger.debug(f"[DEBUG - {function_name}] Đã tạo dịch vụ mồi nhử '{action.service_type}' trên host {self.address}")
                    
                return next_state, ActionResult(success=True)
            else:
                # Xử lý trường hợp service_type không hợp lệ
                if DEBUG:
                    logger.debug(f"[DEBUG - {function_name}] Thất bại: service_type '{action.service_type}' không hợp lệ")
                return next_state, ActionResult(success=False)

        # Giả định action.is_toggle_monitoring() tồn tại
        if action.is_toggle_monitoring():
            # Comment tiếng Việt: Cần cast sang ToggleMonitoring để truy cập các thuộc tính
            action = cast(ToggleMonitoring, action)
            
            # Comment tiếng Việt: Lấy trạng thái giám sát hiện tại
            current_monitoring_state = bool(self.monitoring)
            
            # Comment tiếng Việt: Đảo ngược trạng thái giám sát
            new_monitoring_state = not current_monitoring_state
            
            if DEBUG:
                old_status = "bật" if current_monitoring_state else "tắt"
                new_status_str = "bật" if new_monitoring_state else "tắt" 
                logger.debug(f"[DEBUG - {function_name}] Đang xử lý ToggleMonitoring: Chuyển từ {old_status} thành {new_status_str} trên host {self.address}")
            
            # Comment tiếng Việt: Thiết lập trạng thái giám sát mới (đã đảo ngược)
            next_state.monitoring = float(new_monitoring_state)
            
            if DEBUG:
                new_status_str = "bật" if new_monitoring_state else "tắt" 
                logger.debug(f"[DEBUG - {function_name}] Đã {new_status_str} giám sát trên host {self.address}")
            
            return next_state, ActionResult(success=True)

        # Giả định action.is_disable_services() tồn tại
        if action.is_toogle_services():
            # Comment tiếng Việt: Cần cast sang DisableServices để truy cập action.service_name
            action = cast(ToogleServices, action)
            if DEBUG:
                service_str = f"'{action.service_name}'" if action.service_name else "tất cả dịch vụ"
                logger.debug(f"[DEBUG - {function_name}] Đang xử lý ToggleServices cho {service_str} trên host {self.address}")
            
            # Xử lý trường hợp có chỉ định tên dịch vụ
            if action.service_name:
                # Kiểm tra tính hợp lệ của tên dịch vụ
                if action.service_name in self.service_idx_map:
                    # Lấy chỉ số dịch vụ trong vector
                    srv_num = self.service_idx_map[action.service_name]
                    idx = self._get_service_idx(srv_num)
                    
                    # Đảo trạng thái dịch vụ: nếu đang chạy (1.0) thì tắt (0.0), nếu đang tắt (0.0) thì bật (1.0)
                    current_status = float(next_state.vector[idx])
                    new_status = 0.0 if current_status > 0 else 1.0
                    next_state.vector[idx] = new_status
                    
                    if DEBUG:
                        logger.debug(f"[DEBUG - {function_name}] Đã toggle dịch vụ '{action.service_name}' trên host {self.address}: {current_status} -> {new_status}")
                    
                    return next_state, ActionResult(success=True)
                else:
                    # Tên dịch vụ không hợp lệ
                    if DEBUG:
                        logger.debug(f"[DEBUG - {function_name}] Dịch vụ '{action.service_name}' không hợp lệ")
                    
                    return next_state, ActionResult(success=False)
            else:
                # Xử lý trường hợp toggle tất cả dịch vụ
                services_slice = next_state._service_idx_slice()
                # Đảo trạng thái từng dịch vụ trong slice
                for idx in range(services_slice.start, services_slice.stop):
                    current_status = float(next_state.vector[idx])
                    new_status = 0.0 if current_status > 0 else 1.0
                    next_state.vector[idx] = new_status
                
                if DEBUG:
                    logger.debug(f"[DEBUG - {function_name}] Đã toggle tất cả dịch vụ trên host {self.address}")
                
                return next_state, ActionResult(success=True)

        # >>> KẾT THÚC BƯỚC 1 & 2 (Theo yêu cầu mới) <<<
        
    
        # following actions are on host so require correct access
        if not (self.compromised and action.req_access <= self.access):
            if DEBUG:
                if not self.compromised:
                    logger.debug(f"[DEBUG - {function_name}] Hành động thất bại - host chưa bị xâm nhập")
                else:
                    logger.debug(f"[DEBUG - {function_name}] Hành động thất bại - quyền không đủ (cần {action.req_access}, hiện tại: {self.access})")
            result = ActionResult(False, 0, permission_error=True)
            return next_state, result
    
        if action.is_process_scan():
            
            action = cast(ProcessScan, action)
            
            if DEBUG:
                logger.debug(f"[DEBUG - {function_name}] Quét tiến trình thành công, tìm thấy: {list(self.processes.keys())}")
            result = ActionResult(
                True, 0, access=self.access, processes=self.processes
            )
            return next_state, result
    
        if action.is_privilege_escalation():
            
            action = cast(PrivilegeEscalation, action)
            
            if DEBUG:
                logger.debug(f"[DEBUG - {function_name}] Đang leo thang đặc quyền" + 
                      (f" sử dụng tiến trình: {action.process}" if action.process else ""))
            
            has_proc = (
                action.process is None
                or self.is_running_process(action.process)
            )
            has_os = (
                action.os is None or self.is_running_os(action.os)
            )
            if has_proc and has_os:
                # host compromised and proc and os is present
                # so privesc is successful
                if not self.access == AccessLevel.ROOT:
                    # ensure a machine is not rewarded twice
                    # and access doesn't decrease
                    next_state.access = action.access
                    # Chỉ cấp điểm khi đạt quyền ROOT
                    value = 0.0
                    if action.access == AccessLevel.ROOT:
                        value = self.value
                        if DEBUG:
                            logger.debug(f"[DEBUG - {function_name}] Leo thang thành công! Đạt quyền ROOT - nhận giá trị: {value}")
                    elif DEBUG:
                        logger.debug(f"[DEBUG - {function_name}] Leo thang thành công! Nâng quyền từ {self.access} lên {action.access} - không nhận giá trị")
                else:
                    # Đã có quyền ROOT trước đó, không có reward mới 
                    value = 0.0
                    if DEBUG:
                        logger.debug(f"[DEBUG - {function_name}] Leo thang không có giá trị mới (đã có quyền ROOT trước đó)")
                
                result = ActionResult(
                    True,
                    value=value,
                    processes=self.processes,
                    os=self.os,
                    access=action.access
                )
                return next_state, result
            elif DEBUG:
                if not has_proc:
                    logger.debug(f"[DEBUG - {function_name}] Leo thang thất bại - tiến trình {action.process} không có mặt")
                elif not has_os:
                    logger.debug(f"[DEBUG - {function_name}] Leo thang thất bại - OS không phù hợp")
    
        
    
        # action failed due to host config not meeting preconditions
        if DEBUG:
            logger.debug(f"[DEBUG - {function_name}] Hành động thất bại - host không đáp ứng điều kiện cần thiết")
        return next_state, ActionResult(False, 0)

    def observe(self,
                current_observation: Optional[NDArray[np.float32]] = None,
                address: bool = False,
                compromised: bool = False,
                reachable: bool = False,
                discovered: bool = False,
                access: bool = False,
                value: bool = False,
                discovery_value : bool = False,
                services: bool = False,
                processes: bool = False,
                os: bool = False,
                monitoring: bool = False,
                decoy_services: bool = False,
                # ===== BẮT ĐẦU THAY ĐỔI 1.6: Thêm tham số boolean mới cho observe() =====
                alert_first_ip: bool = False,
                alert_second_ip: bool = False,
                alert_third_ip: bool = False,
                alert_fourth_ip: bool = False,
                alert_fifth_ip: bool = False,
                # ===== KẾT THÚC THAY ĐỔI 1.6 =====
                is_attacker: bool = False
                ) -> NDArray[np.float32]:
        """Tạo một vector quan sát (observation) cho host với thông tin được chọn.
        
        Phương thức này tạo ra một vector quan sát chỉ chứa những thông tin được yêu cầu
        thông qua các tham số boolean. Điều này cho phép tạo ra các quan sát một phần
        về host, tuỳ thuộc vào những gì agent được phép biết hoặc đã khám phá được.
        
        Parameters
        ----------
        address : bool, mặc định=False
            Nếu True, bao gồm thông tin địa chỉ subnet và host (dạng one-hot encoding)
        compromised : bool, mặc định=False 
            Nếu True, bao gồm trạng thái xâm nhập (đã bị tấn công thành công chưa)
        reachable : bool, mặc định=False
            Nếu True, bao gồm trạng thái có thể tiếp cận (có thể kết nối tới host này không)
        discovered : bool, mặc định=False
            Nếu True, bao gồm trạng thái đã được khám phá (agent đã biết về host này chưa)
        access : bool, mặc định=False
            Nếu True, bao gồm cấp độ quyền truy cập hiện tại (USER, ADMIN, ROOT...)
        value : bool, mặc định=False
            Nếu True, bao gồm giá trị thưởng khi chiếm được host này
        discovery_value : bool, mặc định=False
            Nếu True, bao gồm giá trị thưởng khi khám phá ra host này
        services : bool, mặc định=False
            Nếu True, bao gồm thông tin về các dịch vụ đang chạy (HTTP, SSH...)
        processes : bool, mặc định=False
            Nếu True, bao gồm thông tin về các tiến trình đang chạy
        os : bool, mặc định=False
            Nếu True, bao gồm thông tin về hệ điều hành của host
        monitoring : bool, mặc định=False
            Nếu True, bao gồm trạng thái giám sát (đang được giám sát hay không)
        decoy_services : bool, mặc định=False
            Nếu True, bao gồm thông tin về các dịch vụ giả mạo đang chạy
        confident : bool, mặc định=False
            Nếu True, bao gồm mức độ tin cậy của host
            
        Returns
        -------
        numpy.ndarray
            Vector quan sát chỉ chứa thông tin được yêu cầu, các phần còn lại là 0
        """
        if self.state_size is None:
            raise ValueError("state_size chưa được khởi tạo")
        # Khởi tạo vector quan sát trống với cùng kích thước như vector trạng thái đầy đủ
        if current_observation is None:
            current_observation = np.zeros(self.state_size, dtype=np.float32)
        
        obs = current_observation.copy()
        
        # Chỉ điền thông tin địa chỉ khi được yêu cầu
        if address:
            # Lấy các slice (phần cắt) của vector tương ứng với thông tin địa chỉ subnet và host
            subnet_slice = self._subnet_address_idx_slice()
            host_slice = self._host_address_idx_slice()
            # Sao chép thông tin địa chỉ từ vector gốc sang vector quan sát
            obs[subnet_slice] = self.vector[subnet_slice]  # Địa chỉ subnet (one-hot encoding)
            obs[host_slice] = self.vector[host_slice]      # Địa chỉ host (one-hot encoding)
        
        # Thêm thông tin về trạng thái xâm nhập nếu được yêu cầu
        if compromised:
            obs[self._compromised_idx] = self.vector[self._compromised_idx]
        
        # Thêm thông tin về khả năng tiếp cận nếu được yêu cầu
        if reachable:
            obs[self._reachable_idx] = self.vector[self._reachable_idx]
        
        # Thêm thông tin về trạng thái đã được khám phá nếu được yêu cầu
        if discovered:
            obs[self._discovered_idx] = self.vector[self._discovered_idx]
        
        # Thêm thông tin về giá trị thưởng khi chiếm được host nếu được yêu cầu
        if value:
            obs[self._value_idx] = self.vector[self._value_idx]
        
        # Thêm thông tin về giá trị thưởng khi khám phá ra host nếu được yêu cầu
        if discovery_value:
            v = self.vector[self._discovery_value_idx]
            obs[self._discovery_value_idx] = v
        
        # Thêm thông tin về cấp độ quyền truy cập nếu được yêu cầu
        if access:
            obs[self._access_idx] = self.vector[self._access_idx]
        
        # Thêm thông tin về hệ điều hành nếu được yêu cầu
        if os:
            # Lấy slice của vector tương ứng với tất cả thông tin OS
            idxs = self._os_idx_slice()
            obs[idxs] = self.vector[idxs]  # Sao chép toàn bộ thông tin OS
        
        # Thêm thông tin về các dịch vụ đang chạy nếu được yêu cầu
        if services:
            # Lấy slice của vector tương ứng với tất cả thông tin dịch vụ
            idxs = self._service_idx_slice()
            if is_attacker:
                # Comment tiếng Việt: attacker nhìn thấy cả real và decoy services
                decoy_slice = self._decoy_services_idx_slice()
                # Ghép real + decoy (nếu active) thành TRUE (1.0)
                merged = (self.vector[idxs] + self.vector[decoy_slice]) > 0
                obs[idxs] = merged.astype(np.float32)
            else:
                obs[idxs] = self.vector[idxs]  # Sao chép toàn bộ thông tin dịch vụ
        
        # Thêm thông tin về các tiến trình đang chạy nếu được yêu cầu
        if processes:
            # Lấy slice của vector tương ứng với tất cả thông tin tiến trình
            idxs = self._process_idx_slice()
            obs[idxs] = self.vector[idxs]  # Sao chép toàn bộ thông tin tiến trình
            
        # Thêm thông tin về trạng thái giám sát nếu được yêu cầu
        if monitoring:
            obs[self._monitoring_idx] = self.vector[self._monitoring_idx]
        
        # Thêm thông tin về dịch vụ giả mạo nếu được yêu cầu
        assert self._decoy_services_start_idx is not None, "_decoy_services_start_idx chưa được khởi tạo"
        assert self.num_services is not None, "num_services chưa được khởi tạo"
        if decoy_services:
            decoy_slice = slice(self._decoy_services_start_idx, 
                                self._decoy_services_start_idx + self.num_services)
            obs[decoy_slice] = self.vector[decoy_slice]
        
        # ===== BẮT ĐẦU THAY ĐỔI 1.6 (tiếp theo): Sao chép dữ liệu alert nếu monitoring bật =====
        if self.vector[self._monitoring_idx] == 1.0: # Kiểm tra monitoring đang bật
            alert_params = [alert_first_ip, alert_second_ip, alert_third_ip, alert_fourth_ip, alert_fifth_ip]
            alert_start_indices = [
                self._alert1_start_idx, self._alert2_start_idx, self._alert3_start_idx,
                self._alert4_start_idx, self._alert5_start_idx
            ]

            for i in range(5):
                if alert_params[i]:
                    start_idx = alert_start_indices[i]
                    if start_idx is not None and self.num_services is not None:
                        alert_slot_slice = slice(start_idx, start_idx + self.num_services)
                        obs[alert_slot_slice] = self.vector[alert_slot_slice]
        # ===== KẾT THÚC THAY ĐỔI 1.6 (tiếp theo) =====
        
        # Trả về vector quan sát đã được điền thông tin theo yêu cầu
        return obs

    def readable(self) -> Dict[str, Union[float, Tuple[int, int], int, bool, AccessLevel, str]]:
        return self.get_readable(self.vector)

    def copy(self) -> "HostVector":
        vector_copy = np.copy(self.vector)
        return HostVector(vector_copy)

    def numpy(self) -> np.ndarray: # type: ignore
        return self.vector

    @classmethod
    def _initialize(cls, 
                address_space_bounds: Tuple[int, int], 
                services: Dict[str, bool], 
                os_info: Dict[str, bool], 
                processes: Dict[str, bool]) -> None:
        """Khởi tạo các thông tin cơ bản cho vector host.
        
        Phương thức này thiết lập các ánh xạ (mapping) giữa các hệ điều hành, dịch vụ, 
        và tiến trình với các chỉ số tương ứng trong vector. Mỗi thành phần của host được lưu ở vị trí nhất định trong vector
        Nó cũng lưu trữ thông tin về giới hạn không gian địa chỉ.
        
        Args:
            address_space_bounds (tuple): Giới hạn không gian địa chỉ (thường là kích thước mạng)
            services (dict): Từ điển chứa thông tin về các dịch vụ có sẵn
            os_info (dict): Từ điển chứa thông tin về các hệ điều hành có sẵn
            processes (dict): Từ điển chứa thông tin về các tiến trình có sẵn
        
        Note:
            - Các ánh xạ được lưu trữ dưới dạng các từ điển trong các biến lớp
            - Phương thức này gọi _update_vector_idxs() để cập nhật các chỉ số vector
            
        Exmample:
            * Tạo một host vector
            address_space_bounds = (2, 3)  * 2 subnet, mỗi subnet tối đa 3 host
            services = {"HTTP": True, "SSH": True, "FTP": True}
            os_info = {"Windows": True, "Linux": True}
            processes = {"Apache": True, "MySQL": True}

            * Gọi _initialize
            HostVector._initialize(address_space_bounds, services, os_info, processes)

            * Kết quả sau khi gọi _initialize và _update_vector_idxs
            * cls.num_os = 2
            * cls.num_services = 3
            * cls.num_processes = 2

            * Vị trí trong vector (sau khi _update_vector_idxs được gọi):
            * cls._subnet_address_idx = 0  * Vị trí bắt đầu cho subnet (2 phần tử)
            * cls._host_address_idx = 2    * Vị trí bắt đầu cho host (3 phần tử) 
            * cls._compromised_idx = 5     * Vị trí cho trạng thái xâm nhập
            * ...
            * cls._os_start_idx = 11       * Vị trí bắt đầu cho OS (2 phần tử)
            * cls._service_start_idx = 13  * Vị trí bắt đầu cho services (3 phần tử)
            * cls._process_start_idx = 16  * Vị trí bắt đầu cho processes (2 phần tử)
            * cls.state_size = 18          * Tổng kích thước vector

            * Ánh xạ (mapping) được tạo ra:
            * cls.os_idx_map = {"Windows": 0, "Linux": 1}
            * cls.service_idx_map = {"HTTP": 0, "SSH": 1, "FTP": 2}
            * cls.process_idx_map = {"Apache": 0, "MySQL": 1}
        """
        cls.os_idx_map = {}
        cls.service_idx_map = {}
        cls.process_idx_map = {}
        cls.address_space_bounds = address_space_bounds
        cls.num_os = len(os_info)
        cls.num_services = len(services)
        cls.num_processes = len(processes)
        cls._update_vector_idxs()
        for os_num, (os_key, os_val) in enumerate(os_info.items()):
            cls.os_idx_map[os_key] = os_num
        for srv_num, (srv_key, srv_val) in enumerate(services.items()):
            cls.service_idx_map[srv_key] = srv_num
        for proc_num, (proc_key, proc_val) in enumerate(processes.items()):
            cls.process_idx_map[proc_key] = proc_num

    @classmethod
    def _update_vector_idxs(cls) -> None:
        """Cập nhật các chỉ số vị trí trong vector trạng thái của host.

        Phương thức này thiết lập các chỉ số vị trí cho từng thành phần trong vector 
        trạng thái của host, bao gồm địa chỉ subnet, địa chỉ host, trạng thái xâm nhập,
        khả năng tiếp cận, trạng thái phát hiện, giá trị, giá trị khi phát hiện,
        quyền truy cập, hệ điều hành, dịch vụ và quy trình.

        Các chỉ số này được sử dụng để xác định vị trí của mỗi thành phần trong vector
        trạng thái, giúp truy xuất và cập nhật thông tin trạng thái một cách hiệu quả.

        Chú ý:
            - Đây là một phương thức lớp (class method) được gọi khi khởi tạo lớp
            - Kết quả cuối cùng xác định kích thước của vector trạng thái (state_size)
            - Các chỉ số được tính toán dựa trên các giới hạn không gian địa chỉ đã định nghĩa
        """
        cls._subnet_address_idx = 0
        assert cls.address_space_bounds is not None and len(cls.address_space_bounds) == 2, "address_space_bounds chưa được khởi tạo hoặc không hợp lệ"
        
        cls._host_address_idx = cls.address_space_bounds[0]
        cls._compromised_idx = (
            cls._host_address_idx + cls.address_space_bounds[1]
        )
        cls._reachable_idx = cls._compromised_idx + 1
        cls._discovered_idx = cls._reachable_idx + 1
        cls._value_idx = cls._discovered_idx + 1
        cls._discovery_value_idx = cls._value_idx + 1
        cls._access_idx = cls._discovery_value_idx + 1
        cls._os_start_idx = cls._access_idx + 1
        # Đảm bảo các biến không phải None trước khi cộng
        assert cls._os_start_idx is not None, "_os_start_idx chưa được khởi tạo"
        assert cls.num_os is not None, "num_os chưa được khởi tạo"
        cls._service_start_idx = cls._os_start_idx + cls.num_os
        
        assert cls._service_start_idx is not None, "_service_start_idx chưa được khởi tạo"
        assert cls.num_services is not None, "num_services chưa được khởi tạo"
        cls._process_start_idx = cls._service_start_idx + cls.num_services
        
        assert cls._process_start_idx is not None, "_process_start_idx chưa được khởi tạo"
        assert cls.num_processes is not None, "num_processes chưa được khởi tạo"
        
        # Định nghĩa các chỉ số liên quan tới bên phòng thủ
        cls._monitoring_idx = cls._process_start_idx + cls.num_processes  # Chỉ số cho trạng thái giám sát (bool)
        cls._decoy_services_start_idx = cls._monitoring_idx + 1  # Vị trí bắt đầu của decoy services (one-hot)
        
        # ===== BẮT ĐẦU THAY ĐỔI 1.2 & 1.3: Điều chỉnh công thức tính toán và cập nhật state_size =====
        cls._alert1_start_idx = cls._decoy_services_start_idx + cls.num_services
        cls._alert2_start_idx = cls._alert1_start_idx + cls.num_services
        cls._alert3_start_idx = cls._alert2_start_idx + cls.num_services
        cls._alert4_start_idx = cls._alert3_start_idx + cls.num_services
        cls._alert5_start_idx = cls._alert4_start_idx + cls.num_services
        
        cls.state_size = cls._alert5_start_idx + cls.num_services
        # ===== KẾT THÚC THAY ĐỔI 1.2 & 1.3 =====

    @classmethod
    def _subnet_address_idx_slice(cls) -> slice:
        if cls._host_address_idx is None:
            raise ValueError("host_address_idx chưa được khởi tạo")
        return slice(cls._subnet_address_idx, cls._host_address_idx)

    @classmethod
    def _host_address_idx_slice(cls) -> slice:
        if cls._host_address_idx is None:
            raise ValueError("host_address_idx chưa được khởi tạo")
        if cls._compromised_idx is None:
            raise ValueError("compromised_idx chưa được khởi tạo")
        return slice(cls._host_address_idx, cls._compromised_idx)

    @classmethod
    def _get_service_idx(cls, srv_num: int) -> int:
        if cls._service_start_idx is None:
            raise ValueError("service_start_idx chưa được khởi tạo")
        return cls._service_start_idx+srv_num

    @classmethod
    def _service_idx_slice(cls) -> slice:
        if cls._service_start_idx is None:
            raise ValueError("service_start_idx chưa được khởi tạo")
        if cls._process_start_idx is None:
            raise ValueError("process_start_idx chưa được khởi tạo")
        return slice(cls._service_start_idx, cls._process_start_idx)

    @classmethod
    def _get_os_idx(cls, os_num: int) -> int:
        if cls._os_start_idx is None:
            raise ValueError("os_start_idx chưa được khởi tạo")
        return cls._os_start_idx+os_num

    @classmethod
    def _os_idx_slice(cls) -> slice:
        if cls._os_start_idx is None:
            raise ValueError("os_start_idx chưa được khởi tạo")
        if cls._service_start_idx is None:
            raise ValueError("service_start_idx chưa được khởi tạo")
        return slice(cls._os_start_idx, cls._service_start_idx)

    @classmethod
    def _get_process_idx(cls, proc_num: int) -> int:
        if cls._process_start_idx is None:
            raise ValueError("process_start_idx chưa được khởi tạo")
        return cls._process_start_idx+proc_num

    @classmethod
    def _process_idx_slice(cls) -> slice:
        # Comment tiếng Việt: Đảm bảo chỉ số bắt đầu của process và chỉ số của monitoring đã được khởi tạo.
        if cls._process_start_idx is None:
            raise ValueError("process_start_idx chưa được khởi tạo")
        # if cls.state_size is None: # Comment tiếng Việt: Không dùng state_size làm điểm dừng nữa
        #     raise ValueError("state_size chưa được khởi tạo")
        if cls._monitoring_idx is None: # Comment tiếng Việt: Điểm dừng mới là _monitoring_idx
             raise ValueError("_monitoring_idx chưa được khởi tạo")
        # Comment tiếng Việt: Slice cho processes bắt đầu từ _process_start_idx và kết thúc ngay trước _monitoring_idx.
        return slice(cls._process_start_idx, cls._monitoring_idx)

    @classmethod
    def get_readable(cls, vector: NDArray[np.float32]) -> Dict[str, Union[float, Tuple[int, int], int, bool, AccessLevel, str]]:
        """Chuyển đổi vector biểu diễn host thành từ điển có thể đọc được cho con người.
        
        Phương thức này chuyển đổi một vector số học biểu diễn trạng thái của host
        thành một từ điển (dictionary) có cấu trúc rõ ràng với các khóa và giá trị
        dễ hiểu. Đây là công cụ hữu ích để hiển thị thông tin host khi debug hoặc
        để người dùng xem trạng thái hệ thống.
        
        Parameters
        ----------
        vector : numpy.ndarray
            Vector số học biểu diễn trạng thái của host (1D numpy array)
            
        Returns
        -------
        dict
            Từ điển chứa thông tin của host dưới dạng dễ đọc với các khóa:
            - Address: tuple (subnet, host) biểu diễn địa chỉ
            - Compromised: bool - host đã bị xâm nhập hay chưa
            - Reachable: bool - host có thể tiếp cận được hay không
            - Discovered: bool - host đã được phát hiện hay chưa
            - Value: float - giá trị khi chiếm quyền root
            - Discovery Value: float - giá trị khi phát hiện host
            - Access: int - mức độ quyền truy cập hiện tại
            - [Tên OS]: bool - trạng thái của từng hệ điều hành
            - [Tên dịch vụ]: bool - trạng thái của từng dịch vụ
            - [Tên tiến trình]: bool - trạng thái của từng tiến trình
            - Monitoring: bool - trạng thái giám sát của host
            - Decoy [Tên dịch vụ]: bool - trạng thái của từng dịch vụ giả mạo
            - Confidence Level: str - mức độ tin cậy ("Nothing", "Low", "Medium", "High")
            
        Examples
        --------
        >>> # Ví dụ với một host đang chạy Linux, HTTP và Apache
        >>> vector = np.zeros(20, dtype=np.float32)  # Giả sử vector có kích thước 20
        >>> # Điền thông tin vào vector (giả định)
        >>> vector[0] = 1.0  # Subnet 1
        >>> vector[2] = 1.0  # Host 0
        >>> vector[4] = 1.0  # Đã xâm nhập
        >>> vector[5] = 1.0  # Có thể tiếp cận
        >>> vector[6] = 1.0  # Đã phát hiện
        >>> vector[7] = 10.0  # Giá trị
        >>> vector[8] = 5.0   # Giá trị phát hiện
        >>> vector[9] = 2.0   # Quyền truy cập ROOT
        >>> vector[11] = 1.0  # Linux (index 1 trong os_idx_map)
        >>> vector[13] = 1.0  # HTTP (index 0 trong service_idx_map)
        >>> vector[16] = 1.0  # Apache (index 0 trong process_idx_map)
        >>> # Điền thông tin bảo mật
        >>> vector[18] = 1.0  # Đang được giám sát
        >>> vector[21] = 1.0  # Dịch vụ giả mạo SSH (index 1)
        >>> vector[24] = 1.0  # Mức độ tin cậy "Medium" (index 2)
        >>>
        >>> # Gọi hàm get_readable
        >>> readable_info = HostVector.get_readable(vector)
        >>> print(readable_info)
        {
            'Address': (1, 0),
            'Compromised': True,
            'Reachable': True,
            'Discovered': True,
            'Value': 10.0,
            'Discovery Value': 5.0,
            'Access': 2.0,
            'Windows': False,
            'Linux': True,
            'HTTP': True,
            'SSH': False,
            'FTP': False,
            'Apache': True,
            'MySQL': False,
            'Monitoring': True,
            'Decoy HTTP': False,
            'Decoy SSH': True,
            'Decoy FTP': False,
            'Confidence Level': 'Medium'
        }
        """
        readable_dict: Dict[str, Union[float, Tuple[int, int], int, bool, AccessLevel, str]] = {}
        hvec = cls(vector)
        readable_dict["Address"] = hvec.address
        readable_dict["Compromised"] = hvec.compromised
        readable_dict["Reachable"] = hvec.reachable
        readable_dict["Discovered"] = hvec.discovered
        readable_dict["Value"] = hvec.value
        readable_dict["Discovery Value"] = hvec.discovery_value
        readable_dict["Access"] = hvec.access
        for os_name in cls.os_idx_map:
            readable_dict[f"{os_name}"] = hvec.is_running_os(os_name)
        for srv_name in cls.service_idx_map:
            readable_dict[f"{srv_name}"] = hvec.is_running_service(srv_name)
        for proc_name in cls.process_idx_map:
            readable_dict[f"{proc_name}"] = hvec.is_running_process(proc_name)
        
        # Thêm các thuộc tính bảo mật mới
        readable_dict["Monitoring"] = bool(hvec.monitoring)
        
        # Thêm thông tin về dịch vụ giả mạo
        for srv_name in cls.service_idx_map:
            srv_num = cls.service_idx_map[srv_name]
            assert cls._decoy_services_start_idx is not None, "_decoy_services_start_idx chưa được khởi tạo"
            is_decoy = bool(vector[cls._decoy_services_start_idx + srv_num])
            readable_dict[f"Decoy {srv_name}"] = is_decoy
            
        # >>> BƯỚC 5.2: Thêm thông tin alert vào dictionary dễ đọc <<<
        readable_dict["Alert First IP"] = hvec.alert_type_first_ip
        # Comment tiếng Việt: Lấy tên mức alert hiện tại cho IP đầu tiên bằng property.
        readable_dict["Alert Second IP"] = hvec.alert_type_second_ip
        # Comment tiếng Việt: Lấy tên mức alert hiện tại cho IP thứ hai bằng property.
        # >>> KẾT THÚC BƯỚC 5.2 <<<
        
        return readable_dict

    @classmethod
    def reset(cls) -> None:
        """Resets any class variables.

        This is used to avoid errors when changing scenarios within a single
        python session
        """
        cls.address_space_bounds = None

    def __repr__(self) -> str:
        return f"Host: {self.address}"

    def __hash__(self) -> int:
        return hash(str(self.vector))

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, HostVector):
            return False
        return np.array_equal(self.vector, other.vector)
