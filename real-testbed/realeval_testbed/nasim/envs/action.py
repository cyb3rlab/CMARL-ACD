"""Action related classes for the NASim environment.

This module contains the different action classes that are used
to implement actions within a NASim environment, along within the
different ActionSpace classes, and the ActionResult class.

Notes
-----

**Actions:**

Every action inherits from the base :class:`Action` class, which defines
some common attributes and functions. Different types of actions
are implemented as subclasses of the Action class.

Action types implemented:

- :class:`Exploit`
- :class:`PrivilegeEscalation`
- :class:`ServiceScan`
- :class:`OSScan`
- :class:`SubnetScan`
- :class:`ProcessScan`
- :class:`NoOp`

**Action Spaces:**

There are two types of action spaces, depending on if you are using flat
actions or not:

- :class:`FlatActionSpace`
- :class:`ParameterisedActionSpace`

"""

import math
import random
from typing import Any, Dict, List, Optional, Tuple, Type, Union, cast
from realeval_testbed.nasim.scenarios.scenario import Scenario
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from realeval_testbed.nasim.envs.utils import AccessLevel, ALERT_LEVELS, alert_level_idx_map

class Action:
    """The base abstract action class in the environment

    There are multiple types of actions (e.g. exploit, scan, etc.), but every
    action has some common attributes.

    ...

    Attributes
    ----------
    name : str
        the name of action
    target : Union[Tuple[int, int], str]
        The target of the action. Can be:
        - A (subnet, host) address tuple for actions targeting specific hosts.
        - A string identifier (e.g., "IP1", "IP2") for actions like IP blocking.
    cost : float
        the cost of performing the action
    prob : float
        the success probability of the action. This is the probability that
        the action works given that it's preconditions are met. E.g. a remote
        exploit targeting a host that you cannot communicate with will always
        fail. For deterministic actions this will be 1.0.
    req_access : AccessLevel,
        the required access level to perform action. For for on host actions
        (i.e. subnet scan, process scan, and privilege escalation) this will
        be the access on the target (if target is a host address). For remote
        actions (i.e. service scan, os scan, and exploits) this will be the
        access on a pivot host (i.e. a compromised host that can reach the
        target). For actions with string targets (like IPBlock), this might
        not be directly applicable or could represent access needed on the
        firewall/control point.
    """

    def __init__(self,
                 name: str,
                 target: Union[Tuple[int, int], str],
                 cost: float,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        name : str
            name of action
        target : Union[Tuple[int, int], str]
            address tuple (subnet, host) or string identifier of the target
        cost : float
            cost of performing action
        prob : float, optional
            probability of success for a given action (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        assert 0 <= prob <= 1.0
        self.name = name
        self.target = target
        self.cost = cost
        self.prob = prob
        self.req_access = req_access

    def is_exploit(self) -> bool:
        """Check if action is an exploit

        Returns
        -------
        bool
            True if action is exploit, otherwise False
        """
        return isinstance(self, Exploit)

    def is_privilege_escalation(self) -> bool:
        """Check if action is privilege escalation action

        Returns
        -------
        bool
            True if action is privilege escalation action, otherwise False
        """
        return isinstance(self, PrivilegeEscalation)

    def is_scan(self) -> bool:
        """Check if action is a scan

        Returns
        -------
        bool
            True if action is scan, otherwise False
        """
        return isinstance(self, (ServiceScan, OSScan, SubnetScan, ProcessScan))

    def is_remote(self) -> bool:
        """Check if action is a remote action

        A remote action is one where the target host is a remote host (i.e. the
        action is not performed locally on the target)

        Returns
        -------
        bool
            True if action is remote, otherwise False
        """
        return isinstance(self, (ServiceScan, OSScan, Exploit))

    def is_service_scan(self) -> bool:
        """Check if action is a service scan

        Returns
        -------
        bool
            True if action is service scan, otherwise False
        """
        return isinstance(self, ServiceScan)

    def is_os_scan(self) -> bool:
        """Check if action is an OS scan

        Returns
        -------
        bool
            True if action is an OS scan, otherwise False
        """
        return isinstance(self, OSScan)

    def is_subnet_scan(self) -> bool:
        """Check if action is a subnet scan

        Returns
        -------
        bool
            True if action is a subnet scan, otherwise False
        """
        return isinstance(self, SubnetScan)

    def is_process_scan(self) -> bool:
        """Check if action is a process scan

        Returns
        -------
        bool
            True if action is a process scan, otherwise False
        """
        return isinstance(self, ProcessScan)

    def is_noop(self) -> bool:
        """Check if action is a do nothing action.

        Returns
        -------
        bool
            True if action is a noop action, otherwise False
        """
        return isinstance(self, NoOpDefender) or isinstance(self, NoOpAttacker)
    
    def is_block_ip(self) -> bool:
        """Kiểm tra xem hành động có phải là chặn IP hay không

        Returns
        -------
        bool
            True nếu hành động là chặn IP, ngược lại False
        """
        return isinstance(self, IPBlock)

    def is_decoy_services(self) -> bool:
        """Kiểm tra xem hành động có phải là tạo dịch vụ mồi nhử hay không

        Returns
        -------
        bool
            True nếu hành động là tạo dịch vụ mồi nhử, ngược lại False
        """
        return isinstance(self, DecoyServices)

    def is_toogle_services(self) -> bool:
        """Kiểm tra xem hành động có phải là tắt dịch vụ hay không

        Returns
        -------
        bool
            True nếu hành động là tắt dịch vụ, ngược lại False
        """
        return isinstance(self, ToogleServices)

    def is_toggle_monitoring(self) -> bool:
        """Kiểm tra xem hành động có phải là bật/tắt giám sát hay không

        Returns
        -------
        bool
            True nếu hành động là bật/tắt giám sát, ngược lại False
        """
        return isinstance(self, ToggleMonitoring)

    def is_normal_access(self) -> bool:
        """Kiểm tra xem hành động có phải là truy cập bình thường không."""
        return isinstance(self, NormalAccess)

    def __str__(self) -> str:
        return (f"{self.__class__.__name__}: "
                f"target={self.target}, "
                f"cost={self.cost:.2f}, "
                f"prob={self.prob:.2f}, "
                f"req_access={self.req_access}")

    def __hash__(self) -> int:
        return hash(self.__str__())

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, type(self)):
            return False
        # Check target equality considering both tuple and string types
        if self.target != other.target:
            return False
        if not (math.isclose(self.cost, other.cost)
                and math.isclose(self.prob, other.prob)):
            return False
        return self.req_access == other.req_access

class NormalAccess(Action):
    """Hành động mô phỏng truy cập bình thường của người dùng."""
    def __init__(self, 
                 target: Tuple[int, int], 
                 service: str,
                 cost: float = 0.0, # Chi phí bằng 0 cho người dùng bình thường
                 **kwargs: Any) -> None:
        
        super().__init__(
            name="normal_access", 
            target=target, 
            cost=cost, 
            prob=1.0, # Giả định truy cập thành công nếu có thể
            req_access=AccessLevel.NONE, 
            **kwargs
        )
        
        self.service = service

    def __str__(self) -> str:
        # Ghi đè __str__ để hiển thị thông tin rõ ràng hơn
        service_str = f", service={self.service}" if self.service else ""
        return (f"{self.__class__.__name__}: "
                f"target={self.target}{service_str}, "
                f"cost={self.cost:.2f}")

class Exploit(Action):
    """An Exploit action in the environment

    Inherits from the base Action Class.

    ...

    Attributes
    ----------
    service : str
        the service targeted by exploit
    os : str
        the OS targeted by exploit. If None then exploit works for all OSs.
    access : int
        the access level gained on target if exploit succeeds.
    """

    def __init__(self,
                 name: str,
                 target: Tuple[int, int],
                 cost: float,
                 service: str,
                 os: Optional[str] = None,
                 access: int = 0,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            address of target
        cost : float
            cost of performing action
        service : str
            the target service
        os : str, optional
            the target OS of exploit, if None then exploit works for all OS
            (default=None)
        access : int, optional
            the access level gained on target if exploit succeeds (default=0)
        prob : float, optional
            probability of success (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        super().__init__(name=name,
                         target=target,
                         cost=cost,
                         prob=prob,
                         req_access=req_access)
        self.os = os
        self.service = service
        self.access = access

    def __str__(self) -> str:
        return (f"{super().__str__()}, os={self.os}, "
                f"service={self.service}, access={self.access}")

    def __eq__(self, other: object) -> bool:
        if not super().__eq__(other):
            return False
        
        if not isinstance(other, Exploit):
            return False
        
        return self.service == other.service \
            and self.os == other.os \
            and self.access == other.access


class PrivilegeEscalation(Action):
    """A privilege escalation action in the environment

    Inherits from the base Action Class.

    ...

    Attributes
    ----------
    process : str
        the process targeted by the privilege escalation. If None the action
        works independent of a process
    os : str
        the OS targeted by privilege escalation. If None then action works
        for all OSs.
    access : int
        the access level resulting from privilege escalation action
    """

    def __init__(self,
                 name: str,
                 target: Tuple[int, int],
                 cost: float,
                 access: AccessLevel,
                 process: Optional[str] = None,
                 os: Optional[str] = None,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            address of target
        cost : float
            cost of performing action
        access : int
            the access level resulting from the privilege escalation
        process : str, optional
            the target process, if None the action does not require a process
            to work (default=None)
        os : str, optional
            the target OS of privilege escalation action, if None then action
            works for all OS (default=None)
        prob : float, optional
            probability of success (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        super().__init__(name=name,
                         target=target,
                         cost=cost,
                         prob=prob,
                         req_access=req_access)
        self.access = access
        self.os = os
        self.process = process

    def __str__(self) -> str:
        return (f"{super().__str__()}, os={self.os}, "
                f"process={self.process}, access={self.access}")

    def __eq__(self, other: object) -> bool:
        if not super().__eq__(other):
            return False
        
        if not isinstance(other, PrivilegeEscalation):
            return False
        
        return self.process == other.process \
            and self.os == other.os \
            and self.access == other.access


class ServiceScan(Action):
    """A Service Scan action in the environment

    Inherits from the base Action Class.
    """

    def __init__(self,
                 target: Tuple[int, int],
                 cost: float,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            address of target
        cost : float
            cost of performing action
        prob : float, optional
            probability of success for a given action (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        super().__init__("service_scan",
                         target=target,
                         cost=cost,
                         prob=prob,
                         req_access=req_access,
                         **kwargs)


class OSScan(Action):
    """An OS Scan action in the environment

    Inherits from the base Action Class.
    """

    def __init__(self,
                 target: Tuple[int, int],
                 cost: float,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            address of target
        cost : float
            cost of performing action
        prob : float, optional
            probability of success for a given action (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        super().__init__("os_scan",
                         target=target,
                         cost=cost,
                         prob=prob,
                         req_access=req_access,
                         **kwargs)


class SubnetScan(Action):
    """A Subnet Scan action in the environment

    Inherits from the base Action Class.
    """

    def __init__(self,
                 target: Tuple[int, int],
                 cost: float,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            address of target
        cost : float
            cost of performing action
        prob : float, optional
            probability of success for a given action (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        super().__init__("subnet_scan",
                         target=target,
                         cost=cost,
                         prob=prob,
                         req_access=req_access,
                         **kwargs)


class ProcessScan(Action):
    """A Process Scan action in the environment

    Inherits from the base Action Class.
    """

    def __init__(self,
                 target: Tuple[int, int],
                 cost: float,
                 prob: float = 1.0,
                 req_access: AccessLevel = AccessLevel.USER,
                 **kwargs: Any) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            address of target
        cost : float
            cost of performing action
        prob : float, optional
            probability of success for a given action (default=1.0)
        req_access : AccessLevel, optional
            the required access level to perform action
            (default=AccessLevel.USER)
        """
        super().__init__("process_scan",
                         target=target,
                         cost=cost,
                         prob=prob,
                         req_access=req_access,
                         **kwargs)


class NoOpAttacker(Action):
    """A do nothing action in the environment

    Inherits from the base Action Class
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(name="noop",
                         target=(1, 0),
                         cost=0.5,
                         prob=1.0,
                         req_access=AccessLevel.NONE)
        
class NoOpDefender(Action):
    """A do nothing action in the environment

    Inherits from the base Action Class
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(name="noop",
                         target=(1, 0),
                         cost=0,
                         prob=1.0,
                         req_access=AccessLevel.NONE)


# Defense Action Definitions
class IPBlock(Action):
    """Hành động chặn địa chỉ IP trong môi trường
    
    Kế thừa từ lớp Action cơ sở.
    Cho phép chặn hoàn toàn truy cập từ/đến một địa chỉ IP cụ thể (dạng string).
    """
    
    def __init__(
        self,
        target: str,  # Thay đổi: Target là string (địa chỉ IP)
        cost: float,
    ) -> None:
        """
        Parameters
        ---------
        target : str
            Địa chỉ IP (dạng string) của mục tiêu cần chặn (ví dụ: attacker_ip).
        cost : float
            chi phí thực hiện hành động
        """
        super().__init__(
            name="ip_block",
            target=target, # Removed type: ignore as base class now supports str
            cost=cost
        )
        # Lưu ý: Cần đảm bảo logic xử lý trong môi trường (env.step)
        # có thể xử lý target dạng string cho hành động IPBlock.
        
    def get_other_intensity_level(self) -> str:
        raise NotImplementedError(f"'{self.__class__.__name__}' action does not have intensity levels.")
        
        
class DecoyServices(Action):
    """Hành động tạo dịch vụ mồi nhử trong môi trường
    
    Kế thừa từ lớp Action cơ sở.
    Tạo ra các dịch vụ giả để đánh lừa kẻ tấn công.
    """
    
    def __init__(
        self,
        target: Tuple[int, int],
        cost: float,
        service_type: str = "http",  # Loại dịch vụ mồi nhử
    ) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            địa chỉ của máy chủ để đặt dịch vụ mồi nhử
        cost : float
            chi phí thực hiện hành động
        service_type : str, optional
            loại dịch vụ mồi nhử (mặc định="http")
        duration : int, optional
            số bước dịch vụ mồi tồn tại (mặc định=10)
        detection_prob : float, optional
            xác suất phát hiện kẻ tấn công tương tác với mồi nhử (mặc định=0.7)
        prob : float, optional
            xác suất thành công của việc thiết lập mồi nhử (mặc định=1.0)
        req_access : AccessLevel, optional
            quyền truy cập cần thiết (mặc định=AccessLevel.USER)
        """
        super().__init__(
            name="decoy_services",
            target=target,
            cost=cost,
        )
        self.service_type = service_type
        
    def get_other_intensity_level(self) -> str:
        raise NotImplementedError(f"'{self.__class__.__name__}' action does not have intensity levels.")

class ToogleServices(Action):
    """Hành động tắt dịch vụ trong môi trường
    
    Kế thừa từ lớp Action cơ sở.
    Cho phép tắt các dịch vụ dễ bị tấn công để giảm bề mặt tấn công.
    """
    
    def __init__(
        self,
        target: Tuple[int, int],
        cost: float,
        service_name: Optional[str] = None,  # Tên dịch vụ cần tắt
    ) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            địa chỉ của máy chủ chứa dịch vụ cần tắt
        cost : float
            chi phí thực hiện hành động
        service_name : str, optional
            tên dịch vụ cụ thể cần tắt (mặc định=None)
        duration : int, optional
            số bước dịch vụ bị tắt (mặc định=5)
        """
        super().__init__(
            name="disable_services",
            target=target,
            cost=cost,
        )
        self.service_name = service_name
        
    def get_other_intensity_level(self) -> str:
        raise NotImplementedError(f"'{self.__class__.__name__}' action does not have intensity levels.")
        
class ToggleMonitoring(Action):
    """Hành động chuyển đổi trạng thái giám sát trong môi trường
    
    Kế thừa từ lớp Action cơ sở.
    Chuyển đổi trạng thái của hệ thống giám sát trên một máy chủ 
    (nếu đang bật thì tắt, nếu đang tắt thì bật).
    """
    
    def __init__(
        self,
        target: Tuple[int, int],
        cost: float,
        **kwargs: Any
    ) -> None:
        """
        Parameters
        ---------
        target : (int, int)
            địa chỉ của máy chủ để bật/tắt giám sát
        cost : float
            chi phí thực hiện hành động
        enable : bool, optional
            True để bật, False để tắt giám sát (mặc định=True)
        req_access : AccessLevel, optional
            quyền truy cập cần thiết (mặc định=AccessLevel.USER)
        """
        super().__init__(
            name="toggle_monitoring",
            target=target,
            cost=cost,
            **kwargs
        )
        
    def get_other_intensity_level(self) -> str:
        raise NotImplementedError(f"'{self.__class__.__name__}' action does not have intensity levels.")
        

class ActionResult:
    """Một lớp dữ liệu để lưu trữ kết quả của một Action.

    Các kết quả này sau đó được sử dụng để cập nhật trạng thái và quan sát đầy đủ.

    ...

    Attributes
    ----------
    success : bool
        True nếu exploit/scan thành công, False nếu không thành công
    value : float
        giá trị nhận được từ hành động. Là giá trị của host nếu khai thác thành công,
        ngược lại là 0
    services : dict
        các dịch vụ được xác định bởi hành động
    os : dict
        OS được xác định bởi hành động
    processes : dict
        các tiến trình được xác định bởi hành động
    access : dict
        quyền truy cập đạt được từ hành động
    discovered : dict
        các địa chỉ host được phát hiện bởi hành động
    connection_error : bool
        True nếu hành động thất bại do lỗi kết nối (ví dụ: không thể
        kết nối đến mục tiêu)
    permission_error : bool
        True nếu hành động thất bại do lỗi quyền truy cập (ví dụ: mức quyền
        truy cập không đủ để thực hiện hành động)
    undefined_error : bool
        True nếu hành động thất bại do lỗi không xác định (ví dụ: thất bại
        ngẫu nhiên của exploit)
    newly_discovered : dict
        các địa chỉ host được phát hiện lần đầu tiên bởi hành động
    """

    def __init__(self,
                 success: bool,
                 value: float = 0.0,
                 services: Optional[Dict[str, float]] = None,
                 os: Optional[Dict[str, float]] = None,
                 processes: Optional[Dict[str, float]] = None,
                 access: Optional[Union[AccessLevel, Dict[str, int]]] = None,
                 discovered: Optional[Dict[Tuple[int, int], bool]] = None,
                 connection_error : Optional[bool]= False,
                 permission_error: Optional[bool]= False,
                 undefined_error: Optional[bool] = False,
                 newly_discovered: Optional[Dict[Tuple[int, int], bool]] = None,
                 # Thêm tham số info dành cho hành động mới khác với các kiểu của attacker và defender (hành động normal)
                 extra_info: Optional[Dict[str, Any]] = None,
                 ) -> None:
        """
        Parameters
        ----------
        success : bool
            True nếu exploit/scan thành công, False nếu không thành công
        value : float, optional
            giá trị nhận được từ hành động (mặc định=0.0)
        services : dict, optional
            các dịch vụ được xác định bởi hành động (mặc định=None={})
        os : dict, optional
            hệ điều hành được xác định bởi hành động (mặc định=None={})
        processes : dict, optional
            các tiến trình được xác định bởi hành động (mặc định=None={})
        access : dict, optional
            quyền truy cập đạt được từ hành động (mặc định=None={})
        discovered : dict, optional
            các địa chỉ máy chủ được phát hiện bởi hành động (mặc định=None={})
        connection_error : bool, optional
            True nếu hành động thất bại do lỗi kết nối (mặc định=False)
        permission_error : bool, optional
            True nếu hành động thất bại do lỗi quyền truy cập (mặc định=False)
        undefined_error : bool, optional
            True nếu hành động thất bại do lỗi không xác định (mặc định=False)
        newly_discovered : dict, optional
            các địa chỉ máy chủ được phát hiện lần đầu tiên bởi hành động (mặc định=None)
        info : dict, optional
            Thông tin bổ sung về kết quả hành động (mặc định={}).
        """
        self.success = success
        self.value = value
        self.services = {} if services is None else services
        self.os = {} if os is None else os
        self.processes = {} if processes is None else processes
        self.access = {} if access is None else access
        self.discovered = {} if discovered is None else discovered
        self.connection_error = connection_error
        self.permission_error = permission_error
        self.undefined_error = undefined_error
        if newly_discovered is not None:
            self.newly_discovered = newly_discovered
        else:
            self.newly_discovered = {}
        
        self._extra_info: Dict[str, Any] = {} if extra_info is None else extra_info.copy()
        
    def get_extra_info(self) -> Dict[str, Any]:
        """Lấy dictionary chứa thông tin bổ sung về kết quả hành động. (dành cho hành động mới - Hành động Normal)

        Returns
        -------
        dict
            Một bản sao của dictionary thông tin bổ sung (_extra_info).
        """
        # Comment tiếng Việt: Trả về một bản sao của _extra_info để đảm bảo tính đóng gói.
        return self._extra_info.copy()

    def info(self) -> dict: # type: ignore
        """Get results as dict

        Returns
        -------
        dict
            action results information
        """
        return dict(
            success=self.success,
            value=self.value,
            services=self.services,
            os=self.os,
            processes=self.processes,
            access=self.access,
            discovered=self.discovered,
            connection_error=self.connection_error,
            permission_error=self.permission_error,
            undefined_error=self.undefined_error,
            newly_discovered=self.newly_discovered
        )

    def __str__(self) -> str:
        """Trả về biểu diễn chuỗi của đối tượng ActionResult."""
        # Comment tiếng Việt: Lấy dictionary từ method info() cũ.
        core_info = self.info()
        output = ["ActionResult:"]
        for k, val in core_info.items():
            # Chỉ hiển thị nếu có giá trị "thú vị"
            if (isinstance(val, bool) and val) or \
               (isinstance(val, dict) and val) or \
               (not isinstance(val, (bool, dict)) and val is not None and val != 0.0):
                 output.append(f"  {k}={val}")

        # Comment tiếng Việt: Thêm nội dung của _extra_info vào output nếu nó không rỗng.
        if self._extra_info:
            output.append("  extra_info={")
            for k_info, v_info in self._extra_info.items():
                output.append(f"    {k_info}: {v_info}")
            output.append("  }")

        # Comment tiếng Việt: Nối các dòng lại thành một chuỗi.
        return "\n".join(output)


class FlatActionSpace(spaces.Discrete):
    """Không gian hành động phẳng cho môi trường NASim.

    Kế thừa và triển khai không gian hành động gym.spaces.Discrete

    ...

    Attributes
    ----------
    n : int
        số lượng hành động trong không gian hành động
    actions : list of Actions
        danh sách các hành động trong không gian hành động
    """

    def __init__(self, scenario: Scenario):
        """Khởi tạo không gian hành động phẳng.
        
        Tạo một không gian hành động đơn giản, trong đó mỗi hành động được đại diện 
        bởi một số nguyên từ 0 đến n-1, với n là tổng số hành động có thể thực hiện.
        
        Parameters
        ---------
        scenario : Scenario
            Đối tượng kịch bản mô tả môi trường mạng
        """
        # Tạo danh sách tất cả các hành động có thể thực hiện trong môi trường
        # bao gồm các hành động quét, khai thác lỗ hổng, leo thang đặc quyền cho mỗi máy chủ
        self.actions = load_action_list(scenario)
        
        # Gọi constructor của lớp cha (spaces.Discrete) với số lượng hành động
        # Điều này tạo nên một không gian hành động rời rạc với n phần tử (0 đến n-1)
        super().__init__(len(self.actions))

    def get_action(self, action_idx: int) -> Action:
        """Lấy đối tượng Action tương ứng với chỉ số hành động.
        
        Chuyển đổi từ chỉ số hành động (số nguyên) sang đối tượng Action đầy đủ
        có thể được thực hiện trong môi trường.

        Parameters
        ----------
        action_idx : int
            Chỉ số hành động (số nguyên từ 0 đến n-1)

        Returns
        -------
        Action
            Đối tượng Action tương ứng với chỉ số
            
        Raises
        ------
        AssertionError
            Nếu action_idx không phải là số nguyên
        """
        # Kiểm tra nếu action_idx là kiểu dữ liệu numpy (như numpy.int64)
        if hasattr(action_idx, 'dtype'):
            # Chuyển đổi về kiểu int chuẩn của Python
            action_idx = int(action_idx)
            
        # Đảm bảo action_idx là số nguyên
        assert isinstance(action_idx, int), \
            ("Khi sử dụng không gian hành động phẳng, hành động phải là số nguyên"
            f" hoặc đối tượng Action: {action_idx} không hợp lệ")
            
        # Trả về đối tượng Action tương ứng từ danh sách actions
        return self.actions[action_idx]


class ParameterisedActionSpace(spaces.MultiDiscrete):
    """Không gian hành động tham số hóa cho môi trường NASim.
    
    Kế thừa và triển khai gymnasium.spaces.MultiDiscrete, trong đó
    mỗi chiều đại diện cho một tham số hành động khác nhau.
    
    Các tham số hành động (theo thứ tự) là:
    
    0. Loại hành động = [0, 5]
       Trong đó:
         0=Exploit (Khai thác lỗ hổng),
         1=PrivilegeEscalation (Leo thang đặc quyền),
         2=ServiceScan (Quét dịch vụ),
         3=OSScan (Quét hệ điều hành),
         4=SubnetScan (Quét mạng con),
         5=ProcessScan (Quét tiến trình),
         
    1. Subnet = [0, #subnets-1]
       (trừ 1 vì chúng ta không tính subnet internet)
       
    2. Host = [0, max subnets size-1]
    
    3. OS = [0, #OS]
       Trong đó 0=None (không có).
       
    4. Service = [0, #services - 1]
    
    5. Process = [0, #processes]
       Trong đó 0=None (không có).
       
    Lưu ý rằng OS, Service và Process chỉ quan trọng đối với 
    hành động khai thác và leo thang đặc quyền.
    
    ...
    
    Attributes
    ----------
    nvec : Numpy.Array
        Vector chứa kích thước của mỗi tham số
    actions : list of Actions
        Danh sách tất cả các hành động trong không gian hành động
    """

    # Định nghĩa các loại hành động được hỗ trợ
    # Thứ tự này tương ứng với giá trị tham số đầu tiên (action_vec[0])
    action_types = [
        Exploit,               # 0: Khai thác lỗ hổng từ xa
        PrivilegeEscalation,   # 1: Leo thang đặc quyền
        ServiceScan,           # 2: Quét dịch vụ
        OSScan,                # 3: Quét hệ điều hành
        SubnetScan,            # 4: Quét mạng con
        ProcessScan            # 5: Quét tiến trình
    ]

    def __init__(self, scenario: Scenario) -> None:
        """Khởi tạo không gian hành động tham số hóa.
        
        Parameters
        ----------
        scenario : Scenario
            Đối tượng kịch bản mô tả môi trường mạng
        """
        # Lưu trữ kịch bản để sử dụng sau này
        self.scenario = scenario
        
        # Tạo danh sách đầy đủ các hành động có thể thực hiện 
        # (không sử dụng trực tiếp nhưng cần để duy trì tương thích)
        self.actions = load_action_list(scenario)

        # Xác định giới hạn cho từng tham số của vector hành động
        # Mỗi phần tử xác định số lượng giá trị khác nhau cho một tham số
        nvec = [
            len(self.action_types),                # Số loại hành động
            len(self.scenario.subnets)-1,          # Số subnet (trừ internet)
            max(self.scenario.subnets),            # Số host tối đa trong bất kỳ subnet nào
            self.scenario.num_os+1,                # Số OS (+1 cho None)
            self.scenario.num_services,            # Số dịch vụ
            self.scenario.num_processes            # Số tiến trình
        ]

        # Gọi constructor của lớp cha với vector kích thước tham số
        super().__init__(nvec)

    def get_action(self, action_vec: Union[List[int], Tuple[int, ...], NDArray[np.float32]]) -> Action:
        """Chuyển đổi vector tham số thành đối tượng Action.
        
        Phương thức này lấy vector tham số (thường do agent trả về) và
        chuyển đổi thành một đối tượng Action có thể được thực hiện
        trong môi trường.

        Parameters
        ----------
        action_vector : list of ints, tuple of ints, hoặc Numpy.Array
            Vector tham số hành động

        Returns
        -------
        Action
            Đối tượng Action tương ứng

        Notes
        -----
        1. Nếu số host được chỉ định trong vector hành động lớn hơn
           số host trong subnet đã chỉ định, thì số host sẽ được tính
           là host# % subnet_size.
        2. Nếu hành động là exploit mà các tham số không khớp với
           bất kỳ định nghĩa exploit nào trong kịch bản, một hành động
           NoOp (không làm gì) sẽ được trả về với chi phí bằng 0.
        """
        # Kiểm tra kiểu dữ liệu của tham số đầu vào
        assert isinstance(action_vec, (list, tuple, np.ndarray)), \
            ("Khi sử dụng không gian hành động tham số hóa, hành động phải là một đối tượng Action, "
             f"một list hoặc một mảng numpy: {action_vec} không hợp lệ")
        
        # Lấy lớp hành động dựa trên tham số đầu tiên
        a_class = self.action_types[action_vec[0]]
        
        # Cần cộng thêm 1 cho subnet để tính đến subnet Internet (thường là subnet 0)
        subnet = action_vec[1]+1
        
        # Đảm bảo host nằm trong giới hạn của subnet được chọn bằng phép toán modulo
        host = action_vec[2] % self.scenario.subnets[subnet]

        # Tạo địa chỉ mục tiêu từ subnet và host
        target = (subnet, host)

        # Xử lý các trường hợp hành động quét (không phải Exploit hoặc PrivilegeEscalation)
        if a_class not in (Exploit, PrivilegeEscalation):
            # Có thể bỏ qua các tham số khác vì không liên quan đến hành động quét
            kwargs = self._get_scan_action_def(a_class)
            # Tạo và trả về đối tượng hành động quét phù hợp
            
            action = a_class(target=target, **kwargs)
            
            return cast(Action, action)

        # Xử lý tham số OS: nếu là 0 thì không có OS cụ thể, nếu không thì lấy OS tương ứng
        os = None if action_vec[3] == 0 else self.scenario.os[action_vec[3]-1]

        # Xử lý các trường hợp Exploit (khai thác lỗ hổng)
        if a_class == Exploit:
            # Cần đảm bảo lựa chọn hợp lệ và lấy các tham số cố định (name, cost, prob, access)
            service = self.scenario.services[action_vec[4]]
            # Kiểm tra và lấy định nghĩa exploit cho service và OS cụ thể
            a_def = self._get_exploit_def(service, os)
        else:
            # Xử lý các trường hợp PrivilegeEscalation (leo thang đặc quyền)
            # Cần đảm bảo lựa chọn hợp lệ và lấy các tham số cố định
            proc = self.scenario.processes[action_vec[5]]
            # Kiểm tra và lấy định nghĩa privilege escalation cho process và OS cụ thể
            a_def = self._get_privesc_def(proc, os)

        # Nếu không tìm thấy định nghĩa phù hợp, trả về hành động NoOp (không làm gì)
        if a_def is None:
            return NoOp()
            
        # Tạo và trả về đối tượng Action với các tham số đã lấy được
        return a_class(target=target, **a_def) # type: ignore

    def _get_scan_action_def(self, a_class: Type[Action]) -> Dict[str, float]:
        """Lấy các hằng số cho định nghĩa hành động quét
        
        Phương thức này trả về một từ điển chứa chi phí phù hợp cho
        loại hành động quét dựa trên kịch bản.
        
        Parameters
        ----------
        a_class : class
            Lớp hành động quét (ServiceScan, OSScan, SubnetScan, ProcessScan)
            
        Returns
        -------
        dict
            Từ điển chứa chi phí của hành động quét
            
        Raises
        ------
        TypeError
            Nếu loại hành động không được hỗ trợ
        """
        # Lấy chi phí phù hợp cho từng loại hành động quét
        if a_class == ServiceScan:
            cost = self.scenario.service_scan_cost
        elif a_class == OSScan:
            cost = self.scenario.os_scan_cost
        elif a_class == SubnetScan:
            cost = self.scenario.subnet_scan_cost
        elif a_class == ProcessScan:
            cost = self.scenario.process_scan_cost
        else:
            # Báo lỗi nếu loại hành động không được hỗ trợ
            raise TypeError(f"Không được triển khai cho lớp hành động {a_class}")
            
        # Trả về từ điển với chi phí
        return {"cost": cost}

    def _get_exploit_def(self, service: str, os: Union[str, None]) -> Union[Dict[str, Union[str, int, float]],  None]:
        """Kiểm tra xem tham số exploit có hợp lệ không
        
        Phương thức này kiểm tra xem có tồn tại exploit cho dịch vụ 
        và hệ điều hành được chỉ định hay không.
        
        Parameters
        ----------
        service : str
            Tên dịch vụ mục tiêu
        os : str
            Tên hệ điều hành mục tiêu
            
        Returns
        -------
        dict or None
            Nếu tồn tại exploit phù hợp, trả về từ điển chứa thông tin exploit
            Nếu không, trả về None
        """
        # Lấy bảng ánh xạ exploit từ kịch bản
        e_map = self.scenario.exploit_map
        
        # Kiểm tra xem dịch vụ có nằm trong bảng ánh xạ không
        if service not in e_map:
            return None
            
        # Kiểm tra xem OS có nằm trong bảng ánh xạ của dịch vụ không
        if os not in e_map[service]:
            return None
            
        # Nếu có, trả về thông tin định nghĩa exploit
        return e_map[service][os]

    def _get_privesc_def(self, proc: str, os: Union[str, None]) -> Union[Dict[str, Union[ str, int, float]], None]:
        """Kiểm tra xem tham số leo thang đặc quyền có hợp lệ không
        
        Phương thức này kiểm tra xem có tồn tại kỹ thuật leo thang đặc quyền
        cho tiến trình và hệ điều hành được chỉ định hay không.
        
        Parameters
        ----------
        proc : str
            Tên tiến trình mục tiêu
        os : str
            Tên hệ điều hành mục tiêu
            
        Returns
        -------
        dict or None
            Nếu tồn tại kỹ thuật leo thang đặc quyền phù hợp, trả về từ điển chứa thông tin
            Nếu không, trả về None
        """
        # Lấy bảng ánh xạ privilege escalation từ kịch bản
        pe_map = self.scenario.privesc_map
        
        # Kiểm tra xem tiến trình có nằm trong bảng ánh xạ không
        if proc not in pe_map:
            return None
            
        # Kiểm tra xem OS có nằm trong bảng ánh xạ của tiến trình không
        if os not in pe_map[proc]:
            return None
            
        # Nếu có, trả về thông tin định nghĩa privilege escalation
        return pe_map[proc][os]
    
    
def load_action_list(scenario: Scenario) -> List[Action]:
    """Tải danh sách các hành động có thể thực hiện trong môi trường dựa trên kịch bản

    Parameters
    ----------
    scenario : Scenario
        Đối tượng kịch bản chứa thông tin về mạng và các hành động có thể

    Returns
    -------
    list
        Danh sách tất cả các hành động có thể thực hiện trong môi trường
    """
    # Kiểm tra xem scenario có thuộc tính services không và có rỗng không
    # Nếu không có, raise Exception để báo lỗi rõ ràng
    if not hasattr(scenario, 'services') or not scenario.services:
        # Báo lỗi nếu không có danh sách dịch vụ trong kịch bản
        raise Exception("Kịch bản (scenario) phải có thuộc tính 'services' chứa danh sách các dịch vụ. Vui lòng kiểm tra lại file kịch bản!")
    
    # Khởi tạo danh sách rỗng để chứa tất cả các hành động
    action_list: List[Action] = []
    
    # Duyệt qua từng địa chỉ máy chủ trong không gian địa chỉ của kịch bản
    # Mỗi địa chỉ có dạng (subnet_id, host_id)
    for address in scenario.address_space:
        # Thêm hành động quét dịch vụ (ServiceScan) cho máy chủ này
        # Hành động này giúp phát hiện các dịch vụ đang chạy trên máy chủ mục tiêu
        action_list.append(
            ServiceScan(address, scenario.service_scan_cost)
        )
        
        # Thêm hành động quét hệ điều hành (OSScan) cho máy chủ này
        # Giúp xác định hệ điều hành đang chạy trên máy chủ mục tiêu
        action_list.append(
            OSScan(address, scenario.os_scan_cost)
        )
        
        # Thêm hành động quét subnet (SubnetScan) cho máy chủ này
        # Giúp phát hiện các máy chủ khác trong cùng subnet với máy chủ này
        # Đặc biệt quan trọng để mở rộng khả năng quan sát trong chế độ fully_obs=False
        action_list.append(
            SubnetScan(address, scenario.subnet_scan_cost)
        )
        
        # Thêm hành động quét tiến trình (ProcessScan) cho máy chủ này
        # Giúp phát hiện các tiến trình đang chạy trên máy chủ, cần thiết cho việc leo thang đặc quyền
        action_list.append(
            ProcessScan(address, scenario.process_scan_cost)
        )
        
        # Duyệt qua tất cả các khai thác lỗ hổng (exploits) được định nghĩa trong kịch bản
        # e_name: tên của lỗ hổng, e_def: định nghĩa chi tiết về lỗ hổng (dịch vụ mục tiêu, OS, chi phí...)
        for e_name, e_def in scenario.exploits.items():
            # Tạo một đối tượng Exploit với tên, địa chỉ mục tiêu và các tham số từ định nghĩa
            # Các lỗ hổng này được sử dụng để xâm nhập vào máy chủ mục tiêu
            exploit = Exploit(e_name, address, **e_def)
            action_list.append(exploit)
        
        # Duyệt qua tất cả các kỹ thuật leo thang đặc quyền (privilege escalations) trong kịch bản
        # pe_name: tên kỹ thuật, pe_def: định nghĩa chi tiết (tiến trình mục tiêu, OS, chi phí...)
        for pe_name, pe_def in scenario.privescs.items():
            
            # Tạo một bản sao dictionary để sửa đổi mà không ảnh hưởng bản gốc (nếu cần)
            # Hoặc nếu pe_def là TypedDict, cần tạo dict thường
            pe_params = dict(pe_def)

            access_value_from_dict = pe_params['access']

            # Sử dụng cast để khẳng định với mypy rằng giá trị này là int
            access_level_int = cast(int, access_value_from_dict)

            # Chuyển đổi giá trị int thành kiểu AccessLevel Enum
            # và cập nhật lại giá trị trong dictionary pe_params
            pe_params['access'] = AccessLevel(access_level_int)
            
            # Tạo đối tượng PrivilegeEscalation với tên, địa chỉ mục tiêu và các tham số
            # Kỹ thuật leo thang đặc quyền được sử dụng để nâng cao quyền truy cập trên máy chủ đã xâm nhập
            privesc = PrivilegeEscalation(pe_name, address, **pe_params) # type: ignore
            action_list.append(privesc)
            
         
        # ===== THÊM HÀNH ĐỘNG DEFENDER (cho địa chỉ nội bộ) =====
        # TODO: Cần thêm các giá trị cost thực tế cho các hành động phòng thủ từ trong kịch bản
        # Lưu ý: Các hành động phòng thủ sau đây nhắm vào các địa chỉ MÁY CHỦ NỘI BỘ (address)
        # Hành động IPBlock cho IP bên ngoài sẽ được thêm riêng biệt ở cuối hàm.

        services_on_this_host: List[str] = []

        # 'address' là một Tuple[int, int] đại diện cho địa chỉ host
        # scenario.hosts là một Dict[Tuple[int, int], nasim.scenarios.host.Host]
        # Đối tượng Host này được tạo trong generator.py
        if scenario.hosts and address in scenario.hosts:
            # Lấy đối tượng Host gốc từ scenario.
            # Đây là đối tượng nasim.scenarios.host.Host, không phải HostVector.
            original_host_object = scenario.hosts[address] # Thuộc tính host của scenario chứa các đối tượng Host

            # Thuộc tính 'services' của original_host_object là một Dict[str, bool]
            # được tạo bởi _convert_to_service_map trong generator.py
            if hasattr(original_host_object, 'services') and isinstance(original_host_object.services, dict):
                host_services_config_dict = original_host_object.services
                # Lọc ra các tên dịch vụ đang thực sự chạy (có giá trị là True)
                for service_name, is_running in host_services_config_dict.items():
                    if is_running and isinstance(service_name, str): # Đảm bảo service_name là string
                        services_on_this_host.append(service_name)
        
        # ===== SỬA ĐỔI LOGIC CHO DECOYSERVICES THEO YÊU CẦU MỚI =====
        # Thêm hành động DecoyServices cho các dịch vụ KHÔNG có sẵn (không đang chạy) trên host hiện tại.

        decoy_cost = getattr(scenario, 'decoy_services_cost', 0.5) # Lấy chi phí từ kịch bản hoặc dùng mặc định

        # Lấy danh sách tất cả các loại dịch vụ có thể có trong toàn bộ kịch bản
        # Đây là danh sách các "ứng viên" cho dịch vụ mồi nhử
        all_possible_service_types_in_scenario = scenario.services 

        if hasattr(scenario, 'services') and all_possible_service_types_in_scenario:
            for potential_decoy_service_type in all_possible_service_types_in_scenario:
                # Chỉ thêm hành động decoy nếu dịch vụ đó KHÔNG nằm trong danh sách các dịch vụ đang chạy trên host
                if potential_decoy_service_type not in services_on_this_host:
                    action_list.append(
                        DecoyServices(address, decoy_cost, service_type=potential_decoy_service_type) #
                    )
        # ===== KẾT THÚC SỬA ĐỔI LOGIC CHO DECOYSERVICES =====
        
        # # Thêm hành động tắt dịch vụ cho máy chủ này
        # # Cho phép tắt các dịch vụ dễ bị tấn công để giảm bề mặt tấn công
        # if hasattr(scenario, 'services') and hasattr(scenario, 'disable_service_cost'):
        #     # Lặp qua tất cả các dịch vụ thực tế trong kịch bản để tạo ToogleServices tương ứng
        #     for service in scenario.services:
        #         action_list.append(
        #             ToogleServices(address, scenario.disable_service_cost, service_name=service) # type: ignore
        #         )
        # elif hasattr(scenario, 'services'):
        #     # Nếu không có chi phí được định nghĩa nhưng có dịch vụ
        #     for service in scenario.services:
        #         action_list.append(
        #             ToogleServices(address, cost=10.0, service_name=service)
        #         )
            
        # # Thêm hành động bật/tắt giám sát cho máy chủ này
        # if hasattr(scenario, 'toggle_monitoring_cost'):
        #     # Thêm cả hành động bật và tắt giám sát
        #     action_list.append(
        #         ToggleMonitoring(address, scenario.toggle_monitoring_cost) # type: ignore
        #         )
        # else:
        #     # Nếu không có chi phí được định nghĩa trong kịch bản, sử dụng giá trị mặc định
        #     action_list.append(
        #         ToggleMonitoring(address, cost=1.0)
        #     )
            
        # Thêm hành động truy cập bình thường cho máy chủ này (cho trường hợp mô phỏng người dùng)
        # Hành động này vẫn nhắm vào địa chỉ nội bộ (address)
        # host_services = []
        # if hasattr(scenario, 'host_configurations'):
        #     cfg = scenario.host_configurations.get(address, {}) # type: ignore
        #     host_services = cfg.get('services', [])
        # else:
        #     host_services = getattr(scenario, 'services', [])

        # # Nếu có ít nhất một dịch vụ, thêm các action NormalAccess với intensity Low và Medium
        # if host_services:
        #     cost = getattr(scenario, 'normal_access_cost', 0.0)
        #     for service in host_services:
        #         for level in ALERT_LEVELS[1:3]:  # ALERT_LEVELS[1] = "Low", ALERT_LEVELS[2] = "Medium"
        #             action_list.append(
        #                 NormalAccess(address, service, cost=cost, intensity=level)
        #             )

    ip_block_cost = getattr(scenario, 'ip_block_cost', 1.0) 
    action_list.append(IPBlock(target="IP1", cost=ip_block_cost))
    action_list.append(IPBlock(target="IP2", cost=ip_block_cost))
    action_list.append(IPBlock(target="IP3", cost=ip_block_cost))
    action_list.append(IPBlock(target="IP4", cost=ip_block_cost))
    action_list.append(IPBlock(target="IP5", cost=ip_block_cost))
    
    # ----- THÊM NoOp -----
    # Hành động “không làm gì” của defender
    action_list.append(
        NoOpAttacker()
    )
    action_list.append(
        NoOpDefender()
    )

    # Trả về danh sách đầy đủ các hành động có thể thực hiện trong môi trường
    return action_list