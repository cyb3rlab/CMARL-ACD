import copy
from typing import Dict, Tuple, List, TYPE_CHECKING, Union, cast, Optional, TypedDict, Any
import numpy as np

from realeval_testbed.config.simulation_config import ATTACKER_NAMESPACE, KVM_BRIDGE_INTERFACE, NASIM_SUBNET_RANGES_MAPPING, VICTIM_VM_CREDENTIALS, VICTIM_VMS_MAPPING

if TYPE_CHECKING:
    from realeval_testbed.tool_executors.attacker_tool_executor import AttackerToolExecutor
    from realeval_testbed.tool_executors.defender_tool_executor import DefenderToolExecutor
from realeval_testbed.utils.command_executor import execute_local_command, execute_local_command_in_ns
from realeval_testbed.utils.result_parser import parse_iptables_block_result, parse_nmap_subnet_scan_xml
from realeval_testbed.nasim.envs.action import Action, ActionResult, DecoyServices, Exploit, IPBlock, NormalAccess, OSScan, PrivilegeEscalation, ProcessScan, ServiceScan, SubnetScan
from realeval_testbed.nasim.envs.utils import ALERT_LEVELS, get_minimal_hops_to_goal, min_subnet_depth, AccessLevel
from logger import logger
if TYPE_CHECKING:
    from realeval_testbed.nasim.envs.state import State

# column in topology adjacency matrix that represents connection between
# subnet and public
INTERNET = 0

if TYPE_CHECKING:
    from realeval_testbed.nasim.scenarios import Scenario # type: ignore[attr-defined]

class IPMappingInfo(TypedDict):
    """Định nghĩa cấu trúc cho thông tin ánh xạ IP."""
    ip: Optional[str]
    role: Optional[str]

class Network:
    """A computer network """

    def __init__(self, scenario: 'Scenario') -> None:
        self.scenario = scenario
        self.hosts = scenario.hosts
        self.host_num_map = scenario.host_num_map
        self.subnets = scenario.subnets
        self.topology = scenario.topology
        self.firewall = scenario.firewall
        self.address_space = scenario.address_space
        self.address_space_bounds = scenario.address_space_bounds
        self.sensitive_addresses = scenario.sensitive_addresses
        self.sensitive_hosts = scenario.sensitive_hosts
        # It's useful to have access to num_services here for clearing alerts
        self.num_services = scenario.num_services
        self.real_ip_to_nasim_addr_map: Dict[str, Tuple[int, int]] = \
            {ip: nasim_addr for nasim_addr, ip in VICTIM_VMS_MAPPING.items()}
        print("[Network] Initialized.")

    def reset(self, state: "State") -> "State":
        """Reset the network state to initial state """
        next_state = copy.deepcopy(state)
        
        for host_addr in self.address_space:
            host = next_state.get_host(host_addr)
            host_idx = next_state.get_host_idx(host_addr)
            subnet_id = host_addr[0]
            is_public = self.subnet_public(subnet_id)
            
            host.compromised = False
            host.access = AccessLevel.NONE
            host.reachable = is_public
            host.discovered = host.reachable
            
        return next_state
    
    def _get_target_ip_from_nasim_addr(self, nasim_target_addr: Tuple[int, int]) -> Optional[str]:
        return VICTIM_VMS_MAPPING.get(nasim_target_addr)

    def _get_ssh_creds_for_nasim_addr(self, nasim_target_addr: Tuple[int, int]) -> Optional[Dict[str, Any]]:
        return VICTIM_VM_CREDENTIALS.get(nasim_target_addr)
    
    def _validate_action_parameters(self, action: Action, DEBUG: bool = True) -> None:
        # Kiểm tra kiểu dữ liệu của target
        if not isinstance(action.target, tuple):
            if DEBUG:
                logger.debug(f"[DEBUG] Bỏ qua validate_action_parameters cho target không phải tuple: {action.target}")
            return
            
        tgt_subnet, tgt_id = action.target
        # Kiểm tra tính hợp lệ của subnet và host ID
        # Đảm bảo subnet ID phải nằm trong phạm vi hợp lệ (0 < subnet < tổng số subnet)
        # Subnet 0 thường được dành riêng cho Internet/public network (INTERNET = 0)
        if DEBUG:
            logger.debug(f"[DEBUG] Kiểm tra tính hợp lệ: subnet={tgt_subnet}, host_id={tgt_id}")
            logger.debug(f"[DEBUG] Có {len(self.subnets)} subnet trong mạng")
        assert 0 < tgt_subnet < len(self.subnets)
        
        # Đảm bảo host ID không vượt quá số lượng host tối đa được định nghĩa cho subnet đó
        # self.subnets[tgt_subnet] chứa số lượng host tối đa trong subnet này
        # Host ID hợp lệ có giá trị từ 1 đến số lượng host tối đa
        assert tgt_id <= self.subnets[tgt_subnet]
        
    def _check_prerequisites(self, state: "State", action: Action, DEBUG: bool = True) -> Tuple[bool, Union[None, ActionResult]]:
        """Kiểm tra các điều kiện tiên quyết để thực hiện hành động trong mạng.
        
        Phương thức này thực hiện các bước kiểm tra cần thiết để xác định liệu
        một hành động có thể được thực hiện thành công trong trạng thái mạng hiện tại không.
        
        Các bước kiểm tra chính bao gồm:
        1. Kiểm tra khả năng truy cập và phát hiện host đích
        2. Kiểm tra quyền truy cập từ xa (nếu là hành động từ xa)
        3. Kiểm tra quy tắc tường lửa cho lưu lượng mạng (đối với hành động khai thác)
        4. Kiểm tra điều kiện host đã bị xâm nhập (cho các hành động leo thang đặc quyền và quét quy trình)
        5. Xử lý tính ngẫu nhiên dựa trên xác suất thành công của hành động
        
        Parameters
        ----------
        state : State
            Trạng thái hiện tại của mạng
        action : Action
            Hành động cần kiểm tra điều kiện
        DEBUG : bool, optional
            Bật/tắt chế độ ghi log debug (mặc định=True)
            
        Returns
        -------
        bool
            True nếu tất cả điều kiện được thỏa mãn, False nếu không
        ActionResult
            Kết quả với thông tin chi tiết về lỗi nếu điều kiện không thỏa mãn
            
        Notes
        -----
        - Hành động từ xa yêu cầu có quyền truy cập từ một host đã bị xâm nhập
        - Hành động khai thác yêu cầu lưu lượng mạng đến dịch vụ đích phải được cho phép
        - Hành động leo thang đặc quyền và quét quy trình yêu cầu host đích đã bị xâm nhập
        - Xác suất thành công của hành động được xác định bởi thuộc tính `prob` của hành động
        """
        # Kiểm tra xem target có phải tuple không, bỏ qua nếu là string (IPBlock)
        if not isinstance(action.target, tuple):
            if DEBUG:
                logger.debug(f"[DEBUG] Bỏ qua kiểm tra điều kiện cho target là string: {action.target}")
            return True, None
            
        # Kiểm tra xem host đích có thể truy cập và đã được phát hiện chưa
        host_reachable = state.host_reachable(action.target)
        host_discovered = state.host_discovered(action.target)
        if DEBUG:
            logger.debug(f"[DEBUG] Kiểm tra host đích: reachable={host_reachable}, discovered={host_discovered}")
        
        if not host_reachable or not host_discovered:
            # Nếu host đích không thể truy cập hoặc chưa được phát hiện
            # thì hành động sẽ thất bại với lỗi kết nối
            result = ActionResult(False, 0.0, connection_error=True)
            if DEBUG:
                logger.debug(f"[DEBUG] Lỗi kết nối: Host không thể truy cập hoặc chưa được phát hiện")
            return False, result

        # Kiểm tra quyền truy cập từ xa
        has_req_permission = self.has_required_remote_permission(state, action)
        if DEBUG:
            logger.debug(f"[DEBUG] Kiểm tra quyền truy cập từ xa: has_req_permission={has_req_permission}")
        
        if action.is_remote() and not has_req_permission:
            # Nếu hành động là từ xa và không có đủ quyền, thất bại với lỗi quyền
            result = ActionResult(False, 0.0, permission_error=True)
            if DEBUG:
                logger.debug(f"[DEBUG] Lỗi quyền: Không có quyền thực hiện hành động từ xa")
            return False, result

        # Kiểm tra liệu lưu lượng mạng đến dịch vụ đích có được phép không
        traffic_permitted = True
        if action.is_exploit():
            action_cast = cast(Exploit, action)
            traffic_permitted = self.traffic_permitted(state, action.target, action_cast.service)
            if DEBUG:
                logger.debug(f"[DEBUG] Kiểm tra lưu lượng mạng: permitted={traffic_permitted}, service={action_cast.service}")
        
        if action.is_exploit() and not traffic_permitted:
            # Nếu là hành động khai thác nhưng lưu lượng bị chặn, thất bại với lỗi kết nối
            result = ActionResult(False, 0.0, connection_error=True)
            if DEBUG:
                logger.debug(f"[DEBUG] Lỗi kết nối: Lưu lượng mạng bị chặn bởi tường lửa")
            return False, result

        # Kiểm tra điều kiện leo thang đặc quyền
        host_compromised = state.host_compromised(action.target)
        if DEBUG:
            logger.debug(f"[DEBUG] Kiểm tra host đã xâm nhập: compromised={host_compromised}")
        
        if action.is_privilege_escalation() and not host_compromised:
            # Không thể leo thang đặc quyền trên host chưa bị xâm nhập
            result = ActionResult(False, 0.0, connection_error=True)
            if DEBUG:
                logger.debug(f"[DEBUG] Lỗi leo thang đặc quyền: Host chưa bị xâm nhập")
            return False, result
        
        if action.is_process_scan() and not host_compromised:
            # Không thể quét quy trình trên host chưa bị xâm nhập
            result = ActionResult(False, 0.0, connection_error=True)
            if DEBUG:
                logger.debug(f"[DEBUG] Lỗi quét quy trình: Host chưa bị xâm nhập")
            return False, result

        # Xử lý tính ngẫu nhiên trong thành công của hành động
        if action.is_exploit() and host_compromised:
            # Nếu host đã bị xâm nhập thì hành động khai thác luôn thành công
            # (bỏ qua yếu tố ngẫu nhiên)
            if DEBUG:
                logger.debug(f"[DEBUG] Host đã bị xâm nhập - hành động khai thác luôn thành công")
        elif np.random.rand() > action.prob:
            # Nếu số ngẫu nhiên lớn hơn xác suất thành công của hành động
            # thì hành động thất bại với lỗi không xác định
            if DEBUG:
                logger.debug(f"[DEBUG] Thất bại ngẫu nhiên: rand > action.prob ({action.prob})")
            return False, ActionResult(False, 0.0, undefined_error=True)
        
        return True, None

    def perform_action(self,
                      current_sim_state: "State",
                      action: Action,
                      ip_mapping_for_block: Optional[Dict[str, IPMappingInfo]] = None,
                      penalty_def_blocks_wrongly: Optional[float] = None,
                      reward_factor_def_correct_block: Optional[float] = None,
                      attacker_executor: Optional["AttackerToolExecutor"] = None,
                      defender_executor: Optional["DefenderToolExecutor"] = None,
                      agent_performing_action_role: Optional[str] = None # Để biết dùng executor nào
                     ) -> Tuple["State", ActionResult]:
        logger.debug(f"[Network.perform_action] Nhận action: {type(action).__name__} (Target: {action.target})")
        next_state = current_sim_state.copy()

        if action.is_noop():
            return next_state, ActionResult(success=True)

        # ---- A. HÀNH ĐỘNG TẦNG MẠNG (IPBlock, SubnetScan) ----
        if isinstance(action, IPBlock):
            # DefenderToolExecutor sẽ thực thi lệnh iptables
            if not defender_executor:
                return next_state, ActionResult(success=False, undefined_error=True, extra_info={"error": "DefenderToolExecutor không được cung cấp cho IPBlock."})
            
            tool_os_success, tool_msg, tool_results = defender_executor.execute_ip_block(
                str(action.target),
                ip_mapping_for_block if ip_mapping_for_block else {}
            )
            parsed_tool_data = tool_results.get("parsed_data", {})
            # _perform_block_ip_consequences nhận kết quả từ tool executor
            return self._perform_block_ip_consequences(
                next_state, action, 
                parsed_tool_data.get("iptables_success", False), # Lấy thành công của lệnh iptables
                str(action.target), # blocked_ip_alias
                parsed_tool_data.get("actual_ip_blocked"),
                parsed_tool_data.get("role_of_blocked_ip"),
                penalty_def_blocks_wrongly or 0.0, 
                reward_factor_def_correct_block or 0.0,
                parsed_tool_data.get("iptables_message", tool_msg)
            )

        elif isinstance(action, SubnetScan):
            if not attacker_executor:
                msg = "AttackerToolExecutor không được cung cấp cho SubnetScan."
                logger.error(msg)
                return next_state, ActionResult(success=False, undefined_error=True, extra_info={"error": msg})
            
            source_host_nasim_addr = action.target # target là host nguồn
            if not isinstance(source_host_nasim_addr, tuple):
                return next_state, ActionResult(success=False, connection_error=True, extra_info={"error":"SubnetScan target không hợp lệ."})

            # Gọi executor để chạy tool Nmap
            tool_os_success_subnet, tool_msg_subnet, tool_results_subnet = \
                attacker_executor.execute_subnet_scan(source_host_nasim_addr) # type: ignore

            parsed_data = tool_results_subnet.get("parsed_data", {})
            ar_params: Dict[str, Any] = {
                "success": False, "value": 0.0, "discovered": {}, "newly_discovered": {},
                "connection_error": False, "permission_error": False, "undefined_error": False,
                "extra_info": tool_results_subnet # Lưu toàn bộ kết quả tool vào extra_info
            }

            if tool_os_success_subnet and "error" not in parsed_data:
                ar_params["success"] = True # Tool chạy và parse thành công
                discovered_real_ips = parsed_data.get("discovered_ips", [])
                current_discovery_reward = 0.0
                
                for real_ip in discovered_real_ips:
                    nasim_mapped_addr = self.real_ip_to_nasim_addr_map.get(real_ip)
                    if nasim_mapped_addr:
                        ar_params["discovered"][nasim_mapped_addr] = True # type: ignore
                        try:
                            h_v_dsc = next_state.get_host(nasim_mapped_addr)
                            if not h_v_dsc.discovered:
                                ar_params["newly_discovered"][nasim_mapped_addr] = True # type: ignore
                                h_v_dsc.discovered = True
                                h_v_dsc.reachable = True # Nếu nmap thấy -> reachable
                                current_discovery_reward += h_v_dsc.discovery_value
                                next_state.update_host(nasim_mapped_addr, h_v_dsc)
                        except KeyError:
                            logger.warning(f"SubnetScan: IP {real_ip} (NASim: {nasim_mapped_addr}) không có trong state.")
                ar_params["value"] = current_discovery_reward
            else:
                ar_params["undefined_error"] = True
                if not tool_os_success_subnet: ar_params["extra_info"]["failure_reason"] = "Lệnh SubnetScan thất bại ở OS level." # type: ignore
                else: ar_params["extra_info"]["failure_reason"] = f"Lỗi phân tích output SubnetScan: {parsed_data.get('error')}" # type: ignore
            
            logger.info(f"[Network.perform_action] SubnetScan AR: s={ar_params['success']}, v={ar_params['value']}")
            return next_state, ActionResult(**ar_params)

        # ---- B. HÀNH ĐỘNG NHẮM VÀO HOST CỤ THỂ (Ủy quyền cho HostVector) ----
        elif isinstance(action.target, tuple) and isinstance(action, (ServiceScan, OSScan, Exploit, ProcessScan, PrivilegeEscalation, DecoyServices)):
            
            target_nasim_addr: Tuple[int,int] = action.target
            try:
                host_vector_instance = next_state.get_host(target_nasim_addr)
            except KeyError:
                return next_state, ActionResult(success=False, connection_error=True, extra_info={"error": f"Target host {target_nasim_addr} không tồn tại."})

            context_for_host: Dict[str, Any] = {
                "real_target_ip": self._get_target_ip_from_nasim_addr(target_nasim_addr),
                "scenario_services_list": list(self.scenario.services),
                "scenario_os_list": list(self.scenario.os),
                "scenario_process_list": list(self.scenario.processes) # Thêm process list
            }
            
            # Thêm executor phù hợp vào context
            if agent_performing_action_role == "attacker":
                context_for_host["attacker_tool_executor"] = attacker_executor
                context_for_host["attacker_namespace"] = ATTACKER_NAMESPACE # HostVector có thể cần nếu nó tự gọi tool
            elif agent_performing_action_role == "defender":
                context_for_host["defender_tool_executor"] = defender_executor # Nếu có DefenderToolExecutor
                context_for_host["ssh_credentials"] = self._get_ssh_creds_for_nasim_addr(target_nasim_addr)

            if not context_for_host["real_target_ip"]:
                 return next_state, ActionResult(success=False, connection_error=True, extra_info={"error": f"Không map được IP cho {target_nasim_addr}"})

            updated_host_vector_data, action_result_from_host = host_vector_instance.perform_action(
                action, context=context_for_host
            )
            next_state.update_host(target_nasim_addr, updated_host_vector_data)

            if isinstance(action, Exploit) and action_result_from_host.success:
                if updated_host_vector_data.compromised:
                    self._update_reachable(next_state, target_nasim_addr) # Gọi _update_reachable của Network
            
            return next_state, action_result_from_host

        logger.warning(f"[Network.perform_action] Action type {type(action).__name__} không được xử lý cụ thể bằng KVM hook.")
        return next_state, ActionResult(success=False, undefined_error=True, extra_info={"error": "Unhandled action type in KVM Network."})
    
    def _perform_block_ip_consequences(self,
                                    current_state_copy: "State",
                                    action: IPBlock,
                                    tool_execution_success: bool,
                                    blocked_ip_alias: str,
                                    actual_ip_blocked: Optional[str],
                                    role_of_blocked_ip: Optional[str],
                                    # Các tham số này giờ được truyền từ NASimEnv qua perform_action
                                    penalty_wrong_block_val: float,
                                    reward_factor_correct_block_val: float,
                                    tool_message: str = ""
                                    ) -> Tuple["State", ActionResult]:
        final_nasim_value = 0.0
        nasim_level_success = False
        
        extra_info = {
            "tool_execution_success": tool_execution_success, "tool_message": tool_message,
            "blocked_ip_alias": blocked_ip_alias, "actual_ip_blocked": actual_ip_blocked,
            "role_of_blocked_ip": role_of_blocked_ip,
            "defender_wins_by_block": False # Cờ mới để báo cho NASimEnv
        }

        if not tool_execution_success and actual_ip_blocked:
            final_nasim_value = 0
            nasim_level_success = False
            extra_info["block_status"] = "iptables_command_failed"
        elif not actual_ip_blocked:
            final_nasim_value = -penalty_wrong_block_val
            nasim_level_success = True # Vẫn coi là "thực hiện" ở NASim để bị phạt
            extra_info["block_status"] = "invalid_alias_or_no_ip_to_block"
        else:
            nasim_level_success = True
            if role_of_blocked_ip == "attacker":
                final_nasim_value = penalty_wrong_block_val * reward_factor_correct_block_val
                extra_info["block_status"] = "correctly_blocked_attacker"
                extra_info["defender_wins_by_block"] = True # Đặt cờ defender thắng
                # Việc reset host và xóa ip_mapping sẽ do NASimEnv xử lý sau khi nhận ActionResult này
            elif role_of_blocked_ip == "normal_user":
                final_nasim_value = -penalty_wrong_block_val
                extra_info["block_status"] = "wrongly_blocked_normal_user"
            else:
                final_nasim_value = -penalty_wrong_block_val
                extra_info["block_status"] = "blocked_unknown_or_unexpected_ip"
            
            # Logic xóa alert flags trên HostVectors cho alias này (nếu cần)
            # có thể được thực hiện ở đây trên current_state_copy,
            # hoặc NASimEnv làm sau khi nhận kết quả.
            # Tạm thời để NASimEnv xử lý.

        return current_state_copy, ActionResult(success=nasim_level_success, value=final_nasim_value, extra_info=extra_info)
    
    def _perform_subnet_scan(self, next_state: "State", action: Action) -> Tuple["State", ActionResult]:
        # In thông tin đầu vào
        logger.debug(f"[DEBUG] Bắt đầu subnet_scan với target={action.target}, req_access={action.req_access}")
        
        # Kiểm tra kiểu dữ liệu của target
        if not isinstance(action.target, tuple):
            # Trường hợp target không phải tuple, không thể thực hiện subnet_scan
            logger.debug(f"[DEBUG] Không thể thực hiện subnet_scan với target không phải tuple: {action.target}")
            return next_state, ActionResult(False, 0.0, connection_error=True)
        
        # Kiểm tra máy chủ đã bị xâm nhập chưa
        if not next_state.host_compromised(action.target):
            logger.debug(f"[DEBUG] Thất bại: Host {action.target} chưa bị xâm nhập")
            result = ActionResult(False, 0.0, connection_error=True)
            return next_state, result

        # Kiểm tra quyền truy cập
        if not next_state.host_has_access(action.target, action.req_access):
            logger.debug(f"[DEBUG] Thất bại: Host {action.target} không có đủ quyền truy cập. Yêu cầu: {action.req_access}")
            result = ActionResult(False, 0.0, permission_error=True)
            return next_state, result

        # Khởi tạo các biến theo dõi
        discovered: Dict[Tuple[int, int], bool] = {}
        newly_discovered: Dict[Tuple[int, int], bool] = {}
        discovery_reward = 0.0
        target_subnet = action.target[0]
        
        logger.debug(f"[DEBUG] Subnet mục tiêu: {target_subnet}")
        logger.debug(f"[DEBUG] Tổng số địa chỉ trong không gian địa chỉ: {len(self.address_space)}")

        # Lặp qua tất cả các host trong không gian địa chỉ
        for h_addr in self.address_space:
            newly_discovered[h_addr] = False
            discovered[h_addr] = False
            
            # Kiểm tra kết nối subnet
            subnet_connected = self.subnets_connected(target_subnet, h_addr[0])
            logger.debug(f"[DEBUG] Kiểm tra host {h_addr}: subnet_connected={subnet_connected}")
            
            if subnet_connected:
                host = next_state.get_host(h_addr)
                discovered[h_addr] = True
                
                # Kiểm tra xem host đã được phát hiện trước đó chưa
                if not host.discovered:
                    newly_discovered[h_addr] = True
                    host.discovered = True
                    discovery_reward += host.discovery_value
                    logger.debug(f"[DEBUG] Phát hiện mới host {h_addr}: discovery_value={host.discovery_value}")
                else:
                    logger.debug(f"[DEBUG] Host {h_addr} đã được phát hiện trước đó")

        # Tổng kết kết quả
        logger.debug(f"[DEBUG] Tổng số host đã phát hiện: {sum(1 for v in discovered.values() if v)}")
        logger.debug(f"[DEBUG] Tổng số host mới phát hiện: {sum(1 for v in newly_discovered.values() if v)}")
        logger.debug(f"[DEBUG] Tổng điểm thưởng khám phá: {discovery_reward}")

        # Tạo kết quả và trả về
        obs = ActionResult(
            True,
            discovery_reward,
            discovered=discovered,
            newly_discovered=newly_discovered
        )
        logger.debug(f"[DEBUG] Hoàn thành subnet_scan: success=True, reward={discovery_reward}")
        
        return next_state, obs

    def _update(self, state: "State", action: Action, action_obs: ActionResult) -> None:
        if action.is_exploit() and action_obs.success and isinstance(action.target, tuple):
            self._update_reachable(state, action.target)

    def _update_reachable(self, state: "State", compromised_addr: Tuple[int, int]) -> None:
        """Updates the reachable status of hosts on network, based on current
        state and newly exploited host
        """
        comp_subnet = compromised_addr[0]
        for addr in self.address_space:
            if state.host_reachable(addr):
                continue
            if self.subnets_connected(comp_subnet, addr[0]):
                state.set_host_reachable(addr)

    def get_sensitive_hosts(self) -> List[Tuple[int, int]]:
        return self.sensitive_addresses

    def is_sensitive_host(self, host_address: Tuple[int, int]) -> bool:
        return host_address in self.sensitive_addresses

    def subnets_connected(self, subnet_1: int, subnet_2: int) -> bool:
        return self.topology[subnet_1][subnet_2] == 1

    def subnet_traffic_permitted(self, src_subnet: int, dest_subnet: int, service: str) -> bool:
        """Kiểm tra xem lưu lượng mạng giữa hai subnet với dịch vụ cụ thể có được phép hay không.
        
        Phương thức này xác định liệu lưu lượng mạng từ subnet nguồn đến subnet đích 
        sử dụng dịch vụ cụ thể có được tường lửa cho phép hay không.
        
        Parameters
        ----------
        src_subnet : int
            Subnet nguồn của lưu lượng mạng
        dest_subnet : int
            Subnet đích của lưu lượng mạng
        service : int
            Dịch vụ được sử dụng cho lưu lượng mạng
            
        Returns
        -------
        bool
            True nếu lưu lượng mạng được phép, False nếu không
            
        Notes
        -----
        Lưu lượng mạng được phép nếu:
        - Subnet nguồn và đích là cùng một subnet
        - Các subnet có kết nối với nhau và dịch vụ được tường lửa cho phép
        """
        if src_subnet == dest_subnet:
            # in same subnet so permitted
            return True
        if not self.subnets_connected(src_subnet, dest_subnet):
            return False
        return service in self.firewall[(src_subnet, dest_subnet)]

    def host_traffic_permitted(self, src_addr: Tuple[int, int], dest_addr: Tuple[int, int], service: str) -> bool:
        """Kiểm tra xem lưu lượng mạng từ host nguồn đến host đích có được phép hay không.
        
        Phương thức này kiểm tra xem host đích có cho phép lưu lượng mạng từ host nguồn
        sử dụng dịch vụ được chỉ định hay không.
        
        Args:
            src_addr (tuple): Địa chỉ của host nguồn
            dest_addr (tuple): Địa chỉ của host đích
            service (str): Tên dịch vụ cần kiểm tra
            
        Returns:
            bool: True nếu lưu lượng mạng được phép, False nếu không
        """
        dest_host = self.hosts[dest_addr]
        return dest_host.traffic_permitted(src_addr, service)

    def has_required_remote_permission(self, state: "State", action: Action, DEBUG: bool = True) -> bool:
        """Kiểm tra xem người tấn công có quyền cần thiết để thực hiện hành động từ xa không
        
        Parameters
        ----------
        state : State
            Trạng thái hiện tại của mạng
        action : Action
            Hành động cần kiểm tra quyền
            
        Returns
        -------
        bool
            True nếu có quyền thực hiện, False nếu không
        """
        # Kiểm tra kiểu dữ liệu của action.target
        if not isinstance(action.target, tuple):
            if DEBUG:
                logger.debug(f"[DEBUG - has_required_remote_permission] Bỏ qua kiểm tra quyền cho target không phải tuple: {action.target}")
            return True
            
        # Thêm debug hiển thị bắt đầu kiểm tra với tên hàm
        if DEBUG:
            logger.debug(f"[DEBUG - has_required_remote_permission] Bắt đầu kiểm tra quyền truy cập từ xa: action={action}, target={action.target}")
        
        # Nếu subnet đích là public (có kết nối Internet), luôn cho phép thực hiện
        # vì các subnet public có thể được truy cập trực tiếp từ bên ngoài
        is_public = self.subnet_public(action.target[0])
        if DEBUG:
            logger.debug(f"[DEBUG - has_required_remote_permission] Kiểm tra subnet đích {action.target[0]} là public: {is_public}")
        
        if is_public:
            if DEBUG:
                logger.debug(f"[DEBUG - has_required_remote_permission] Subnet đích là public - cho phép thực hiện")
            return True
    
        # Thêm debug số lượng host trong không gian địa chỉ
        if DEBUG:
            logger.debug(f"[DEBUG - has_required_remote_permission] Tìm kiếm bàn đạp trong {len(self.address_space)} hosts")
        
        # Lặp qua tất cả các host trong mạng để tìm một host đã bị xâm nhập
        # có thể thực hiện hành động từ xa này
        for src_addr in self.address_space:
            # Debug thông tin host đang kiểm tra
            if DEBUG:
                host_compromised = state.host_compromised(src_addr)
                logger.debug(f"[DEBUG - has_required_remote_permission] Kiểm tra host {src_addr} làm bàn đạp: compromised={host_compromised}")
            
            # Bỏ qua các host chưa bị xâm nhập vì không thể dùng làm bàn đạp tấn công
            if not state.host_compromised(src_addr):
                continue
                
            # Kiểm tra kết nối subnet cho hành động scan  
            if action.is_scan():
                subnets_connected = self.subnets_connected(src_addr[0], action.target[0])
                if DEBUG:
                    logger.debug(f"[DEBUG - has_required_remote_permission] Kiểm tra kết nối giữa subnet {src_addr[0]} và {action.target[0]}: {subnets_connected}")
                
                if not subnets_connected:
                    continue
                    
            # Kiểm tra tường lửa cho hành động exploit
            if action.is_exploit():
                # Cast thành Exploit để truy cập thuộc tính service
                exploit_action = cast(Exploit, action)
                traffic_permitted = self.subnet_traffic_permitted(
                    src_addr[0], action.target[0], exploit_action.service
                )
                if DEBUG:
                    logger.debug(f"[DEBUG - has_required_remote_permission] Kiểm tra lưu lượng từ subnet {src_addr[0]} đến {action.target[0]} với service {exploit_action.service}: {traffic_permitted}")
                
                if not traffic_permitted:
                    continue
                    
            # Kiểm tra quyền truy cập của host
            has_access = state.host_has_access(src_addr, action.req_access)
            if DEBUG:
                logger.debug(f"[DEBUG - has_required_remote_permission] Kiểm tra host {src_addr} có quyền truy cập {action.req_access}: {has_access}")
                
            if has_access:
                if DEBUG:
                    logger.debug(f"[DEBUG - has_required_remote_permission] Tìm thấy bàn đạp phù hợp: {src_addr}")
                return True
                    
        # Không tìm thấy host bàn đạp nào thỏa mãn điều kiện
        if DEBUG:
            logger.debug(f"[DEBUG - has_required_remote_permission] Không tìm thấy host bàn đạp nào phù hợp - từ chối thực hiện")
        
        # Nếu không tìm thấy host nào thỏa mãn các điều kiện trên
        return False

    def traffic_permitted(self, state: "State", host_addr: Tuple[int, int], service: str) -> bool:
        """Kiểm tra xem tường lửa của subnet và host có cho phép lưu lượng truy cập đến
        một host và dịch vụ cụ thể hay không, dựa trên tập hợp các host đã bị xâm phạm
        trong mạng.

        Parameters:
        -----------
        state : State
            Trạng thái hiện tại của mạng, chứa thông tin về các host đã bị xâm phạm.
        host_addr : tuple
            Địa chỉ của host đích mà lưu lượng truy cập hướng đến, dưới dạng (subnet_id, host_id).
        service : int or str
            Dịch vụ mà lưu lượng truy cập hướng đến.

        Returns:
        --------
        bool
            True nếu lưu lượng truy cập được phép (có ít nhất một host đã bị xâm phạm
            có thể truy cập vào host_addr và service), False nếu không.
        
        Notes:
        ------
        Hàm này kiểm tra từng host đã bị xâm phạm trong mạng để xem liệu có host nào
        có thể gửi lưu lượng truy cập đến host đích và dịch vụ cụ thể không. Nếu có
        ít nhất một host như vậy, hàm trả về True.
        """
        for src_addr in self.address_space:
            # host nguồn phải đã bị xâm phạm HOẶC nằm trong subnet công khai
            if not state.host_compromised(src_addr) and \
               not self.subnet_public(src_addr[0]):
                continue
            # kiểm tra xem tường lửa của subnet có cho phép lưu lượng từ subnet nguồn đến subnet đích và dịch vụ không
            if not self.subnet_traffic_permitted(
                    src_addr[0], host_addr[0], service
            ):
                continue
            # kiểm tra tường lửa cụ thể của host đích xem có cho phép lưu lượng từ host nguồn đến dịch vụ cụ thể không
            if self.host_traffic_permitted(src_addr, host_addr, service):
                return True
        return False

    def subnet_public(self, subnet: int) -> bool:
        """
        Kiểm tra xem subnet có phải là public hay không. (có kết nối Internet)
        
        Một subnet được coi là public nếu nó có kết nối trực tiếp với Internet.
        
        Parameters
        ----------
        subnet : int
            Chỉ số (ID) của subnet cần kiểm tra
            
        Returns
        -------
        bool
            True nếu subnet là public (có kết nối Internet), False nếu ngược lại
        """
        return self.topology[subnet][INTERNET] == 1

    def get_number_of_subnets(self) -> int:
        return len(self.subnets)

    def all_sensitive_hosts_compromised(self, state: "State") -> bool:
        """Kiểm tra xem tất cả các host nhạy cảm có bị xâm nhập hay không.

        Duyệt qua tất cả các địa chỉ host nhạy cảm và kiểm tra xem trạng thái hiện tại
        có quyền truy cập ROOT vào host đó hay không.

        Args:
            state: Trạng thái hiện tại của môi trường.

        Returns:
            bool: True nếu tất cả các host nhạy cảm đã bị xâm nhập với quyền ROOT,
                  False nếu có ít nhất một host nhạy cảm chưa bị xâm nhập.
        """
        for host_addr in self.sensitive_addresses:
            if not state.host_has_access(host_addr, AccessLevel.ROOT):
                return False
        return True

    def get_total_sensitive_host_value(self) -> float:
        """Tính tổng giá trị của tất cả các host nhạy cảm trong mạng.

        Returns:
            float: Tổng giá trị của tất cả các host nhạy cảm

        Lưu ý:
            Hàm này duyệt qua tất cả các host nhạy cảm và cộng dồn giá trị của chúng.
            Kết quả được sử dụng để tính toán phần thưởng trong môi trường.
        """
        total = 0.0
        for host_value in self.sensitive_hosts.values():
            total += host_value
        return total

    def get_total_discovery_value(self) -> float:
        """Tính tổng giá trị khám phá (discovery value) của tất cả các host trong mạng.
        
        Phương thức này duyệt qua từng host trong mạng và cộng dồn giá trị khám phá của chúng.
        
        Returns:
            int: Tổng giá trị khám phá của tất cả các host trong mạng.
        """
        total = 0.0
        for host in self.hosts.values():
            total += host.discovery_value
        return total

    def get_minimal_hops(self) -> int:
        """Lấy số bước tối thiểu để đến các host nhạy cảm.
        
        Phương thức này tính toán số bước nhảy (hop) tối thiểu từ bất kỳ host 
        khởi đầu nào để đạt được các host nhạy cảm trong mạng.
        
        Returns:
            dict: Từ điển ánh xạ từ địa chỉ host đến số bước nhảy tối thiểu cần thiết 
                  để đạt đến các host nhạy cảm từ host đó.
        
        Note:
            Sử dụng hàm get_minimal_hops_to_goal để thực hiện tính toán dựa trên 
            cấu trúc liên kết mạng và danh sách các host nhạy cảm.
        """
        # Trả về số bước nhảy tối thiểu để đến các host nhạy cảm từ mỗi host trong mạng
        return get_minimal_hops_to_goal(
            self.topology, self.sensitive_addresses
        )

    def get_subnet_depths(self) -> List[float]:
        """
        Lấy chiều sâu tối thiểu của các subnet trong mạng.
        
        Returns:
            dict: Từ điển chứa chiều sâu tối thiểu của các subnet, 
                  với khóa là subnet và giá trị là chiều sâu.
                  
        Note:
            Chiều sâu của subnet được tính là số bước nhảy tối thiểu 
            từ internet đến subnet đó.
        """
        return min_subnet_depth(self.topology)

    def __str__(self) -> str:
        output = "\n--- Network ---\n"
        output += "Subnets: " + str(self.subnets) + "\n"
        output += "Topology:\n"
        for row in self.topology:
            output += f"\t{row}\n"
        output += "Sensitive hosts: \n"
        for addr, value in self.sensitive_hosts.items():
            output += f"\t{addr}: {value}\n"
        output += "Num_services: {self.scenario.num_services}\n"
        output += "Hosts:\n"
        for m in self.hosts.values():
            output += str(m) + "\n"
        output += "Firewall:\n"
        for c, a in self.firewall.items():
            output += f"\t{c}: {a}\n"
        return output
