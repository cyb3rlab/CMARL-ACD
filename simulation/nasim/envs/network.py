import copy
from typing import Dict, Tuple, List, TYPE_CHECKING, Union, cast, Optional, TypedDict, Any
import numpy as np

from nasim.envs.action import Action, ActionResult, Exploit, NormalAccess
from nasim.envs.utils import ALERT_LEVELS, get_minimal_hops_to_goal, min_subnet_depth, AccessLevel
from nasim.logger import logger
if TYPE_CHECKING:
    from nasim.envs.state import State

# column in topology adjacency matrix that represents connection between
# subnet and public
INTERNET = 0

if TYPE_CHECKING:
    from nasim.scenarios import Scenario # type: ignore[attr-defined]

class IPMappingInfo(TypedDict):
    """Định nghĩa cấu trúc cho thông tin ánh xạ IP."""
    ip: Optional[str]
    role: Optional[str]

class Network:
    """A computer network """

    def __init__(self, scenario: 'Scenario') -> None:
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

    def reset(self, state: "State") -> "State":
        """Reset the network state to initial state """
        next_state = copy.deepcopy(state)
        for host_addr in self.address_space:
            host = next_state.get_host(host_addr)
            host.compromised = False
            host.access = AccessLevel.NONE
            host.reachable = self.subnet_public(host_addr[0])
            host.discovered = host.reachable
        return next_state
    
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
                      state: "State", 
                      action: Action, 
                      DEBUG: bool = True, 
                      is_defender: bool = False,
                      ip_mapping: Optional[Dict[str, IPMappingInfo]] = None,
                      # >>> THÊM MỚI: Tham số cho thưởng/phạt <<<
                      penalty_defender_blocks_wrongly: Optional[float] = None,
                      reward_factor_defender_correct_block: Optional[float] = None
                     ) -> Tuple["State", ActionResult]:
        """Perform the given Action against the network.

        Arguments
        ---------
        state : State
            the current state
        action : Action
            the action to perform
        DEBUG : bool, optional
            Whether to print debug information, default=True
        is_defender : bool, optional
            Whether the action is performed by a defender, default=False
            If True, prerequisite checks will be bypassed
        ip_mapping : Optional[Dict[str, IPMappingInfo]], optional
            Dictionary mapping IP identifiers (like "IP1", "IP2") to their info
            containing actual IP and role (attacker or normal_user)

        Returns
        -------
        State
            the state after the action is performed
        ActionObservation
            the result from the action
        """
        if DEBUG:
            logger.debug(f"[DEBUG] Bắt đầu perform_action với action: {action}, is_defender: {is_defender}")
            
        next_state_copy = copy.deepcopy(state)

        # Bỏ qua kiểm tra tham số và xử lý trực tiếp cho hành động IPBlock
        if action.is_block_ip():
            if DEBUG:
                logger.debug(f"[DEBUG] Hành động IPBlock được phát hiện.")
            
            if not isinstance(action.target, str):
                logger.error(f"Hành động IPBlock yêu cầu target phải là chuỗi (IP Alias), nhận được: {type(action.target)}")
                return next_state_copy, ActionResult(False, 0.0, undefined_error=True, extra_info={"error": "Invalid target type for IPBlock"})

            # Defender thực hiện IPBlock, áp dụng logic thưởng/phạt mới
            if penalty_defender_blocks_wrongly is None or reward_factor_defender_correct_block is None:
                logger.error("Các tham số penalty_defender_blocks_wrongly hoặc reward_factor_defender_correct_block bị thiếu cho Defender IPBlock.")
                return next_state_copy, ActionResult(False, 0.0, undefined_error=True, extra_info={"error": "Missing penalty/reward parameters for defender IPBlock"})
            
            logger.debug(f"[DEBUG] Defender thực hiện IPBlock. Gọi _perform_block_ip.")
            return self._perform_block_ip(next_state_copy,
                                            action,
                                            ip_mapping,
                                            penalty_defender_blocks_wrongly,
                                            reward_factor_defender_correct_block)

        # PART PHẦN 1: Kiểm tra tính hợp lệ của tham số đầu vào
        self._validate_action_parameters(action, DEBUG)
        
        # PART PHẦN 2: Xử lý NoOp
        # Nếu hành động là noop (không làm gì), trả về state mới và kết quả thành công
        if action.is_noop():
            if DEBUG:
                logger.debug(f"[DEBUG] Hành động noop - không làm gì")
            return next_state_copy, ActionResult(True)
        
        if action.is_normal_access():
            # Xử lý hành động truy cập bình thường
            if DEBUG:
                logger.debug(f"[DEBUG] Thực hiện truy cập bình thường: {action}")
                
            # Kiểm tra kiểu dữ liệu target
            if not isinstance(action.target, tuple):
                logger.debug(f"[DEBUG] Không thể thực hiện normal_access với target không phải tuple: {action.target}")
                raise Exception(f"NormalAccess yêu cầu target phải là tuple, nhận được: {type(action.target)}")
                
            # Cast action thành NormalAccess để truy cập thuộc tính service
            normal_action = cast(NormalAccess, action)
            
            # Comment tiếng Việt: Kiểm tra dịch vụ có đang chạy không
            target_host = state.get_host(action.target)
            service_running = target_host.is_running_service(normal_action.service)
            
            if service_running:
                # Truy cập thành công, tạo ActionResult với thông tin
                action_info = {
                    "normal_access": {
                        "target": action.target,
                        "service": normal_action.service,
                    }
                }
                # Trả về trạng thái không đổi và kết quả thành công kèm thông tin
                action_obs = ActionResult(success=True, value=0.0, extra_info=action_info)
                # Gán thông tin vào kết quả (cần đảm bảo info() trả về dict)
                # Giả sử info() trả về một dict có thể cập nhật
                action_obs_info = action_obs.info() 
                action_obs_info.update(action_info) 

                if DEBUG:
                    logger.debug(f"[DEBUG] Truy cập bình thường thành công.")
                # Lưu ý: Trả về state gốc vì hành động này không thay đổi trạng thái cốt lõi
                return next_state_copy, action_obs 
            else:
                # Truy cập thất bại do host/service không khả dụng
                if DEBUG:
                    logger.debug(f"Truy cập bình thường thất bại: service_running={service_running}")
                # Trả về trạng thái không đổi và kết quả thất bại
                return next_state_copy, ActionResult(success=False, value=0.0, connection_error=True)
        
        # <<< BEGIN MODIFIED SECTION FOR DECOY EXPLOIT >>>
        # Kiểm tra nếu hành động là Exploit và không phải của defender
        if not is_defender and action.is_exploit():
            exploit_action = cast(Exploit, action)
            if isinstance(exploit_action.target, tuple): # Ensure target is a host address
                target_host_vector = next_state_copy.get_host(exploit_action.target)
                exploited_service_name = exploit_action.service

                # Kiểm tra xem dịch vụ bị khai thác có phải là decoy đang hoạt động không
                active_decoys = target_host_vector.decoy_services
                if exploited_service_name in active_decoys and active_decoys[exploited_service_name] == 1.0:
                    if DEBUG:
                        logger.debug(
                            f"[DEBUG] Attacker EXPLOIT action on ACTIVE DECOY service: {exploited_service_name}"
                            f" on host {exploit_action.target}. Preventing actual compromise."
                        )
                    # Ngăn chặn exploit thực sự, tạo ActionResult đặc biệt
                    extra_info = {
                        "decoy_interaction": True,
                        "decoy_service_name": exploited_service_name,
                        "original_action_type": exploit_action.__class__.__name__  # Sẽ là "Exploit"
                    }
                    action_obs = ActionResult(True, 0.0, extra_info=extra_info)
                    # Không gọi t_host.perform_action(exploit_action)
                    # Trả về trạng thái không thay đổi (ngoài việc có thể có alert được tạo ở env)
                    # và action_obs đặc biệt này.
                    return next_state_copy, action_obs
            # Nếu exploit nhắm vào dịch vụ thật hoặc decoy không hoạt động, hoặc target không phải tuple,
            # thì sẽ tiếp tục với logic kiểm tra điều kiện tiên quyết bên dưới.
        
        # PART PHẦN 3: Kiểm tra điều kiện (chỉ khi không phải defender)
        if not is_defender:
            isPass, result = self._check_prerequisites(next_state_copy, action, DEBUG)
            
            if not isPass and result is not None:
                return next_state_copy, result
        else:
            if DEBUG:
                logger.debug(f"[DEBUG] Bỏ qua kiểm tra điều kiện tiên quyết vì hành động được thực hiện bởi defender")

        # PART Phần 4: Xử lý trường hợp đặc biệt: quét subnet
        if action.is_subnet_scan():
            if DEBUG:
                logger.debug(f"[DEBUG] Thực hiện quét subnet")
            return self._perform_subnet_scan(next_state_copy, action)
        
        # PART Phần 5: Thực hiện hành động trên host đích và cập nhật trạng thái
        if DEBUG:
            logger.debug(f"[DEBUG] Thực hiện hành động trên host đích: {action.target}")
        
        # Kiểm tra kiểu dữ liệu của target
        if not isinstance(action.target, tuple):
            # Trường hợp action.target là string (như IPBlock)
            logger.debug(f"[DEBUG] Bỏ qua thực hiện trên host đích vì target không phải tuple: {action.target}")
            # Trả về thông báo thành công đơn giản
            return next_state_copy, ActionResult(True, 0.0)
        
        # Thực hiện hành động ở host riêng lẻ
        t_host = next_state_copy.get_host(action.target)
        next_host_state, action_obs = t_host.perform_action(action)
        
        # Cập nhật trạng thái host trong trạng thái mạng mới
        next_state_copy.update_host(action.target, next_host_state)
        
        if action.is_service_scan() and action_obs.success:
            # giả sử action_obs.new_services là list/keys của dịch vụ mới
            next_state_copy._host_discovered_services[action.target] = set(action_obs.services)
            
        if action.is_process_scan() and action_obs.success:
            next_state_copy._host_discovered_processes[action.target] = set(action_obs.processes)
        
        # Cập nhật các thông tin liên quan khác sau khi thực hiện hành động
        if DEBUG:
            logger.debug(f"[DEBUG] Cập nhật thông tin liên quan sau khi thực hiện hành động")
        
        self._update(next_state_copy, action, action_obs)
        
        # Trả về trạng thái mới và kết quả quan sát được
        if DEBUG:
            logger.debug(f"[DEBUG] Kết thúc perform_action: success={action_obs.success}, reward={action_obs.value}")
        
        return next_state_copy, action_obs

    def _perform_block_ip(self,
                          next_state: "State",
                          action: Action, # action.target được giả định là str (IP Alias)
                          ip_mapping: Optional[Dict[str, IPMappingInfo]],
                          penalty_defender_blocks_wrongly: float, # Bắt buộc
                          reward_factor_defender_correct_block: float # Bắt buộc
                         ) -> Tuple["State", ActionResult]:
        """
        Thực hiện hành động chặn IP cho Defender, áp dụng logic thưởng/phạt mới.
        action.target phải là một string (IP Alias như "IP1", "IP2").
        """
        # target_ip_alias đã được kiểm tra là str trong perform_action
        target_ip_alias: str = str(action.target)
        logger.debug(f"[DEBUG] Defender thực hiện _perform_block_ip với mục tiêu: {target_ip_alias}")

        final_value: float = 0.0
        attacker_ip_was_correctly_blocked: bool = False
        blocked_ip_role: Optional[str] = None

        # Mặc định, defender bị phạt nếu block sai
        final_value = -penalty_defender_blocks_wrongly
        logger.debug(f"[DEBUG] Defender IPBlock: Gán final_value mặc định (phạt): {final_value}")

        if ip_mapping is not None and target_ip_alias in ip_mapping:
            role_info = ip_mapping.get(target_ip_alias) # Sử dụng .get() để an toàn hơn
            if role_info: # Kiểm tra role_info không phải None
                blocked_ip_role = role_info.get("role")
            
            if blocked_ip_role == "attacker":
                # Block đúng Attacker
                final_value = penalty_defender_blocks_wrongly * reward_factor_defender_correct_block
                attacker_ip_was_correctly_blocked = True
                logger.debug(f"[DEBUG] Defender block đúng Attacker ({target_ip_alias}). final_value: {final_value}, attacker_ip_was_correctly_blocked: {attacker_ip_was_correctly_blocked}")
            else:
                # Block nhầm User, slot trống đã map nhưng role không phải attacker, hoặc role là None
                logger.debug(f"[DEBUG] Defender block sai. Target: {target_ip_alias}, Role: {blocked_ip_role}. Phạt: {final_value}")
        else:
            # Block một target không nằm trong ip_mapping (hoặc ip_mapping là None)
            logger.debug(f"[DEBUG] Defender block target không có trong ip_mapping hoặc ip_mapping là None. Target: {target_ip_alias}. Phạt: {final_value}")

        # Logic affected_hosts_count và reset host của attacker (ở đây vẫn cho attacker tấn công tiếp nếu như là subnet public)
        affected_hosts_count = 0
        if attacker_ip_was_correctly_blocked: # Chỉ reset host nếu defender block đúng attacker
            logger.debug(f"[DEBUG] Defender block đúng Attacker. Tiến hành reset các host.")
            for host_addr_loop in self.address_space:
                host_obj = next_state.get_host(host_addr_loop)
                
                was_compromised = host_obj.compromised
                old_access = host_obj.access
                
                host_obj.compromised = False
                host_obj.access = AccessLevel.NONE
                host_obj.reachable = self.subnet_public(host_addr_loop[0])
                host_obj.discovered = host_obj.reachable

                if was_compromised or old_access != AccessLevel.NONE:
                    affected_hosts_count += 1
                
                next_state.update_host(host_addr_loop, host_obj)
            logger.debug(f"[DEBUG] Đã reset {affected_hosts_count} host.")
        
        # Clear alerts (logic này giữ nguyên như trước nếu bạn muốn) # MODIFIED: This section is updated
        if ip_mapping is not None and target_ip_alias in ["IP1", "IP2", "IP3", "IP4", "IP5"]: # Ensure target_ip_alias is one of the 5 slots
            # actual_ip_address_of_target = ip_mapping[target_ip_alias].get("ip") if target_ip_alias in ip_mapping else None
            # if actual_ip_address_of_target: # We clear based on alias, not actual IP, so this check might not be needed for clearing logic
            
            logger.debug(f"[DEBUG] Bắt đầu clear alerts tương ứng với {target_ip_alias} trên tất cả các host.")
            cleared_alerts_count = 0
            
            # Determine the slot index from target_ip_alias
            slot_index = -1
            if target_ip_alias == "IP1": slot_index = 0
            elif target_ip_alias == "IP2": slot_index = 1
            elif target_ip_alias == "IP3": slot_index = 2
            elif target_ip_alias == "IP4": slot_index = 3
            elif target_ip_alias == "IP5": slot_index = 4

            if slot_index != -1:
                for host_address_tuple in self.address_space:
                    host_object = next_state.get_host(host_address_tuple) # This is a HostVector instance
                    
                    # Get the specific start index for the alert slot on this host_object
                    slot_start_indices = [
                        host_object._alert1_start_idx, host_object._alert2_start_idx,
                        host_object._alert3_start_idx, host_object._alert4_start_idx,
                        host_object._alert5_start_idx
                    ]
                    
                    alert_slot_start_idx = slot_start_indices[slot_index]

                    if alert_slot_start_idx is not None and self.num_services is not None:
                        # Check if any alert was active in this slot before clearing
                        alert_block = host_object.vector[alert_slot_start_idx : alert_slot_start_idx + self.num_services]
                        if np.any(alert_block == 1.0): # If any service had an active alert
                            # Set all num_services boolean flags in that block to 0.0
                            host_object.vector[alert_slot_start_idx : alert_slot_start_idx + self.num_services] = 0.0
                            cleared_alerts_count += 1 # Count this host as having alerts cleared for this slot
                            next_state.update_host(host_address_tuple, host_object) # Update the host in the state

                if cleared_alerts_count > 0:
                    logger.debug(f"[DEBUG] Đã clear alerts (boolean flags) trong slot {target_ip_alias} trên {cleared_alerts_count} hosts.")
            elif target_ip_alias in ["IP1", "IP2", "IP3", "IP4", "IP5"]: # This was the original condition for the warning
                logger.debug(f"[WARN] Không tìm thấy địa chỉ IP thực tế cho alias '{target_ip_alias}' trong ip_mapping khi clear alerts. Tuy nhiên, việc xóa cảnh báo dựa trên alias sẽ vẫn tiếp tục nếu alias hợp lệ.")
                raise Exception(f"[WARN] Không tìm thấy địa chỉ IP thực tế cho alias '{target_ip_alias}' trong ip_mapping khi clear alerts.")

        # Tạo ActionResult
        extra_info_dict: Dict[str, Any] = {
            "blocked_ip_target": target_ip_alias,
            "action_by_defender": True, # Vì hàm này giờ chỉ dành cho defender
            "attacker_ip_was_correctly_blocked": attacker_ip_was_correctly_blocked,
            "role_of_blocked_ip": blocked_ip_role,
            "affected_hosts_count": affected_hosts_count,
            "final_value_from_ipblock": final_value
        }
        if final_value > 0:
             extra_info_dict["reward_defender_correct_block"] = final_value
        elif final_value < 0:
             extra_info_dict["penalty_defender_wrong_block"] = abs(final_value)

        result = ActionResult(
            True,
            final_value,
            extra_info=extra_info_dict
        )
        
        logger.debug(f"[DEBUG] Kết thúc _perform_block_ip (Defender). ActionResult: value={result.value}, extra_info={result.get_extra_info()}")
        return next_state, result
        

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
