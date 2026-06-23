import enum
from typing import TYPE_CHECKING, Dict, List, Tuple, Optional, Any  # Add missing import for Any
import numpy as np
from queue import deque # type: ignore
from itertools import permutations
import matplotlib.pyplot as plt
from nasim.logger import logger

if TYPE_CHECKING:
    from nasim.envs.environment import NASimEnv 


# Danh sách cố định các mức alert, có thể thay đổi ở đây
# Mức đầu tiên (index 0) mặc định là không có alert
ALERT_LEVELS: List[str] = ["No_Alert", "Low", "Medium", "High"]
# Comment tiếng Việt: Danh sách các mức độ cảnh báo IDS, bắt đầu bằng 'No_Alert'.

# Mapping từ tên mức alert sang index (0, 1, 2, 3)
alert_level_idx_map: Dict[str, int] = {
    level: i for i, level in enumerate(ALERT_LEVELS)
}

INTERNET = 0


class OneHotBool(enum.IntEnum):
    NONE = 0
    TRUE = 1
    FALSE = 2

    @staticmethod
    def from_bool(b: bool) -> "OneHotBool":
        if b:
            return OneHotBool.TRUE
        return OneHotBool.FALSE

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name


class ServiceState(enum.IntEnum):
    # values for possible service knowledge states
    UNKNOWN = 0     # service may or may not be running on host
    PRESENT = 1     # service is running on the host
    ABSENT = 2      # service not running on the host

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name


class AccessLevel(enum.IntEnum):
    NONE = 0
    USER = 1
    ROOT = 2

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return self.name


def get_minimal_hops_to_goal(topology: List[List[float]], sensitive_addresses: List[Tuple[int, int]]) -> int:
    """Tính số bước nhảy tối thiểu trong mạng để đến tất cả các host nhạy cảm.
    
    Bắt đầu từ bên ngoài mạng (tức là chỉ có thể tiếp cận các subnet được phơi ra).
    
    Thuật toán hoạt động bằng cách:
    1. Tính toán khoảng cách ngắn nhất giữa tất cả các cặp subnet sử dụng thuật toán Floyd-Warshall
    2. Tìm đường đi ngắn nhất từ Internet đến tất cả các subnet chứa host nhạy cảm bằng cách xem xét
       tất cả các hoán vị có thể
    
    Parameters
    ----------
    topology : list hoặc numpy.ndarray
        Ma trận kề biểu diễn cấu trúc liên kết mạng, trong đó topology[i][j] = 1 
        nếu subnet i kết nối với subnet j, ngược lại là 0
    sensitive_addresses : list
        Danh sách các địa chỉ host nhạy cảm, mỗi địa chỉ là một tuple (subnet_id, host_id)
    
        Số bước nhảy mạng tối thiểu để đến tất cả các host nhạy cảm
    
    Notes
    -----
    - Độ phức tạp thời gian: O(n³ + m!), với n là số lượng subnet và m là số lượng subnet chứa host nhạy cảm
    - Phần Floyd-Warshall có độ phức tạp O(n³)
    - Phần tính toán tất cả các hoán vị có độ phức tạp O(m!)
    """
    num_subnets = len(topology)
    max_value = np.iinfo(np.int16).max
    distance = np.full((num_subnets, num_subnets),
                       max_value,
                       dtype=np.int16)

    # set distances for each edge to 1
    for s1 in range(num_subnets):
        for s2 in range(num_subnets):
            if s1 == s2:
                distance[s1][s2] = 0
            elif topology[s1][s2] == 1:
                distance[s1][s2] = 1
    # find all pair minimum shortest path distance
    for k in range(num_subnets):
        for i in range(num_subnets):
            for j in range(num_subnets):
                if distance[i][k] == max_value \
                   or distance[k][j] == max_value:
                    dis = max_value
                else:
                    dis = distance[i][k] + distance[k][j]
                if distance[i][j] > dis:
                    distance[i][j] = distance[i][k] + distance[k][j]

    # get list of all subnets we need to visit
    subnets_to_visit = [INTERNET]
    for subnet, host in sensitive_addresses:
        if subnet not in subnets_to_visit:
            subnets_to_visit.append(subnet)

    # find minimum shortest path that visits internet subnet and all
    # sensitive subnets by checking all possible permutations
    shortest = max_value
    for pm in permutations(subnets_to_visit):
        pm_sum = 0
        for i in range(len(pm) - 1):
            pm_sum += distance[pm[i]][pm[i+1]]
        shortest = min(shortest, pm_sum)

    return shortest


def min_subnet_depth(topology: List[List[float]]) -> List[float]:
    """Tìm độ sâu tối thiểu của mỗi subnet trong đồ thị mạng, tính bằng số bước
    từ subnet tiếp xúc với internet đến mỗi subnet

    Tham số
    topology : ma trận 2D
        Ma trận kề đại diện cho mạng, với subnet đầu tiên
        đại diện cho internet (tức là tiếp xúc với bên ngoài)

    Giá trị trả về
        Danh sách độ sâu của mỗi subnet, được sắp xếp theo chỉ số subnet trong topology
    """
    num_subnets = len(topology)

    assert len(topology[0]) == num_subnets

    depths: List[float] = []
    Q = deque()
    for subnet in range(num_subnets):
        if topology[subnet][INTERNET] == 1:
            depths.append(0)
            Q.appendleft(subnet)
        else:
            depths.append(float('inf'))

    while len(Q) > 0:
        parent = Q.pop()
        for child in range(num_subnets):
            if topology[parent][child] == 1:
                # child is connected to parent
                if depths[child] > depths[parent] + 1:
                    depths[child] = depths[parent] + 1
                    Q.appendleft(child)
    return depths


def plot_cumulative_rewards(attacker_rewards: List[float], defender_rewards: List[float]) -> None:
    """Vẽ biểu đồ tổng reward tích luỹ của mỗi agent theo episode."""
    episodes: List[int] = list(range(1, len(attacker_rewards) + 1))
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, attacker_rewards, label="Attacker cumulative reward", marker='o')
    plt.plot(episodes, defender_rewards, label="Defender cumulative reward", marker='s')
    plt.title("Cumulative Reward per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def print_current_state(env: "NASimEnv", role: str = "attacker") -> None:
    """In ra trạng thái khởi tạo của môi trường ở mức DEBUG cho vai trò cụ thể.
    Parameters
    ----------
    env : NASimEnv
        Môi trường NASimEnv
    role : str
        Vai trò agent ('attacker', 'defender', 'normal')
    Returns
    -------
    None
    """
    logger.debug("-" * 60)
    logger.debug(f"TRẠNG THÁI KHỞI TẠO CỦA MÔI TRƯỜNG ({role.upper()}):")
    logger.debug("-" * 60)
    try:
        obs_array: Optional[np.ndarray[Any, np.dtype[np.float32]]] = None  # Fix type argument for np.dtype
        if role == "attacker":
            if env.last_attacker_obs is not None:
                obs_array = env.last_attacker_obs.numpy_flat() if env.flat_obs else env.last_attacker_obs.numpy()
        elif role == "defender":
            if hasattr(env, "last_defender_obs") and env.last_defender_obs is not None:
                obs_array = env.last_defender_obs.numpy_flat() if env.flat_obs else env.last_defender_obs.numpy()
        elif role == "normal":
            logger.debug("Không có observation riêng cho normal user trong môi trường.")
        else:
            logger.warning(f"Vai trò không hợp lệ: {role}")
        if obs_array is not None:
            logger.debug(f"Trạng thái ({role}): {obs_array}")
        elif role != "normal":
            logger.warning(f"Không thể lấy observation cho vai trò {role}.")
    except Exception as e:
        logger.warning(f"Không thể hiển thị trạng thái dưới dạng mảng cho vai trò {role}: {str(e)}")
    logger.debug("-" * 60)

def print_progress_bar(current_step: int, max_steps: int,
                       prefix: str = 'Tiến độ:', suffix: str = '',
                       length: int = 50, fill: str = '█') -> None:
    """Vẽ thanh tiến trình dạng text, luôn đè lên cùng một dòng cho đến khi hoàn thành."""
    percent = current_step / max_steps if max_steps > 0 else 0.0
    filled_length = int(length * percent)
    bar = fill * filled_length + '-' * (length - filled_length)
    progress_str = f"{prefix} |{bar}| {current_step}/{max_steps} {suffix}"
    # Nếu đã hoàn thành, xuống dòng; ngược lại đè lên đầu dòng hiện tại
    end_char = '\n' if current_step >= max_steps else '\r'
    print(progress_str, end=end_char, flush=True)