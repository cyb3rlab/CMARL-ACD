
from typing import Dict, List, Tuple, Union


class Host:
    """A single host in the network.

    Note this class is mainly used to store initial scenario data for a host.
    The HostVector class is used to store and track the current state of a
    host (for efficiency and ease of use reasons).
    """

    def __init__(self,  # type: ignore
                 address: Tuple[int, int],
                 os: Dict[str, bool],
                 services: Dict[str, bool],
                 processes: Dict[str, bool],
                 # NOTE: We dont cover typing for firewall option in this code
                 firewall,
                 value: float = 0.0,
                 discovery_value: float = 0.0,
                 compromised: bool = False,
                 reachable: bool = False,
                 discovered: bool = False,
                 access: int = 0) -> None:
        """
        Arguments
        ---------
        address : (int, int)
            address of host as (subnet, id)
        os : dict
            A os_name: bool dictionary indicating which OS the host is runinng
        services : dict
            a (service_name, bool) dictionary indicating which services
            are present/absent
        processes : dict
            a (process_name, bool) dictionary indicating which processes are
            running on host or not
        firewall : dict
            a (addr, denied services) dictionary defining which services are
            blocked from other hosts in the network. If other host not in
            firewall assumes all services allowed
        value : float, optional
            value of the host (default=0.0)
        discovery_value : float, optional
            the reward gained for discovering the host (default=0.0)
        compromised : bool, optional
            whether host has been compromised or not (default=False)
        reachable : bool, optional
            whether host is reachable by attacker or not (default=False)
        discovered : bool, optional
            whether host has been reachable discovered by attacker or not
            (default=False)
        access : int, optional
            access level of attacker on host (default=0)
        """
        self.address = address
        self.os = os
        self.services = services
        self.processes = processes
        self.firewall = firewall
        self.value = value
        self.discovery_value = discovery_value
        self.compromised = compromised
        self.reachable = reachable
        self.discovered = discovered
        self.access = access

    def is_running_service(self, service: str) -> bool:
        return self.services[service]

    def is_running_os(self, os: str) -> bool:
        return self.os[os]

    def is_running_process(self, process: str) -> bool:
        return self.processes[process]

    def traffic_permitted(self, addr, service: str) -> bool: # type: ignore
        return service not in self.firewall.get(addr, [])

    def __str__(self) -> str:
        output = ["Host: {"]
        output.append(f"\taddress: {self.address}")
        output.append(f"\tcompromised: {self.compromised}")
        output.append(f"\treachable: {self.reachable}")
        output.append(f"\tvalue: {self.value}")
        output.append(f"\taccess: {self.access}")

        output.append("\tOS: {")
        for os_name, val in self.os.items():
            output.append(f"\t\t{os_name}: {val}")
        output.append("\t}")

        output.append("\tservices: {")
        for name, val in self.services.items():
            output.append(f"\t\t{name}: {val}")
        output.append("\t}")

        output.append("\tprocesses: {")
        for name, val in self.processes.items():
            output.append(f"\t\t{name}: {val}")
        output.append("\t}")

        output.append("\tfirewall: {")
        for addr, val in self.firewall.items():
            output.append(f"\t\t{addr}: {val}")
        output.append("\t}")
        return "\n".join(output)

    def __repr__(self) -> str:
        return f"Host: {self.address}"
