# utils/component_logger.py
import logging
import os
from datetime import datetime
from typing import Dict
from enum import Enum

class ComponentType(Enum):
    """Enum defining the component types in the system"""
    ORCHESTRATOR = "orchestrator"
    ATTACKER = "attacker" 
    DEFENDER = "defender"
    NORMAL_USER = "normal_user"
    IDS = "ids"
    ENVIRONMENT = "environment"

class ComponentLogger:
    """Class managing logging for each separate component"""
    
    _loggers: Dict[ComponentType, logging.Logger] = {}
    _initialized = False
    
    @classmethod
    def initialize(cls, log_level: int = logging.DEBUG) -> None:
        """Initialize all loggers for the components"""
        if cls._initialized:
            return

        # Create the logs directory if it does not exist yet
        log_dir = "./logs"
        if not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)

        # Create a timestamp for the current session
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Set up a logger for each component
        for component_type in ComponentType:
            logger = logging.getLogger(f"kvm_nasim.{component_type.value}")
            logger.setLevel(log_level)
            
            # Remove old handlers if any
            logger.handlers.clear()

            # Create a file handler for this component
            log_filename = f"{log_dir}/{component_type.value}_{timestamp}.log"
            file_handler = logging.FileHandler(log_filename, encoding='utf-8')
            file_handler.setLevel(log_level)

            # Create a console handler (only show WARNING and above to avoid spam)
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.WARNING)

            # Create formatters
            file_formatter = logging.Formatter(
                '%(asctime)s - [%(name)s] - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
            console_formatter = logging.Formatter(
                '[%(name)s] %(levelname)s: %(message)s'
            )
            
            file_handler.setFormatter(file_formatter)
            console_handler.setFormatter(console_formatter)
            
            # Add handlers
            logger.addHandler(file_handler)
            logger.addHandler(console_handler)

            # Disable propagation to avoid duplicate logs
            logger.propagate = False

            cls._loggers[component_type] = logger

        cls._initialized = True
        print(f"[ComponentLogger] Initialized logging system with timestamp: {timestamp}")
    
    @classmethod
    def get_logger(cls, component_type: ComponentType) -> logging.Logger:
        """Get the logger for a specific component"""
        if not cls._initialized:
            cls.initialize()
        return cls._loggers[component_type]
    
    @classmethod
    def get_orchestrator_logger(cls) -> logging.Logger:
        """Shortcut to get the orchestrator logger"""
        return cls.get_logger(ComponentType.ORCHESTRATOR)
    
    @classmethod
    def get_attacker_logger(cls) -> logging.Logger:
        """Shortcut to get the attacker logger"""
        return cls.get_logger(ComponentType.ATTACKER)
    
    @classmethod
    def get_defender_logger(cls) -> logging.Logger:
        """Shortcut to get the defender logger"""
        return cls.get_logger(ComponentType.DEFENDER)
    
    @classmethod
    def get_normal_user_logger(cls) -> logging.Logger:
        """Shortcut to get the normal user logger"""
        return cls.get_logger(ComponentType.NORMAL_USER)
    
    @classmethod
    def get_ids_logger(cls) -> logging.Logger:
        """Shortcut to get the IDS logger"""
        return cls.get_logger(ComponentType.IDS)
    
    @classmethod
    def get_environment_logger(cls) -> logging.Logger:
        """Shortcut to get the environment logger"""
        return cls.get_logger(ComponentType.ENVIRONMENT)
