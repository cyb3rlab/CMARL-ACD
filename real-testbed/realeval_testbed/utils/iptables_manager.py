# utils/iptables_manager.py
"""
Module for managing iptables backup and restoration for the KVM NASimulator.
Ensures a clean environment before and after running the simulation.
"""

import os
import subprocess
from typing import Optional, Tuple
from pathlib import Path

from utils.component_logger import ComponentLogger

class IptablesManager:
    """Manages the backup and restore of iptables rules."""
    
    def __init__(self, backup_file_path: Optional[str] = None):
        """
        Initialize the IptablesManager.

        Args:
            backup_file_path: Path to the iptables backup file.
                            If None, automatically finds the most recent backup file.
        """
        self.logger = ComponentLogger.get_orchestrator_logger()
        
        if backup_file_path:
            self.backup_file_path = Path(backup_file_path)
        else:
            # Automatically find the iptables backup file in the project directory
            project_dir = Path(__file__).parent.parent
            backup_files = list(project_dir.glob("iptables_backup_*.rules"))
            if backup_files:
                # Sort by file name and take the most recent one
                self.backup_file_path = sorted(backup_files)[-1]
            else:
                # No committed backup ships with the repo. Generate one before a real
                # run with: sudo iptables-save > iptables_backup_$(date +%F).rules
                self.backup_file_path = None

        # Backup is optional: if none is configured, restore is skipped.
        if self.backup_file_path is not None and not self.backup_file_path.exists():
            self.backup_file_path = None
            
        self.logger.info(f"IptablesManager initialized with backup file: {self.backup_file_path}")

    def restore_from_backup(self) -> Tuple[bool, str]:
        """
        Restore iptables rules from the backup file.

        Returns:
            Tuple[bool, str]: (success, message)
        """
        if self.backup_file_path is None:
            return (True, "No iptables backup configured; skipping restore.")
        try:
            self.logger.info(f"Starting iptables restore from backup: {self.backup_file_path}")

            # Run the iptables-restore command
            cmd = ["sudo", "iptables-restore", str(self.backup_file_path)]
            
            self.logger.debug(f"Executing command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30  # 30-second timeout to avoid hanging
            )
            
            if result.returncode == 0:
                success_msg = f"iptables restore succeeded from {self.backup_file_path.name}"
                self.logger.info(success_msg)

                # Log stdout if there is output
                if result.stdout.strip():
                    self.logger.debug(f"iptables-restore stdout: {result.stdout.strip()}")
                
                return True, success_msg
            else:
                error_msg = f"iptables restore error. Return code: {result.returncode}"
                if result.stderr:
                    error_msg += f". Error: {result.stderr.strip()}"
                self.logger.error(error_msg)
                return False, error_msg
                
        except subprocess.TimeoutExpired:
            timeout_msg = "Timeout while running the iptables-restore command"
            self.logger.error(timeout_msg)
            return False, timeout_msg

        except FileNotFoundError:
            no_cmd_msg = "Command 'sudo' or 'iptables-restore' not found"
            self.logger.error(no_cmd_msg)
            return False, no_cmd_msg
            
        except Exception as e:
            error_msg = f"Unexpected error while restoring iptables: {e}"
            self.logger.error(error_msg)
            return False, error_msg

    def create_current_backup(self, output_path: Optional[str] = None) -> Tuple[bool, str]:
        """
        Create a backup of the current iptables rules.

        Args:
            output_path: Output file path. If None, a file name is generated automatically.

        Returns:
            Tuple[bool, str]: (success, message_or_filepath)
        """
        try:
            if output_path is None:
                # Generate a backup file name with a timestamp
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                project_dir = Path(__file__).parent.parent
                output_path = str(project_dir / f"iptables_current_backup_{timestamp}.rules")
            
            self.logger.info(f"Creating current iptables backup to: {output_path}")

            # Run the iptables-save command
            cmd = ["sudo", "iptables-save"]
            
            self.logger.debug(f"Executing command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode == 0:
                # Write the output to the file
                with open(output_path, 'w') as f:
                    f.write(result.stdout)

                success_msg = f"Current iptables backup succeeded: {output_path}"
                self.logger.info(success_msg)
                return True, str(output_path)
            else:
                error_msg = f"iptables backup error. Return code: {result.returncode}"
                if result.stderr:
                    error_msg += f". Error: {result.stderr.strip()}"
                self.logger.error(error_msg)
                return False, error_msg
                
        except subprocess.TimeoutExpired:
            timeout_msg = "Timeout while running the iptables-save command"
            self.logger.error(timeout_msg)
            return False, timeout_msg
            
        except Exception as e:
            error_msg = f"Unexpected error while creating iptables backup: {e}"
            self.logger.error(error_msg)
            return False, error_msg

    def clear_user_rules(self) -> Tuple[bool, str]:
        """
        Delete all user-defined rules in iptables (keep only built-in chains).

        Returns:
            Tuple[bool, str]: (success, message)
        """
        try:
            self.logger.info("Deleting all user-defined iptables rules...")

            commands = [
                # Flush all rules in the filter table
                ["sudo", "iptables", "-t", "filter", "-F"],
                # Flush all rules in the nat table
                ["sudo", "iptables", "-t", "nat", "-F"],
                # Flush all rules in the mangle table
                ["sudo", "iptables", "-t", "mangle", "-F"],
                # Delete all user-defined chains
                ["sudo", "iptables", "-t", "filter", "-X"],
                ["sudo", "iptables", "-t", "nat", "-X"],
                ["sudo", "iptables", "-t", "mangle", "-X"]
            ]
            
            all_success = True
            error_messages = []
            
            for cmd in commands:
                self.logger.debug(f"Executing: {' '.join(cmd)}")
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                
                if result.returncode != 0:
                    all_success = False
                    error_msg = f"Command failed: {' '.join(cmd)} - {result.stderr.strip()}"
                    error_messages.append(error_msg)
                    self.logger.warning(error_msg)
            
            if all_success:
                success_msg = "Successfully deleted user-defined iptables rules"
                self.logger.info(success_msg)
                return True, success_msg
            else:
                error_msg = f"Some commands failed: {'; '.join(error_messages)}"
                self.logger.error(error_msg)
                return False, error_msg
                
        except Exception as e:
            error_msg = f"Error while deleting iptables rules: {e}"
            self.logger.error(error_msg)
            return False, error_msg

    def validate_backup_file(self) -> Tuple[bool, str]:
        """
        Check the validity of the backup file.

        Returns:
            Tuple[bool, str]: (is_valid, message)
        """
        try:
            if not self.backup_file_path.exists():
                return False, f"Backup file does not exist: {self.backup_file_path}"

            # Read and check the file content
            with open(self.backup_file_path, 'r') as f:
                content = f.read()

            # Check the basic markers of iptables-save
            required_markers = ["# Generated by iptables-save", "*filter", "COMMIT"]
            missing_markers = []
            
            for marker in required_markers:
                if marker not in content:
                    missing_markers.append(marker)
            
            if missing_markers:
                return False, f"Backup file is missing markers: {', '.join(missing_markers)}"

            # Check the file size (must not be too small)
            if len(content.strip()) < 100:
                return False, "Backup file is too small, it may be corrupt"

            return True, "Backup file is valid"

        except Exception as e:
            return False, f"Error while validating backup file: {e}"
