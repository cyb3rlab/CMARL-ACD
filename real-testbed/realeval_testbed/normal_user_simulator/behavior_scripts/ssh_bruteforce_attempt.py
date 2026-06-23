# normal_user_simulator/behavior_scripts/ssh_bruteforce_attempt.py
import paramiko
import time
import sys
import random

def attempt_ssh_logins(target_ip: str, username: str, wrong_passwords: list[str], port: int = 22):
    """
    Attempt SSH logins to target_ip with the given username and a list of wrong passwords.
    """
    print(f"[SSH_Attempt_Script] Targeting {target_ip}:{port} with user '{username}'")
    for password in wrong_passwords:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            print(f"  Trying password: '{password}' ...")
            # Set a short timeout to avoid hanging for too long
            client.connect(target_ip, port=port, username=username, password=password, timeout=5, auth_timeout=5, banner_timeout=5)
            # A "wrong" password unexpectedly authenticated — flag it and stop.
            print(f"  STRANGE! Login succeeded with password '{password}' (it was supposed to be wrong).")
            client.close()
            break
        except paramiko.AuthenticationException:
            print(f"  Password '{password}' -> Authentication failed (As expected).")
        except paramiko.SSHException as ssh_ex:
            print(f"  SSH error with password '{password}': {ssh_ex}")
        except Exception as e:
            print(f"  Unknown error with password '{password}': {e}")
        finally:
            if client:
                client.close()
        # Wait a bit between attempts to look more human-like and avoid getting blocked quickly
        time.sleep(random.uniform(0.5, 2.0))
    print(f"[SSH_Attempt_Script] Finished SSH attempts to {target_ip}.")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python ssh_bruteforce_attempt.py <target_ip> <username> <port> <password_1> [password_2 ...]")
        sys.exit(1)
    
    target_ip_arg = sys.argv[1]
    username_arg = sys.argv[2]
    port_arg = int(sys.argv[3])
    passwords_arg = sys.argv[4:]

    attempt_ssh_logins(target_ip_arg, username_arg, passwords_arg, port_arg)