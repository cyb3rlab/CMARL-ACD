# Security Scripts

This folder contains helper scripts that are expected to be copied to each victim VM under `/opt/security_scripts`.
The environment will automatically transfer these scripts to the VMs if they are missing.

The main script is `deploy_decoy.sh`, which uses Docker containers to provide decoy services for the **tiny-small** scenario. There is also `cleanup_decoys.sh` to remove the containers after an episode.

## deploy_decoy.sh

Usage:
```
./deploy_decoy.sh <service>
```

Supported services:
- `ssh`  – deploys an SSH daemon container (`rastasheep/ubuntu-sshd`)
- `http` – deploys a basic HTTP server using `nginx:alpine`
- `ftp`  – deploys an FTP server using the `fauria/vsftpd` image

If a container with the required name is already running the deployment is skipped. Stopped containers are removed before launching a new one.

### cleanup_decoys.sh

Run without arguments to stop and remove any decoy containers (`decoy_ssh`, `decoy_http`, `decoy_ftp`). This script is triggered automatically before each episode starts to ensure a clean environment.

The orchestrator copies these scripts to `/opt/security_scripts` using SSH. The remote user must be able to execute `sudo` without a password to create the directory and move the files into place.
