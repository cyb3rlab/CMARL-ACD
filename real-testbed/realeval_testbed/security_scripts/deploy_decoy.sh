#!/bin/bash
# deploy_decoy.sh - Deploy decoy services using Docker
# Usage: deploy_decoy.sh <service_type>
# Supported service types: ssh, http, ftp

set -e

SERVICE_TYPE="$1"

if [ -z "$SERVICE_TYPE" ]; then
  echo "Usage: $0 <ssh|http|ftp>" >&2
  exit 1
fi

case "$SERVICE_TYPE" in
  ssh)
    CONTAINER_NAME="decoy_ssh"
    IMAGE="rastasheep/ubuntu-sshd:latest"
    HOST_PORT=22
    CONTAINER_PORT=22
    ;;
  http)
    CONTAINER_NAME="decoy_http"
    IMAGE="nginx:alpine"
    HOST_PORT=80
    CONTAINER_PORT=80
    ;;
  ftp)
    CONTAINER_NAME="decoy_ftp"
    IMAGE="fauria/vsftpd"
    HOST_PORT=21
    CONTAINER_PORT=21
    ;;
  *)
    echo "Unsupported service type: $SERVICE_TYPE" >&2
    exit 1
    ;;
esac

# Skip if container already running
if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
  echo "Container ${CONTAINER_NAME} already running. Skipping deployment."
  exit 0
fi

# Remove stopped container if present
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
  docker rm -f "$CONTAINER_NAME"
fi

# Pull the image if needed and run container
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  docker pull "$IMAGE"
fi

docker run -d --name "$CONTAINER_NAME" -p "${HOST_PORT}:${CONTAINER_PORT}" "$IMAGE"

echo "Deployed decoy service '$SERVICE_TYPE' using container '$CONTAINER_NAME'."
