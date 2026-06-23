#!/bin/bash
# cleanup_decoys.sh - Remove any running decoy containers

set -e

NAMES=(decoy_ssh decoy_http decoy_ftp)
for name in "${NAMES[@]}"; do
  if docker ps -a --format '{{.Names}}' | grep -q "^${name}$"; then
    docker rm -f "$name"
  fi
done

echo "All decoy containers removed if present."
