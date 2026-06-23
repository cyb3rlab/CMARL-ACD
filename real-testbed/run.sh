#!/bin/bash

# Real-testbed evaluation runner.
# Loads a trained defender and evaluates it on the live KVM testbed.

CYAN='\033[0;36m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Resolve paths relative to this script (portable across machines).
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # repo root
TESTBED_DIR="$PROJECT_ROOT/realeval_testbed"

# No-arg -> interactive mode
if [ $# -eq 0 ]; then
    echo -e "${CYAN}No arguments provided. Starting interactive mode...${NC}"
    exec "$PROJECT_ROOT/run_interactive.sh"
fi

echo -e "${CYAN}Running in command-line mode...${NC}"

# Activate a virtualenv at the repo root if present.
if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
elif [ -f "$PROJECT_ROOT/venv/bin/activate" ]; then
    source "$PROJECT_ROOT/venv/bin/activate"
fi

# Both roots on PYTHONPATH: repo root (for `import realeval_testbed.*`) and the
# package dir (for bare `from config.`/`from utils.`/`from logger import logger`).
export PYTHONPATH="$PROJECT_ROOT:$TESTBED_DIR:$PYTHONPATH"
cd "$TESTBED_DIR"

if [ ! -f "evaluate.py" ]; then
    echo "Error: evaluate.py not found in realeval_testbed/"
    exit 1
fi

echo -e "${YELLOW}Starting real-testbed evaluation...${NC}"
echo "PYTHONPATH: $PYTHONPATH"
echo "Current directory: $(pwd)"
echo "Command: python evaluate.py $*"
echo "----------------------------------------"

# NOTE: the real testbed requires root (ip netns / iptables / virsh / snort).
python evaluate.py "$@"
