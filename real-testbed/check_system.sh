#!/bin/bash

# NetworkAttackSimulator System Readiness Check
# Quick verification that all components are ready

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

echo -e "${CYAN}================================================${NC}"
echo -e "${CYAN}  NetworkAttackSimulator System Readiness Check${NC}"
echo -e "${CYAN}================================================${NC}"
echo ""

# Check counter
CHECKS_PASSED=0
TOTAL_CHECKS=8

# Function to check and report status
check_status() {
    local check_name="$1"
    local command="$2"
    local expected="$3"
    
    echo -n "🔍 Checking $check_name... "
    
    if eval "$command" &>/dev/null; then
        if [ -n "$expected" ]; then
            result=$(eval "$command" 2>/dev/null)
            if echo "$result" | grep -q "$expected"; then
                echo -e "${GREEN}✅ PASS${NC}"
                ((CHECKS_PASSED++))
            else
                echo -e "${RED}❌ FAIL${NC} (Expected: $expected)"
            fi
        else
            echo -e "${GREEN}✅ PASS${NC}"
            ((CHECKS_PASSED++))
        fi
    else
        echo -e "${RED}❌ FAIL${NC}"
    fi
}

# 1. Check Python Virtual Environment
check_status "Python Virtual Environment" "test -f .venv/bin/activate || test -f venv/bin/activate"

# 2. Check VMs Status
echo -n "🔍 Checking KVM Virtual Machines... "
RUNNING_VMS=$(sudo virsh list --state-running | grep "vm_" | wc -l)
if [ "$RUNNING_VMS" -eq 5 ]; then
    echo -e "${GREEN}✅ PASS${NC} (5/5 VMs running)"
    ((CHECKS_PASSED++))
else
    echo -e "${RED}❌ FAIL${NC} ($RUNNING_VMS/5 VMs running)"
fi

# 3. Check Network Namespaces
echo -n "🔍 Checking Network Namespaces... "
NAMESPACES=$(sudo ip netns list | wc -l)
if [ "$NAMESPACES" -ge 5 ]; then
    echo -e "${GREEN}✅ PASS${NC} (${NAMESPACES} namespaces found)"
    ((CHECKS_PASSED++))
else
    echo -e "${RED}❌ FAIL${NC} (${NAMESPACES} namespaces, expected 5+)"
fi

# 4. Check Trained Models
check_status "Trained Models" "test -f best_models/IPPO_scenario1/attacker_100K_policy.pth"

# 5. Check Snort Configuration
echo -n "🔍 Checking Snort Configuration... "
if sudo snort -T -c /etc/snort/snort.conf 2>&1 | grep -q "successfully validated"; then
    echo -e "${GREEN}✅ PASS${NC}"
    ((CHECKS_PASSED++))
else
    echo -e "${RED}❌ FAIL${NC}"
fi

# 6. Check Custom Snort Rules
check_status "Custom Snort Rules" "test -f /etc/snort/rules/local.rules"

# 7. Check Network Connectivity
echo -n "🔍 Checking Network Connectivity... "
if sudo ip netns exec attacker_ns ping -c 1 192.168.122.1 &>/dev/null; then
    echo -e "${GREEN}✅ PASS${NC}"
    ((CHECKS_PASSED++))
else
    echo -e "${RED}❌ FAIL${NC}"
fi

# 8. Check Run Scripts
check_status "Run Scripts" "test -x ./run.sh && test -x ./run_interactive.sh"

echo ""
echo -e "${CYAN}================================================${NC}"
echo -e "${CYAN}                   SUMMARY${NC}"
echo -e "${CYAN}================================================${NC}"

if [ "$CHECKS_PASSED" -eq "$TOTAL_CHECKS" ]; then
    echo -e "${GREEN}🎉 ALL CHECKS PASSED! ($CHECKS_PASSED/$TOTAL_CHECKS)${NC}"
    echo ""
    echo -e "${GREEN}✅ Your system is ready to run NetworkAttackSimulator!${NC}"
    echo ""
    echo -e "${YELLOW}Quick start options:${NC}"
    echo -e "${BLUE}  Interactive mode:${NC} ./run_interactive.sh"
    echo -e "${BLUE}  Command line:${NC}     ./run.sh --scenario IPPO_scenario1 --episodes 1 -c"
    echo -e "${BLUE}  With Snort:${NC}      (Snort is started automatically by evaluate.py via restart_snort) (in another terminal)"
else
    echo -e "${RED}⚠️  SYSTEM NOT READY ($CHECKS_PASSED/$TOTAL_CHECKS checks passed)${NC}"
    echo ""
    echo -e "${YELLOW}Please check the failed items above and refer to:${NC}"
    echo -e "${BLUE}📄 SETUP_GUIDE.md${NC} for detailed troubleshooting steps"
fi

echo ""
