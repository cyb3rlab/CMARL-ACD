#!/bin/bash

# Interactive Network Attack Simulator runner script
# This script provides an interactive menu to select scenarios and models

set -e  # Exit on any error

# Colors for better UX
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuration
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEST_MODELS_DIR="$PROJECT_ROOT/best_models"
TESTBED_DIR="$PROJECT_ROOT/realeval_testbed"

# Both roots on PYTHONPATH (repo root + package dir)
export PYTHONPATH="$PROJECT_ROOT:$TESTBED_DIR:$PYTHONPATH"

echo -e "${CYAN}================================================${NC}"
echo -e "${CYAN}    Network Attack Simulator - Interactive Mode${NC}"
echo -e "${CYAN}================================================${NC}"
echo ""

# Function to display menu options
show_menu() {
    local title=$1
    shift
    local options=("$@")
    
    echo -e "${YELLOW}$title${NC}"
    echo -e "${YELLOW}$(printf '=%.0s' $(seq 1 ${#title}))${NC}"
    
    for i in "${!options[@]}"; do
        echo -e "${GREEN}$((i+1)). ${options[$i]}${NC}"
    done
    echo ""
}

# Function to get user choice
get_choice() {
    local max_choice=$1
    local choice
    
    while true; do
        echo -ne "${BLUE}Enter your choice (1-$max_choice): ${NC}" >&2
        read choice
        
        if [[ "$choice" =~ ^[0-9]+$ ]] && [ "$choice" -ge 1 ] && [ "$choice" -le "$max_choice" ]; then
            echo $((choice-1))
            return
        else
            echo -e "${RED}Invalid choice. Please enter a number between 1 and $max_choice.${NC}" >&2
        fi
    done
}

# Function to get yes/no answer
get_yes_no() {
    local question=$1
    local answer
    
    while true; do
        echo -ne "${BLUE}$question (y/n): ${NC}" >&2
        read answer
        
        case ${answer,,} in
            y|yes) return 0 ;;
            n|no) return 1 ;;
            *) echo -e "${RED}Please answer 'y' for yes or 'n' for no.${NC}" >&2 ;;
        esac
    done
}

# Function to get number input
get_number() {
    local question=$1
    local default_value=$2
    local number
    
    while true; do
        echo -ne "${BLUE}$question (default: $default_value): ${NC}" >&2
        read number
        
        # If empty, use default
        if [[ -z "$number" ]]; then
            echo $default_value
            return
        fi
        
        if [[ "$number" =~ ^[0-9]+$ ]] && [ "$number" -gt 0 ]; then
            echo $number
            return
        else
            echo -e "${RED}Please enter a positive number.${NC}" >&2
        fi
    done
}

# Check if best_models directory exists
if [ ! -d "$BEST_MODELS_DIR" ]; then
    echo -e "${RED}Error: Best models directory not found: $BEST_MODELS_DIR${NC}"
    exit 1
fi

# Get available scenarios
echo -e "${CYAN}Scanning for available scenarios...${NC}"
scenarios=()
for dir in "$BEST_MODELS_DIR"/*; do
    if [ -d "$dir" ]; then
        scenario_name=$(basename "$dir")
        # Check if it contains policy files
        if ls "$dir"/*.pth >/dev/null 2>&1; then
            scenarios+=("$scenario_name")
        fi
    fi
done

if [ ${#scenarios[@]} -eq 0 ]; then
    echo -e "${RED}No scenarios found with model files in $BEST_MODELS_DIR${NC}"
    exit 1
fi

echo ""

# Step 1: Select scenario
show_menu "Available Scenarios" "${scenarios[@]}"
scenario_choice=$(get_choice ${#scenarios[@]})
selected_scenario="${scenarios[$scenario_choice]}"
scenario_dir="$BEST_MODELS_DIR/$selected_scenario"

echo -e "${GREEN}✓ Selected scenario: $selected_scenario${NC}"
echo ""

# Step 2: Show available models in selected scenario
echo -e "${CYAN}Available models in $selected_scenario:${NC}"
policy_files=()
if [ -d "$scenario_dir" ]; then
    for file in "$scenario_dir"/*_policy.pth; do
        if [ -f "$file" ]; then
            policy_files+=($(basename "$file"))
        fi
    done
fi

if [ ${#policy_files[@]} -eq 0 ]; then
    echo -e "${RED}No policy files found in $scenario_dir${NC}"
    exit 1
fi

for file in "${policy_files[@]}"; do
    echo -e "${YELLOW}  • $file${NC}"
done
echo ""

# Step 3: Select attacker type
attacker_types=("Random Attacker" "Trained Attacker")
show_menu "Attacker Type" "${attacker_types[@]}"
attacker_choice=$(get_choice ${#attacker_types[@]})

if [ $attacker_choice -eq 0 ]; then
    attacker_type="random"
    echo -e "${GREEN}✓ Selected attacker type: Random${NC}"
else
    attacker_type="trained"
    echo -e "${GREEN}✓ Selected attacker type: Trained${NC}"
fi
echo ""

# Step 4: Set number of episodes
num_episodes=$(get_number "Number of episodes to run" 3)
echo -e "${GREEN}✓ Number of episodes: $num_episodes${NC}"
echo ""

# Step 5: Console mode option
if get_yes_no "Enable Metasploit console mode?"; then
    console_flag="-c"
    echo -e "${GREEN}✓ Console mode: Enabled${NC}"
else
    console_flag=""
    echo -e "${GREEN}✓ Console mode: Disabled${NC}"
fi
echo ""

# Step 6: Output file option
if get_yes_no "Specify custom output file?"; then
    echo -ne "${BLUE}Enter output file path: ${NC}"
    read output_file
    output_flag="-o $output_file"
    echo -e "${GREEN}✓ Output file: $output_file${NC}"
else
    output_flag=""
    echo -e "${GREEN}✓ Using default output file${NC}"
fi
echo ""

# Step 7: Summary and confirmation
echo -e "${CYAN}================================================${NC}"
echo -e "${CYAN}                   SUMMARY${NC}"
echo -e "${CYAN}================================================${NC}"
echo -e "${YELLOW}Scenario:${NC} $selected_scenario"
echo -e "${YELLOW}Attacker Type:${NC} $attacker_type"
echo -e "${YELLOW}Episodes:${NC} $num_episodes"
echo -e "${YELLOW}Console Mode:${NC} $([ -n "$console_flag" ] && echo "Enabled" || echo "Disabled")"
echo -e "${YELLOW}Output File:${NC} $([ -n "$output_flag" ] && echo "$output_file" || echo "Default")"
echo ""

if ! get_yes_no "Do you want to start the simulation?"; then
    echo -e "${YELLOW}Simulation cancelled.${NC}"
    exit 0
fi

echo ""
echo -e "${CYAN}================================================${NC}"
echo -e "${CYAN}              STARTING SIMULATION${NC}"
echo -e "${CYAN}================================================${NC}"

# Activate virtual environment
echo -e "${CYAN}Activating virtual environment...${NC}"
if [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then source "$PROJECT_ROOT/.venv/bin/activate"; elif [ -f "$PROJECT_ROOT/venv/bin/activate" ]; then source "$PROJECT_ROOT/venv/bin/activate"; fi

# Change to the realeval_testbed directory
cd "$TESTBED_DIR"

# Check if evaluate.py exists
if [ ! -f "evaluate.py" ]; then
    echo -e "${RED}Error: evaluate.py not found in realeval_testbed/${NC}"
    exit 1
fi

# Build the command
cmd="python evaluate.py --scenario $selected_scenario --attacker-type $attacker_type --episodes $num_episodes $console_flag $output_flag"

echo -e "${YELLOW}Executing command:${NC} $cmd"
echo -e "${CYAN}PYTHONPATH:${NC} $PYTHONPATH"
echo -e "${CYAN}Current directory:${NC} $(pwd)"
echo ""

# Execute the simulation
exec $cmd