#!/bin/bash

determine_venv() {
    if [ ! -d ".venv" ]; then
        # if doesn't exist, then proceed to check if uv is installed
        if [ ! uv --version > /dev/null 2>&1 ]; then
            echo "uv is not installed.\nInstalling..."
            curl -LsSf https://astral.sh/uv/install.sh | sh    
        fi
        # else
        uv venv
    fi
    source .venv/bin/activate
}

install_packages() {
    uv pip install -r requirements.txt
}

install_torch() {
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
}

determine_venv;
install_packages;
install_torch;