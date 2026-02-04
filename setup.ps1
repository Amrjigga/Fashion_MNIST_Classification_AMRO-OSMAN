# Fashion-MNIST Project Setup Script
# This script creates a virtual environment and installs all dependencies

Write-Host ""
Write-Host "============================================================================"
Write-Host "Fashion-MNIST Classification Project - Setup Script"
Write-Host "============================================================================"
Write-Host ""

# Check if Python is installed
try {
    $pythonVersion = python --version 2>&1
    Write-Host "[1] Python found: $pythonVersion - OK"
} catch {
    Write-Host "ERROR: Python is not installed or not in PATH"
    Write-Host "Please install Python 3.7+ from https://www.python.org/"
    pause
    exit 1
}

Write-Host ""

# Create virtual environment
Write-Host "[2] Creating virtual environment..."
try {
    python -m venv venv
    Write-Host "    Virtual environment created - OK"
} catch {
    Write-Host "ERROR: Failed to create virtual environment"
    pause
    exit 1
}

Write-Host ""

# Activate virtual environment
Write-Host "[3] Activating virtual environment..."
try {
    & ".\venv\Scripts\Activate.ps1"
    Write-Host "    Virtual environment activated - OK"
} catch {
    Write-Host "ERROR: Failed to activate virtual environment"
    Write-Host "Try running: .\venv\Scripts\Activate.ps1"
    pause
    exit 1
}

Write-Host ""

# Upgrade pip
Write-Host "[4] Upgrading pip..."
python -m pip install --upgrade pip | Out-Null
Write-Host "    Pip upgraded - OK"

Write-Host ""

# Install requirements
Write-Host "[5] Installing dependencies from requirements.txt..."
pip install -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Failed to install dependencies"
    pause
    exit 1
}

Write-Host "    Dependencies installed - OK"

Write-Host ""

# Validate installation
Write-Host "[6] Validating installation..."
python validate.py

Write-Host ""
Write-Host "============================================================================"
Write-Host "SETUP COMPLETE!"
Write-Host "============================================================================"
Write-Host ""
Write-Host "Virtual environment is ready to use."
Write-Host ""
Write-Host "To run the project:"
Write-Host "  python main.py"
Write-Host ""
Write-Host "To deactivate the virtual environment later:"
Write-Host "  deactivate"
Write-Host ""
