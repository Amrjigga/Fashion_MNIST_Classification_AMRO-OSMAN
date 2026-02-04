@echo off
REM Fashion-MNIST Project Setup Script
REM This script creates a virtual environment and installs all dependencies

echo.
echo ============================================================================
echo Fashion-MNIST Classification Project - Setup Script
echo ============================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.7+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1] Python found - OK
echo.

REM Create virtual environment
echo [2] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    pause
    exit /b 1
)
echo     Virtual environment created - OK
echo.

REM Activate virtual environment
echo [3] Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment
    pause
    exit /b 1
)
echo     Virtual environment activated - OK
echo.

REM Upgrade pip
echo [4] Upgrading pip...
python -m pip install --upgrade pip >nul 2>&1
echo     Pip upgraded - OK
echo.

REM Install requirements
echo [5] Installing dependencies from requirements.txt...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)
echo     Dependencies installed - OK
echo.

REM Validate installation
echo [6] Validating installation...
python validate.py
if errorlevel 1 (
    echo WARNING: Validation found some issues, but setup is complete
) else (
    echo     Validation passed - OK
)
echo.

echo ============================================================================
echo SETUP COMPLETE!
echo ============================================================================
echo.
echo Virtual environment is ready to use.
echo.
echo To run the project:
echo   python main.py
echo.
echo To deactivate the virtual environment later:
echo   deactivate
echo.
pause
