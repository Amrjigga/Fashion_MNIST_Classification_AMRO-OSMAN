"""
Fashion-MNIST Project - Environment Validation Script
Checks if all dependencies are installed before running main.py
"""

import sys
import subprocess
from pathlib import Path

print("=" * 80)
print("FASHION-MNIST CLASSIFICATION - ENVIRONMENT VALIDATION")
print("=" * 80)

# Color codes for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
RESET = '\033[0m'
BOLD = '\033[1m'

def check_python_version():
    """Check if Python version is 3.7+"""
    print(f"\n{BOLD}[1] Checking Python Version...{RESET}")
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 7:
        print(f"  {GREEN}✓{RESET} Python {version_str} (Required: 3.7+)")
        return True
    else:
        print(f"  {RED}✗{RESET} Python {version_str} (Required: 3.7+)")
        print(f"     {YELLOW}Install Python 3.7 or higher{RESET}")
        return False

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        return True
    except ImportError:
        return False

def get_package_version(package_name, import_name=None):
    """Get installed package version"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        return version
    except:
        return 'not installed'

def check_dependencies():
    """Check if all required dependencies are installed"""
    print(f"\n{BOLD}[2] Checking Required Dependencies...{RESET}")
    
    dependencies = [
        ('tensorflow', 'tensorflow', '2.10.0'),
        ('scikit-learn', 'sklearn', '1.0.0'),
        ('numpy', 'numpy', '1.21.0'),
        ('pandas', 'pandas', '1.3.0'),
        ('matplotlib', 'matplotlib', '3.4.0'),
        ('seaborn', 'seaborn', '0.11.0'),
    ]
    
    all_installed = True
    
    for package_name, import_name, min_version in dependencies:
        is_installed = check_package(package_name, import_name)
        version = get_package_version(package_name, import_name)
        
        if is_installed:
            print(f"  {GREEN}✓{RESET} {package_name:<20} (v{version})")
        else:
            print(f"  {RED}✗{RESET} {package_name:<20} (not installed)")
            all_installed = False
    
    return all_installed

def check_project_structure():
    """Check if all required files exist"""
    print(f"\n{BOLD}[3] Checking Project Structure...{RESET}")
    
    required_files = [
        'main.py',
        'requirements.txt',
        'README.md',
        'config.py',
        'QUICKSTART.py',
        'SETUP_SUMMARY.md',
        'report/REPORT.md',
    ]
    
    all_exist = True
    
    for file_path in required_files:
        if Path(file_path).exists():
            print(f"  {GREEN}✓{RESET} {file_path}")
        else:
            print(f"  {RED}✗{RESET} {file_path} (missing)")
            all_exist = False
    
    return all_exist

def check_directories():
    """Check if output directories exist (or can be created)"""
    print(f"\n{BOLD}[4] Checking Output Directories...{RESET}")
    
    directories = ['results', 'models', 'data']
    all_ok = True
    
    for directory in directories:
        dir_path = Path(directory)
        if dir_path.exists():
            print(f"  {GREEN}✓{RESET} {directory}/ (exists)")
        else:
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
                print(f"  {GREEN}✓{RESET} {directory}/ (created)")
            except Exception as e:
                print(f"  {RED}✗{RESET} {directory}/ (cannot create: {e})")
                all_ok = False
    
    return all_ok

def check_disk_space():
    """Check if sufficient disk space is available"""
    print(f"\n{BOLD}[5] Checking Disk Space...{RESET}")
    
    try:
        import shutil
        total, used, free = shutil.disk_usage(".")
        free_gb = free / (1024**3)
        
        required_gb = 2.0
        if free_gb >= required_gb:
            print(f"  {GREEN}✓{RESET} Disk space: {free_gb:.2f} GB available (Required: {required_gb} GB)")
            return True
        else:
            print(f"  {YELLOW}⚠{RESET} Disk space: {free_gb:.2f} GB available (Required: {required_gb} GB)")
            return False
    except Exception as e:
        print(f"  {YELLOW}⚠{RESET} Could not check disk space: {e}")
        return True

def print_summary(python_ok, deps_ok, files_ok, dirs_ok, disk_ok):
    """Print summary of checks"""
    print(f"\n{BOLD}[6] Summary{RESET}")
    print("-" * 80)
    
    checks = [
        ("Python Version", python_ok),
        ("Required Dependencies", deps_ok),
        ("Project Structure", files_ok),
        ("Output Directories", dirs_ok),
        ("Disk Space", disk_ok),
    ]
    
    for check_name, is_ok in checks:
        status = f"{GREEN}PASS{RESET}" if is_ok else f"{RED}FAIL{RESET}"
        print(f"  {check_name:<30} {status}")
    
    print("-" * 80)
    
    if python_ok and deps_ok and files_ok and dirs_ok:
        print(f"\n{GREEN}{BOLD}✓ All checks passed! Ready to run main.py{RESET}\n")
        return True
    else:
        print(f"\n{RED}{BOLD}✗ Some checks failed. Please fix the issues above.{RESET}\n")
        return False

def print_next_steps():
    """Print next steps for the user"""
    print(f"{BOLD}Next Steps:{RESET}")
    print()
    print("1. Fix any failed checks (if any)")
    print("2. Run the main script:")
    print()
    print(f"   {BOLD}python main.py{RESET}")
    print()
    print("3. This will:")
    print("   • Load the Fashion-MNIST dataset (~30 seconds)")
    print("   • Train a CNN model (20 epochs, ~4-5 minutes)")
    print("   • Train a Random Forest classifier (~3 seconds)")
    print("   • Generate 10+ visualizations")
    print("   • Compute comprehensive metrics")
    print()
    print("4. Check the results in the 'results/' directory")
    print()
    print("5. Read the comprehensive report: report/REPORT.md")
    print()

def print_installation_help():
    """Print help for installing missing packages"""
    print(f"\n{BOLD}To install missing dependencies:{RESET}")
    print()
    print("Run this command:")
    print(f"  {BOLD}pip install -r requirements.txt{RESET}")
    print()
    print("Or install individually:")
    print("  pip install tensorflow")
    print("  pip install scikit-learn")
    print("  pip install numpy pandas matplotlib seaborn")
    print()

def main():
    """Main validation routine"""
    python_ok = check_python_version()
    deps_ok = check_dependencies()
    files_ok = check_project_structure()
    dirs_ok = check_directories()
    disk_ok = check_disk_space()
    
    all_ok = print_summary(python_ok, deps_ok, files_ok, dirs_ok, disk_ok)
    
    if not deps_ok:
        print_installation_help()
    
    if all_ok:
        print_next_steps()
    
    print("=" * 80)
    
    return 0 if all_ok else 1

if __name__ == "__main__":
    sys.exit(main())
