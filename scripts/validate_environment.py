#!/usr/bin/env python
"""
ArchiveRestore AI — Pre-Flight Environment & Hardware Validator
================================================================
Validates hardware specifications, operating system compatibility, Python version,
runtime compatibility shims, PyTorch CPU acceleration, and core scientific libraries.
"""

import os
import sys
import platform
import time
from pathlib import Path

# Insert project root to sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def print_header(title: str):
    print("\n" + "=" * 78)
    print(f" {title}")
    print("=" * 78)


def get_hardware_info():
    """Detects CPU, core count, and memory."""
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.architecture()[0]})",
        "processor": platform.processor(),
        "cpu_count_logical": os.cpu_count() or 1,
        "total_ram_gb": None,
        "avail_ram_gb": None
    }
    
    # Try psutil for detailed RAM metrics
    try:
        import psutil
        mem = psutil.virtual_memory()
        info["total_ram_gb"] = round(mem.total / (1024 ** 3), 2)
        info["avail_ram_gb"] = round(mem.available / (1024 ** 3), 2)
    except ImportError:
        # Fallback for Windows if psutil not yet installed
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            info["total_ram_gb"] = round(stat.ullTotalPhys / (1024 ** 3), 2)
            info["avail_ram_gb"] = round(stat.ullAvailPhys / (1024 ** 3), 2)
        except Exception:
            pass
    return info


def validate_environment():
    results = []
    
    print_header("ARCHIVERESTORE AI — PRE-FLIGHT VALIDATION (MILESTONE 1)")
    
    # 1. Hardware Inspection
    hw = get_hardware_info()
    print(f"[*] Operating System:  {hw['os']}")
    print(f"[*] CPU Architecture:  {hw['processor']}")
    print(f"[*] Logical Threads:   {hw['cpu_count_logical']}")
    if hw["total_ram_gb"]:
        print(f"[*] System Memory:     {hw['total_ram_gb']} GB Total | {hw['avail_ram_gb']} GB Available")
        if hw["total_ram_gb"] >= 15.0:
            results.append(("RAM Capacity (>=16 GB target)", "PASS", f"{hw['total_ram_gb']} GB detected"))
        else:
            results.append(("RAM Capacity", "WARN", f"{hw['total_ram_gb']} GB detected; 16 GB recommended"))
    else:
        results.append(("RAM Capacity", "WARN", "Could not measure RAM via psutil"))

    # 2. Python Version Check
    py_ver = sys.version.split()[0]
    py_major, py_minor, py_micro = sys.version_info[:3]
    print(f"[*] Python Executable: {sys.executable}")
    print(f"[*] Python Version:    {py_ver}")
    
    if (py_major, py_minor) == (3, 10):
        results.append(("Python 3.10 Version", "PASS", f"v{py_ver} (Exact recommended version)"))
    elif (py_major, py_minor) in [(3, 11), (3, 12)]:
        results.append(("Python Version", "PASS", f"v{py_ver} (Compatible modern Python release)"))
    else:
        results.append(("Python Version", "WARN", f"v{py_ver} (Recommended: 3.10+)"))

    # 3. Apply Compatibility Shims
    print_header("COMPATIBILITY SHIMS & RUNTIME TUNING")
    try:
        from src.utils.compatibility import apply_all_patches
        shims = apply_all_patches(num_threads=min(8, hw['cpu_count_logical']))
        print(f"[*] Torchvision Patch:  {shims.get('torchvision_patch')}")
        print(f"[*] Distutils Patch:    {shims.get('distutils_patch')}")
        print(f"[*] Configured Threads: {shims.get('threads_configured')}")
        results.append(("Compatibility Shims", "PASS", "Runtime patches initialized"))
    except Exception as e:
        results.append(("Compatibility Shims", "FAIL", str(e)))

    # 4. Dependency Import Diagnostics
    print_header("CORE DEPENDENCY DIAGNOSTICS")
    
    dependencies = [
        ("PyTorch", "torch"),
        ("Torchvision", "torchvision"),
        ("NumPy", "numpy"),
        ("OpenCV", "cv2"),
        ("Pillow", "PIL"),
        ("SciPy", "scipy"),
        ("Scikit-Image", "skimage"),
        ("PyYAML", "yaml"),
        ("PSUtil", "psutil")
    ]
    
    for name, module_name in dependencies:
        try:
            mod = __import__(module_name)
            ver = getattr(mod, "__version__", "Available")
            print(f"[+] {name:<16} : v{ver}")
            results.append((f"Package: {name}", "PASS", f"v{ver}"))
        except ImportError:
            print(f"[-] {name:<16} : NOT INSTALLED")
            results.append((f"Package: {name}", "FAIL", "Missing in current environment"))

    # 5. PyTorch CPU Smoke Test
    print_header("PYTORCH CPU COMPUTE SMOKE TEST")
    try:
        import torch
        print(f"[*] PyTorch Device:     CPU (Threads: {torch.get_num_threads()})")
        
        # Test synthetic forward pass
        t0 = time.time()
        x = torch.randn(1, 3, 512, 512)
        conv = torch.nn.Conv2d(3, 16, kernel_size=3, padding=1)
        y = conv(x)
        t_elapsed = round((time.time() - t0) * 1000, 2)
        
        print(f"[*] Test Tensor Shape:  {tuple(x.shape)} -> Output: {tuple(y.shape)}")
        print(f"[*] Convolution Time:   {t_elapsed} ms (CPU)")
        results.append(("PyTorch CPU Compute", "PASS", f"512x512 Conv2d executed in {t_elapsed} ms"))
    except ImportError:
        results.append(("PyTorch CPU Compute", "FAIL", "torch not installed"))
    except Exception as e:
        results.append(("PyTorch CPU Compute", "FAIL", str(e)))

    # 6. BasicSR Monkey-Patch Verification
    print_header("BASICSR SHIM VERIFICATION")
    try:
        import torchvision.transforms.functional as F
        if "torchvision.transforms.functional_tensor" in sys.modules:
            mod = sys.modules["torchvision.transforms.functional_tensor"]
            if hasattr(mod, "rgb_to_grayscale"):
                print("[*] torchvision.transforms.functional_tensor.rgb_to_grayscale is callable: PASS")
                results.append(("BasicSR Torchvision Shim", "PASS", "functional_tensor shim active"))
            else:
                results.append(("BasicSR Torchvision Shim", "WARN", "functional_tensor mapped but rgb_to_grayscale missing"))
        else:
            results.append(("BasicSR Torchvision Shim", "WARN", "torchvision not loaded"))
    except Exception as e:
        results.append(("BasicSR Torchvision Shim", "FAIL", str(e)))

    # 7. Summary Table
    print_header("PRE-FLIGHT VALIDATION SUMMARY")
    all_pass = True
    for test_name, status, note in results:
        status_color = f"[{status}]"
        if status == "FAIL":
            all_pass = False
        print(f"{status_color:<8} {test_name:<32} : {note}")
        
    print("=" * 78)
    if all_pass:
        print("RESULT: All critical pre-flight criteria PASSED. System is ready for Milestone 2.")
    else:
        print("RESULT: Some dependencies are missing. Run: pip install -r requirements.txt")
    print("=" * 78 + "\n")
    
    return all_pass


if __name__ == "__main__":
    success = validate_environment()
    sys.exit(0 if success else 1)
