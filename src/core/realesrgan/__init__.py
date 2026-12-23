"""
ArchiveRestore AI — Real-ESRGAN Core Package
============================================
Isolated, pure-PyTorch implementation of Real-ESRGAN super-resolution architectures.
Zero BasicSR, CUDA, or C++ dependencies.
"""

from .rrdbnet_arch import RRDBNet

__all__ = ["RRDBNet"]
