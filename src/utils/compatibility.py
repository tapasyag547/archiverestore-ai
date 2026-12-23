"""
ArchiveRestore AI — Compatibility & Runtime Shims
==================================================
Handles version discrepancies between modern PyTorch / torchvision and legacy vision
toolkits (BasicSR, facexlib, CodeFormer), sets CPU thread allocations, and configures
memory-safe runtime defaults.
"""

import sys
import os
import types
import logging

logger = logging.getLogger("ArchiveRestore.Compatibility")


def patch_torchvision_basicsr():
    """
    Patches the missing `functional_tensor` module in modern torchvision releases.
    
    Background:
    BasicSR (used by CodeFormer and Real-ESRGAN) contains:
    `from torchvision.transforms.functional_tensor import rgb_to_grayscale`
    In torchvision >= 0.15, `functional_tensor` was removed and its methods were
    consolidated into `torchvision.transforms.functional`.
    
    This function dynamically injects `functional_tensor` into `sys.modules` pointing
    to `torchvision.transforms.functional`, preventing ImportError crashes.
    """
    try:
        import torchvision.transforms.functional as F
        if "torchvision.transforms.functional_tensor" not in sys.modules:
            sys.modules["torchvision.transforms.functional_tensor"] = F
            logger.debug("Successfully patched torchvision.transforms.functional_tensor -> functional")
            return True
    except ImportError:
        logger.warning("torchvision is not installed yet; skipping torchvision patch.")
        return False
    except Exception as e:
        logger.warning(f"Failed to patch torchvision.transforms.functional_tensor: {e}")
        return False


def patch_distutils_python312():
    """
    Provides a fallback mapping for `distutils` on Python 3.12+.
    Python 3.12 removed distutils from standard library; setuptools provides the modern equivalent.
    """
    if sys.version_info >= (3, 12) and "distutils" not in sys.modules:
        try:
            import setuptools._distutils as distutils
            sys.modules["distutils"] = distutils
            logger.debug("Successfully mapped distutils to setuptools._distutils")
            return True
        except ImportError:
            try:
                import distutils
                return True
            except ImportError:
                logger.warning("distutils not found on Python 3.12+. Run: pip install setuptools")
                return False
    return True


def patch_streamlit_components_v2():
    """
    Patches Streamlit v2 custom component discovery when imported outside active server runtime.
    In Streamlit >= 1.57 (Custom Components v2), modules like streamlit-drawable-canvas call
    st.components.v2.component at module import time. If imported outside an active runtime,
    discovery has not yet run on the local manager. This hook ensures lazy discovery.
    """
    try:
        import streamlit.components.v2 as v2
        import streamlit.components.v2.component_definition_resolver as resolver
        from streamlit.runtime import Runtime
        if not Runtime.exists():
            orig_builder = resolver.build_definition_with_validation

            def lazy_discover_builder(manager, component_key, html, css, js):
                if manager.get_component_asset_root(component_key) is None:
                    manager.discover_and_register_components(start_file_watching=False)
                return orig_builder(
                    manager=manager,
                    component_key=component_key,
                    html=html,
                    css=css,
                    js=js,
                )

            resolver.build_definition_with_validation = lazy_discover_builder
            v2.build_definition_with_validation = lazy_discover_builder
            return True
    except Exception as e:
        logger.debug(f"Streamlit v2 patch skipped or unavailable: {e}")
    return False


def configure_cpu_runtime(num_threads: int = 8, interop_threads: int = 2):
    """
    Configures PyTorch and OpenCV CPU thread limits for optimal cache localization
    on Intel 13th Gen hybrid architectures (P-cores + E-cores).
    
    Args:
        num_threads (int): Threads dedicated to intra-op parallel compute (default 8 for 4 P-cores).
        interop_threads (int): Threads dedicated to inter-op scheduling.
    """
    # 1. OpenCV thread clamping
    try:
        import cv2
        cv2.setNumThreads(num_threads)
        logger.debug(f"OpenCV threads set to {num_threads}")
    except ImportError:
        pass

    # 2. PyTorch thread clamping
    try:
        import torch
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            pass  # Already set or parallel work initialized
        logger.debug(f"PyTorch threads set to {num_threads} (interop: {interop_threads})")
    except ImportError:
        pass


def apply_all_patches(num_threads: int = 8):
    """Convenience function to apply all runtime patches and optimizations."""
    p_tv = patch_torchvision_basicsr()
    p_du = patch_distutils_python312()
    p_st = patch_streamlit_components_v2()
    configure_cpu_runtime(num_threads=num_threads)
    return {
        "torchvision_patch": p_tv,
        "distutils_patch": p_du,
        "streamlit_v2_patch": p_st,
        "threads_configured": num_threads
    }


# Auto-execute shims upon module import
apply_all_patches()
