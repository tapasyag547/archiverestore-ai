"""
ArchiveRestore AI — Base Restoration Engine
============================================
Abstract base class defining the execution, telemetry, and memory contract
for all modular restoration stages.
"""

import time
import psutil
import logging
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional

logger = logging.getLogger("ArchiveRestore.Core")


class BaseEngine(ABC):
    """
    Abstract base class for all ArchiveRestore AI processing engines.
    Provides standardized performance telemetry, RAM tracking, and lifecycle hooks.
    """

    def __init__(self, name: str, enabled: bool = True):
        self.name = name
        self.enabled = enabled
        self.logger = logging.getLogger(f"ArchiveRestore.{name}")
        self._last_metrics: Dict[str, Any] = {}

    def get_current_ram_mb(self) -> float:
        """Returns the current resident memory (RSS) in Megabytes."""
        try:
            process = psutil.Process()
            return round(process.memory_info().rss / (1024 * 1024), 2)
        except Exception:
            return 0.0

    def __call__(self, *args, **kwargs) -> Any:
        """Wraps execution with automated timing and memory telemetry."""
        if not self.enabled:
            self.logger.info(f"[{self.name}] Stage is disabled. Skipping.")
            return args[0] if args else None

        ram_before = self.get_current_ram_mb()
        t0 = time.perf_counter()

        try:
            result = self.process(*args, **kwargs)
        except Exception as e:
            self.logger.error(f"[{self.name}] Error during execution: {e}")
            raise e
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            ram_after = self.get_current_ram_mb()
            ram_delta = round(ram_after - ram_before, 2)

            self._last_metrics = {
                "stage": self.name,
                "elapsed_ms": elapsed_ms,
                "ram_before_mb": ram_before,
                "ram_after_mb": ram_after,
                "ram_delta_mb": ram_delta
            }
            self.logger.info(
                f"[{self.name}] Completed in {elapsed_ms} ms | RAM: {ram_after} MB (Delta: {ram_delta:+} MB)"
            )

        return result

    @abstractmethod
    def process(self, *args, **kwargs) -> Any:
        """Stage-specific processing implementation."""
        pass

    @property
    def last_metrics(self) -> Dict[str, Any]:
        """Telemetry metrics from the most recent run."""
        return self._last_metrics

    def unload(self):
        """Hook to release any heavy weights or buffers."""
        pass
