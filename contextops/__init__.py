"""ContextOps — cache-aware prompt optimizer + local cost logger."""

from importlib import metadata as _metadata

from contextops.calibrate import CalibrationResult, calibrate
from contextops.clients import CallableJudge, EchoJudge, LiteLLMJudge, default_judge
from contextops.dataset import DatasetItem
from contextops.dataset import load as load_dataset
from contextops.doctor import DoctorReport, diagnose
from contextops.eval import compare, evaluate, evaluate_ab
from contextops.judge import list_metrics
from contextops.logger import CallLog, Logger
from contextops.models import HistoryMessage, OptimizationResult, Prompt
from contextops.optimizer import count_tokens, estimate_cache_hit, optimize, reorder

try:
    # Single source of truth: the version declared in pyproject.toml.
    __version__ = _metadata.version("contextops-tool")
except _metadata.PackageNotFoundError:
    # Package not installed (e.g. running from a raw checkout) — keep a
    # reasonable fallback that should be bumped alongside pyproject.toml.
    __version__ = "0.5.1"

__all__ = [
    "CalibrationResult",
    "CallLog",
    "CallableJudge",
    "DatasetItem",
    "DoctorReport",
    "EchoJudge",
    "HistoryMessage",
    "LiteLLMJudge",
    "Logger",
    "OptimizationResult",
    "Prompt",
    "__version__",
    "calibrate",
    "compare",
    "count_tokens",
    "default_judge",
    "diagnose",
    "estimate_cache_hit",
    "evaluate",
    "evaluate_ab",
    "list_metrics",
    "load_dataset",
    "optimize",
    "reorder",
]