"""Experimental pipelines for simulation and system comparison."""

from .experiment import Experiment
from .compare_systems import SystemComparator
from .sweep_parameters import ParameterSweeper
from .calibration import calibrate_scale, mean_rate_hz
from .paired import PairedRun, run_paired
from .separation import compare_to_baseline, separability

__all__ = [
    "Experiment",
    "SystemComparator",
    "ParameterSweeper",
    "calibrate_scale",
    "mean_rate_hz",
    "PairedRun",
    "run_paired",
    "compare_to_baseline",
    "separability",
]
