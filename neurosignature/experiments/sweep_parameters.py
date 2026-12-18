"""Sweep one parameter of the recurrent test system and record descriptors."""

from typing import Dict, List

import numpy as np

from neurosignature.inputs.input_generator import InputGenerator
from neurosignature.summaries.descriptors import VectorDescriptor
from neurosignature.systems.system_generator import SystemGenerator


class ParameterSweeper:
    """Build a family of recurrent test systems and describe each one.

    Every system in a sweep receives the same frozen input realisation, so
    differences between descriptors come from the systems and not from the
    input.

    Args:
        system_generator: Factory that builds the systems for each sweep.
        input_gen: Generator for the shared input realisation.
        descriptor: Maps one output ``TsdFrame`` to a descriptor vector.
    """

    def __init__(
        self,
        system_generator: SystemGenerator,
        input_gen: InputGenerator,
        descriptor: VectorDescriptor,
    ):
        self.system_generator = system_generator
        self.input_gen = input_gen
        self.descriptor = descriptor

    def _run(self, name: str, values: List, systems: List, duration_ms: float) -> Dict:
        inputs = self.input_gen.generate(duration_ms)
        outputs = [system(inputs) for system in systems]
        descriptors = np.array([self.descriptor.compute(out) for out in outputs])
        return {
            "parameter_name": name,
            "parameter_values": values,
            "systems": systems,
            "inputs": inputs,
            "outputs": outputs,
            "descriptors": descriptors,
        }

    def sweep_spectral_radius(self, radii: List[float], duration_ms: float) -> Dict:
        """Vary the spectral radius of the integration matrix."""
        systems = self.system_generator.generate_spectral_radius_sweep(radii)
        return self._run("spectral_radius", radii, systems, duration_ms)

    def sweep_sparsity(self, sparsities: List[float], duration_ms: float) -> Dict:
        """Vary the sparsity of the recurrent matrices."""
        systems = self.system_generator.generate_sparsity_sweep(sparsities)
        return self._run("sparsity", sparsities, systems, duration_ms)

    def sweep_timescales(self, tau_ranges: List[tuple], duration_ms: float) -> Dict:
        """Vary the range of per-unit time constants."""
        systems = self.system_generator.generate_timescale_sweep(tau_ranges)
        return self._run("timescale_range", tau_ranges, systems, duration_ms)

    @staticmethod
    def compute_descriptor_derivatives(sweep_result: Dict) -> np.ndarray:
        """Finite-difference slope of each descriptor with respect to the parameter.

        Returns:
            Array of shape ``(n_values - 1, descriptor_dim)``.
        """
        descriptors = np.asarray(sweep_result["descriptors"])
        params = np.asarray(sweep_result["parameter_values"], dtype=float)
        return np.diff(descriptors, axis=0) / np.diff(params)[:, np.newaxis]
