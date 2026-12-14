# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for :mod:`qiskit_mitigation.utils.custom_boxing`."""

from __future__ import annotations

import unittest

from qiskit import QuantumCircuit
from qiskit_mitigation.utils.custom_boxing import _run_custom_boxing


class TestRunCustomBoxing(unittest.TestCase):
    """Tests for ``_run_custom_boxing``."""

    def test_returns_boxed_circuit(self):
        """The circuit returned by the boxing function is returned."""
        circuit = QuantumCircuit(1)
        boxed = QuantumCircuit(1)
        self.assertIs(_run_custom_boxing(circuit, lambda _: boxed), boxed)

    def test_circuit_must_be_quantum_circuit(self):
        """A circuit that is not a ``QuantumCircuit`` raises ``TypeError``."""
        with self.assertRaisesRegex(TypeError, "circuit must be an instance of QuantumCircuit"):
            _run_custom_boxing("not a circuit", lambda circuit: circuit)
