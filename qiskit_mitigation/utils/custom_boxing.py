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

"""Utility functions for custom boxing."""

from __future__ import annotations

from collections.abc import Callable

from qiskit import QuantumCircuit


def _run_custom_boxing(
    circuit: QuantumCircuit,
    boxing_logic: Callable[[QuantumCircuit], QuantumCircuit],
) -> QuantumCircuit:
    """Validate and run a custom boxing function on a circuit.

    Args:
        circuit: The circuit to box.
        boxing_logic: A callable that receives a circuit and returns a boxed circuit, for example
            ``pass_manager.run``.

    Returns:
        The boxed circuit returned by ``boxing_logic``.

    Raises:
        TypeError: If ``boxing_logic`` is not callable, ``circuit`` is not an instance of
            :class:`~qiskit.circuit.QuantumCircuit`, or ``boxing_logic`` does not return a
            :class:`~qiskit.circuit.QuantumCircuit`.
        ValueError: If ``boxing_logic`` fails to run on the circuit.
    """
    if not callable(boxing_logic):
        raise TypeError(
            f"custom_boxing_options must be a dict or a callable, got {type(boxing_logic).__name__}."
        )
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError(
            f"circuit must be an instance of QuantumCircuit, got {type(circuit).__name__}."
        )
    try:
        boxed_circuit = boxing_logic(circuit)
    except Exception as ex:
        raise ValueError(
            f"Failed to run the custom boxing function with the following error, {ex}"
        ) from ex
    if not isinstance(boxed_circuit, QuantumCircuit):
        raise TypeError(
            "The custom boxing function must return a boxed QuantumCircuit, "
            f"got {type(boxed_circuit).__name__}."
        )
    return boxed_circuit
