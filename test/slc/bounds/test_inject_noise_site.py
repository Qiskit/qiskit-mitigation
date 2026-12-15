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

"""Tests that the bounds are computed at the location where each box injects its noise."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Annotation, BoxOp
from qiskit.quantum_info import Operator, Pauli, QubitSparsePauliList
from qiskit_mitigation.slc.bounds import (
    compute_backward_bounds,
    compute_forward_bounds,
    tighten_with_speed_limit,
)
from qiskit_mitigation.slc.bounds.commutator_bounds import Bounds
from qiskit_mitigation.slc.bounds.trivial import trivial_bounds
from qiskit_mitigation.slc.utils import generate_noise_model_paulis
from samplomatic import InjectNoise, Twirl
from samplomatic.transpiler import generate_boxing_pass_manager
from samplomatic.utils import find_unique_box_instructions, get_annotation, undress_box

NUM_QUBITS = 3
OBSERVABLE = Pauli("ZII")

NoiseModelPaulis = dict[str, QubitSparsePauliList]


def _forward(circuit: QuantumCircuit, noise_model_paulis: NoiseModelPaulis) -> Bounds:
    return compute_forward_bounds(circuit, noise_model_paulis, OBSERVABLE)


def _backward(circuit: QuantumCircuit, noise_model_paulis: NoiseModelPaulis) -> Bounds:
    return compute_backward_bounds(circuit, noise_model_paulis)


def _speed_limit(circuit: QuantumCircuit, noise_model_paulis: NoiseModelPaulis) -> Bounds:
    # NOTE: starting from the trivial bounds ensures that we only see the effect of the speed limit
    bounds = trivial_bounds(circuit, noise_model_paulis)
    return tighten_with_speed_limit(bounds, circuit, noise_model_paulis, OBSERVABLE)


def _noisy_box(body: QuantumCircuit, idx: int, site: str, *annotations: Annotation) -> BoxOp:
    return BoxOp(body, annotations=[*annotations, InjectNoise(f"noise_{idx}", f"box_{idx}", site)])


@pytest.mark.parametrize("bounds_fn", [_forward, _backward, _speed_limit])
@pytest.mark.parametrize("left_dressed", [False, True])
def test_site_before(
    bounds_fn: Callable[[QuantumCircuit, NoiseModelPaulis], Bounds], left_dressed: bool
):
    """Test a box with ``site="before"`` surrounded by boxes with ``site="after"``.

    The expected bounds come from a circuit in which an empty box marks the location of the noise.
    """
    qubits = range(NUM_QUBITS)

    outer_body = QuantumCircuit(NUM_QUBITS)
    outer_body.rx(0.6, 0)
    outer_body.cx(0, 1)

    # the gates which a left-dressed box absorbs into its dressing
    leading_gates = QuantumCircuit(NUM_QUBITS)
    leading_gates.rx(0.4, 0)
    leading_gates.ry(0.7, 1)

    hard_content = QuantumCircuit(NUM_QUBITS)
    hard_content.cx(1, 2)
    hard_content.ry(0.5, 1)

    annotations = [Twirl(dressing="left")] if left_dressed else []
    body = leading_gates.compose(hard_content)
    circuit = QuantumCircuit(NUM_QUBITS)
    circuit.append(_noisy_box(outer_body, 0, "after"), qubits)
    circuit.append(_noisy_box(body, 1, "before", *annotations), qubits)
    circuit.append(_noisy_box(outer_body, 2, "after"), qubits)

    noise_location = _noisy_box(QuantumCircuit(NUM_QUBITS), 1, "after")
    expected_circuit = QuantumCircuit(NUM_QUBITS)
    expected_circuit.append(_noisy_box(outer_body, 0, "after"), qubits)
    if left_dressed:
        expected_circuit.compose(leading_gates, inplace=True)
        expected_circuit.append(noise_location, qubits)
    else:
        expected_circuit.append(noise_location, qubits)
        expected_circuit.compose(leading_gates, inplace=True)
    expected_circuit.compose(hard_content, inplace=True)
    expected_circuit.append(_noisy_box(outer_body, 2, "after"), qubits)

    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(circuit))
    actual = bounds_fn(circuit, noise_model_paulis)
    expected = bounds_fn(expected_circuit, noise_model_paulis)

    assert actual.keys() == expected.keys()
    for box_id, bound in expected.items():
        np.testing.assert_allclose(actual[box_id].rates, bound.rates, atol=1e-8, err_msg=box_id)


@pytest.mark.parametrize("site", ["before", "after"])
def test_exact_commutator_norms(site: str):
    """Test the bounds of a circuit from the boxing pass manager against the exact norms.

    The circuit is small enough for its evolutions not to be truncated, so the bounds are exact.
    """
    circuit = QuantumCircuit(NUM_QUBITS)
    for layer, (control, target) in enumerate([(0, 1), (1, 2), (0, 1)]):
        for qubit in range(NUM_QUBITS):
            circuit.rx(0.3 + 0.2 * qubit + 0.1 * layer, qubit)
        circuit.cx(control, target)

    boxed_circuit = generate_boxing_pass_manager(
        inject_noise_targets="gates",
        inject_noise_strategy="individual_modification",
        inject_noise_site=site,
    ).run(circuit)
    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(boxed_circuit))

    def _unitary(body: QuantumCircuit) -> np.ndarray:
        # NOTE: the boxes do not necessarily act on all qubits
        return Operator(boxed_circuit.copy_empty_like().compose(body, body.qubits)).data

    # collect the unitaries that act before, in between, and after the locations of the noise
    unitaries = [np.eye(2**NUM_QUBITS)]
    errors: dict[str, list[np.ndarray]] = {}
    for inst in boxed_circuit:
        body = _unitary(inst.operation.body)
        noise = get_annotation(inst.operation, InjectNoise)
        if noise is None:
            unitaries[-1] = body @ unitaries[-1]
            continue

        # the noise acts right before or right after what is left of the box without its dressing
        hard_content = _unitary(undress_box(inst.operation).body)
        if site == "before":
            unitaries[-1] = hard_content.conj().T @ body @ unitaries[-1]
            unitaries.append(hard_content)
        else:
            unitaries[-1] = body @ unitaries[-1]
            unitaries.append(np.eye(2**NUM_QUBITS))

        qargs = sorted(boxed_circuit.find_bit(qubit).index for qubit in inst.qubits)
        terms = noise_model_paulis[noise.ref].apply_layout(qargs, NUM_QUBITS).to_pauli_list()
        errors[noise.modifier_ref] = [term.to_matrix() for term in terms]
    assert len(errors) == 3

    def _commutator_norms(operator: np.ndarray, box_id: str, norm: int | str) -> list[float]:
        return [np.linalg.norm(err @ operator - operator @ err, norm) for err in errors[box_id]]

    backward_bounds = _backward(boxed_circuit, noise_model_paulis)
    state = np.zeros((2**NUM_QUBITS, 2**NUM_QUBITS))
    state[0, 0] = 1
    for unitary, box_id in zip(unitaries[:-1], errors, strict=True):
        state = unitary @ state @ unitary.conj().T
        expected = _commutator_norms(state, box_id, "nuc")
        np.testing.assert_allclose(backward_bounds[box_id].rates, expected, atol=1e-6)

    forward_bounds = _forward(boxed_circuit, noise_model_paulis)
    observable = OBSERVABLE.to_matrix()
    for unitary, box_id in zip(unitaries[:0:-1], reversed(errors), strict=True):
        observable = unitary.conj().T @ observable @ unitary
        expected = _commutator_norms(observable, box_id, 2)
        np.testing.assert_allclose(forward_bounds[box_id].rates, expected, atol=1e-6)
