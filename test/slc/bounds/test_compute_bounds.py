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

"""Tests for the generic bound computation."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import pytest
from pauli_prop.propagation import RotationGates
from qiskit import QuantumCircuit
from qiskit.circuit import BoxOp
from qiskit.quantum_info import Pauli
from qiskit_mitigation.slc.bounds import CommutatorBounds, LightCone, compute_bounds
from qiskit_mitigation.slc.bounds.commutator_bounds import Bounds
from qiskit_mitigation.slc.utils import generate_noise_model_paulis, remove_measure
from samplomatic import InjectNoise
from samplomatic.annotations import InjectionSite
from samplomatic.transpiler import generate_boxing_pass_manager
from samplomatic.utils import find_unique_box_instructions

from .. import construct_trotter_circuit

CUSTOM_BOUND = 0.5


def _custom_norm_fn(_pauli: Pauli, _rotation_gates: RotationGates) -> CommutatorBounds:
    """A custom norm function of the documented signature, with arbitrarily named parameters."""
    return CommutatorBounds(CUSTOM_BOUND, 0.0, False)


def _failing_norm_fn(pauli: Pauli, _gates: RotationGates) -> CommutatorBounds:
    """A custom norm function which fails for every error term containing a Pauli Y."""
    if np.any(pauli.x & pauli.z):
        raise ValueError("cannot bound error terms containing a Pauli Y")
    return CommutatorBounds(CUSTOM_BOUND, 0.0, False)


def _record_norm_fn(pauli: Pauli, gates: RotationGates) -> CommutatorBounds:
    """A picklable norm function encoding evolved Pauli and rotation gate count."""
    return CommutatorBounds(0.1 * len(gates.gates) + 0.05 * int(pauli.x[0]), 0.0, False)


def _compute_bounds_with(norm_fn: Callable[[Pauli, RotationGates], CommutatorBounds]) -> Bounds:
    """Computes the bounds of a small Trotter circuit with the provided norm function."""
    num_qubits = 10
    circuit = construct_trotter_circuit(
        num_qubits=num_qubits,
        num_trotter_steps=2,
        rx_angle=np.pi / 16,
        rzz_angle=-np.pi / 2,
        use_clifford=False,
    )
    boxed_circuit = generate_boxing_pass_manager(
        enable_gates=True,
        enable_measures=True,
        twirling_strategy="active",
        inject_noise_targets="all",
        inject_noise_strategy="individual_modification",
        measure_annotations="all",
        remove_barriers=False,
    ).run(circuit)
    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(boxed_circuit))

    circuit = remove_measure(boxed_circuit)
    observable = Pauli("I" * num_qubits).compose("Z", [num_qubits // 2])
    light_cone = LightCone.initialize_from_pauli(circuit, observable)

    return compute_bounds(circuit, noise_model_paulis, light_cone, norm_fn, backwards=False)


def test_custom_norm_fn():
    """Test that compute_bounds passes its arguments to a custom norm function positionally."""
    bounds = _compute_bounds_with(_custom_norm_fn)

    rates = np.concatenate([bound.rates for bound in bounds.values()])
    # If calling the norm function failed, every error term would keep the trivial bound of 2.0.
    assert np.all(rates == CUSTOM_BOUND)


def test_failing_norm_fn_is_logged(caplog):
    """Test that failures of the norm function are logged, once in detail and then summarized."""
    with caplog.at_level(logging.WARNING, logger="qiskit_mitigation.slc.bounds.commutator_bounds"):
        bounds = _compute_bounds_with(_failing_norm_fn)

    # The error terms whose bound failed keep the trivial bound, all others got bounded
    num_failed = 0
    for bound in bounds.values():
        generators = bound.get_qubit_sparse_pauli_list_copy().to_pauli_list()
        has_y = np.any(generators.x & generators.z, axis=1)
        assert np.all(bound.rates[has_y] == 2.0)
        assert np.all(bound.rates[~has_y] == CUSTOM_BOUND)
        num_failed += int(np.sum(has_y))
    assert num_failed > 0

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 2
    first, summary = warnings

    # The first failure gets logged with the traceback from within the worker process
    assert "failed" in first.getMessage()
    assert first.exc_info is not None
    assert first.exc_info[0] is ValueError
    assert "cannot bound error terms containing a Pauli Y" in caplog.text
    assert "_failing_norm_fn" in caplog.text

    # All failures get summarized once the computation has finished
    assert f"[{num_failed}/" in summary.getMessage()
    assert f"{num_failed} x ValueError" in summary.getMessage()


def test_circuit_with_barrier_in_box(caplog):
    """Test that barriers inside a box encountering active lightcone qubits are ignored with debug log."""
    num_qubits = 4
    circuit = QuantumCircuit(num_qubits)
    body = QuantumCircuit(num_qubits)
    body.rx(0.1, 0)
    body.barrier(range(num_qubits))
    circuit.append(
        BoxOp(body, annotations=[InjectNoise(ref="noise_0", modifier_ref="box_0")]),
        range(num_qubits),
    )

    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(circuit))
    observable = Pauli("Z" + "I" * (num_qubits - 1))
    light_cone = LightCone.initialize_from_pauli(circuit, observable)

    with caplog.at_level(logging.DEBUG, logger="qiskit_mitigation.slc.bounds.commutator_bounds"):
        bounds = compute_bounds(
            circuit, noise_model_paulis, light_cone, _custom_norm_fn, backwards=False
        )
    assert "box_0" in bounds
    assert "Ignoring instruction of type" in caplog.text


def test_compute_bounds_timeout(caplog):
    """Test that reaching timeout terminates pool and warns."""
    with caplog.at_level(logging.WARNING, logger="qiskit_mitigation.slc.bounds.commutator_bounds"):
        num_qubits = 10
        circuit = construct_trotter_circuit(
            num_qubits=num_qubits,
            num_trotter_steps=2,
            rx_angle=np.pi / 16,
            rzz_angle=-np.pi / 2,
            use_clifford=False,
        )
        boxed_circuit = generate_boxing_pass_manager(
            enable_gates=True,
            enable_measures=True,
            twirling_strategy="active",
            inject_noise_targets="all",
            inject_noise_strategy="individual_modification",
            measure_annotations="all",
            remove_barriers=False,
        ).run(circuit)
        noise_model_paulis = generate_noise_model_paulis(
            find_unique_box_instructions(boxed_circuit)
        )
        circuit = remove_measure(boxed_circuit)
        observable = Pauli("I" * num_qubits).compose("Z", [num_qubits // 2])
        light_cone = LightCone.initialize_from_pauli(circuit, observable)

        def _slow_norm_fn(_pauli, _gates):
            time.sleep(0.05)
            return CommutatorBounds(CUSTOM_BOUND, 0.0, False)

        _bounds = compute_bounds(
            circuit,
            noise_model_paulis,
            light_cone,
            _slow_norm_fn,
            backwards=False,
            timeout=0.0001,
        )
        assert any("Reached user-specified time out" in r.getMessage() for r in caplog.records)


def test_compute_bounds_keyboard_interrupt(caplog):
    """Test that KeyboardInterrupt during bound computation is caught and logged."""
    num_qubits = 4
    circuit = QuantumCircuit(num_qubits)
    with circuit.box(annotations=[InjectNoise(ref="noise_0", modifier_ref="box_0")]):
        circuit.rx(0.1, 0)
    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(circuit))
    observable = Pauli("Z" + "I" * (num_qubits - 1))
    light_cone = LightCone.initialize_from_pauli(circuit, observable)

    with caplog.at_level(logging.WARNING, logger="qiskit_mitigation.slc.bounds.commutator_bounds"):
        with patch("multiprocessing.pool.Pool.close", side_effect=KeyboardInterrupt):
            _bounds = compute_bounds(
                circuit, noise_model_paulis, light_cone, _custom_norm_fn, backwards=False
            )
        assert any("Caught KeyboardInterrupt" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("backwards", [False, True])
def test_compute_bounds_respects_inject_noise_site(backwards: bool):
    """Test that compute_bounds respects InjectNoise.site for both forward and backward modes."""
    num_qubits = 2
    observable = Pauli("ZI")

    def _build_circuit(site: InjectionSite, *, unroll_box: bool = False) -> QuantumCircuit:
        qc = QuantumCircuit(num_qubits)
        qc.rx(0.3, 0)
        body = QuantumCircuit(num_qubits)
        body.h(0)
        body.cx(0, 1)
        body.rx(0.4, 0)
        body.rzz(-0.25, 0, 1)
        if unroll_box:
            qc.append(
                BoxOp(
                    QuantumCircuit(num_qubits),
                    annotations=[InjectNoise(ref="noise_0", modifier_ref="box_0", site=site)],
                ),
                range(num_qubits),
            )
            qc.compose(body, inplace=True)
        else:
            qc.append(
                BoxOp(
                    body, annotations=[InjectNoise(ref="noise_0", modifier_ref="box_0", site=site)]
                ),
                range(num_qubits),
            )
        qc.rx(0.2, 1)
        return qc

    before_circ = _build_circuit(InjectionSite.BEFORE)
    ref_circ = _build_circuit(InjectionSite.AFTER, unroll_box=True)
    after_circ = _build_circuit(InjectionSite.AFTER)

    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(before_circ))

    if backwards:
        before_circ = before_circ.inverse()
        ref_circ = ref_circ.inverse()
        after_circ = after_circ.inverse()
        lc_before = LightCone.initialize_from_measurements(before_circ, measure_active=True)
        lc_ref = LightCone.initialize_from_measurements(ref_circ, measure_active=True)
        lc_after = LightCone.initialize_from_measurements(after_circ, measure_active=True)
    else:
        lc_before = LightCone.initialize_from_pauli(before_circ, observable)
        lc_ref = LightCone.initialize_from_pauli(ref_circ, observable)
        lc_after = LightCone.initialize_from_pauli(after_circ, observable)

    bounds_before = compute_bounds(
        before_circ, noise_model_paulis, lc_before, _record_norm_fn, backwards=backwards
    )
    bounds_ref = compute_bounds(
        ref_circ, noise_model_paulis, lc_ref, _record_norm_fn, backwards=backwards
    )
    bounds_after = compute_bounds(
        after_circ, noise_model_paulis, lc_after, _record_norm_fn, backwards=backwards
    )

    np.testing.assert_allclose(bounds_before["box_0"].rates, bounds_ref["box_0"].rates)
    assert not np.allclose(bounds_before["box_0"].rates, bounds_after["box_0"].rates)
