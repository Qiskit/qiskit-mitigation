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

"""Unit tests for tightening bounds with a speed limit.

The end-to-end test runs this on a 50-qubit circuit and checks the result against a fixture. These
tests use a circuit small enough to reason about, so that the tightening itself can be asserted.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import BoxOp
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import (
    Pauli,
    PauliLindbladMap,
    PauliList,
    SparseObservable,
    SparsePauliOp,
)
from qiskit_mitigation.slc.bounds import tighten_with_speed_limit
from qiskit_mitigation.slc.bounds.speed_limit import _evolve_by_gate
from qiskit_mitigation.slc.utils import generate_noise_model_paulis
from samplomatic import InjectNoise
from samplomatic.annotations import InjectionSite
from samplomatic.utils import find_unique_box_instructions

# The theoretical maximum of a commutator bound, i.e. the loosest possible starting point.
TRIVIAL_BOUND = 2.0


def _build_inputs(
    num_boxes: int = 2,
) -> tuple[QuantumCircuit, dict[str, PauliLindbladMap], dict]:
    """Builds a boxed circuit with its noise models and trivial starting bounds.

    Starting from the trivial bound of 2 everywhere means any tightening is visible as a decrease.

    Args:
        num_boxes: the number of boxes to place in the circuit.

    Returns:
        A tuple of the circuit, the trivial bounds and the noise model Paulis.
    """
    circuit = QuantumCircuit(3)
    for idx in range(num_boxes):
        body = QuantumCircuit(3)
        body.cx(idx % 2, idx % 2 + 1)
        annotation = InjectNoise(ref=f"noise_{idx}", modifier_ref=f"box_{idx}")
        circuit.append(BoxOp(body, annotations=[annotation]), [0, 1, 2])

    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(circuit))
    bounds = {
        f"box_{idx}": PauliLindbladMap.from_components(
            np.full(len(noise_model_paulis[f"noise_{idx}"]), TRIVIAL_BOUND),
            noise_model_paulis[f"noise_{idx}"],
        )
        for idx in range(num_boxes)
    }
    return circuit, bounds, noise_model_paulis


def test_tightening_never_loosens_a_bound(subtests):
    """Test that the tightened bounds are no looser than the ones supplied.

    Args:
        subtests: the pytest-subtests fixture.
    """
    circuit, bounds, noise_model_paulis = _build_inputs()

    tightened = tighten_with_speed_limit(bounds, circuit, noise_model_paulis, Pauli("ZZI"))

    with subtests.test("the same boxes are reported"):
        assert tightened.keys() == bounds.keys()

    with subtests.test("no bound increases"):
        for box_id, bound in tightened.items():
            assert np.all(bound.rates <= bounds[box_id].rates + 1e-12)

    with subtests.test("at least one bound is actually tightened"):
        assert any(
            np.any(bound.rates < bounds[box_id].rates - 1e-12)
            for box_id, bound in tightened.items()
        )

    with subtests.test("the input bounds are left untouched"):
        for bound in bounds.values():
            np.testing.assert_allclose(bound.rates, TRIVIAL_BOUND)


def test_errors_outside_the_lightcone_are_tightened_to_zero():
    """Test that an error which cannot reach the observable gets a bound of zero.

    Information propagates at a limited speed, so an error term too far from the observable's support
    to influence it within the remaining circuit depth contributes no bias at all.
    """
    circuit, bounds, noise_model_paulis = _build_inputs()

    # An observable supported only on qubit 0 leaves the far end of the circuit outside its cone.
    tightened = tighten_with_speed_limit(bounds, circuit, noise_model_paulis, Pauli("IIZ"))

    assert any(np.any(bound.rates == 0.0) for bound in tightened.values())


@pytest.mark.parametrize(
    "observable",
    [
        Pauli("ZZI"),
        PauliList(["ZZI"]),
        SparsePauliOp(["ZZI"]),
        SparseObservable.from_sparse_list([("ZZ", [2, 1], 1.0)], num_qubits=3),
    ],
    ids=["Pauli", "PauliList", "SparsePauliOp", "SparseObservable"],
)
def test_accepts_every_single_term_observable_type(observable):
    """Test that each accepted observable type yields the same tightening.

    Args:
        observable: the single-term observable to tighten against.
    """
    circuit, bounds, noise_model_paulis = _build_inputs()

    tightened = tighten_with_speed_limit(bounds, circuit, noise_model_paulis, observable)

    reference = tighten_with_speed_limit(bounds, circuit, noise_model_paulis, Pauli("ZZI"))
    for box_id, bound in tightened.items():
        np.testing.assert_allclose(bound.rates, reference[box_id].rates)


@pytest.mark.parametrize(
    "observable",
    [PauliList(["ZZI", "XXI"]), SparsePauliOp(["ZZI", "XXI"])],
    ids=["PauliList", "SparsePauliOp"],
)
def test_a_multi_term_observable_is_rejected(observable):
    """Test that an observable of more than one Pauli term raises.

    Such an observable has to be handled one Pauli at a time, which the caller must do explicitly.

    Args:
        observable: the multi-term observable to reject.
    """
    circuit, bounds, noise_model_paulis = _build_inputs()

    with pytest.raises(NotImplementedError, match="more than 1 Pauli term"):
        tighten_with_speed_limit(bounds, circuit, noise_model_paulis, observable)


def test_a_three_qubit_gate_is_rejected():
    """Test that a circuit containing a gate on more than two qubits raises.

    The speed limit is derived from the circuit's two-qubit connectivity, so a wider gate has no
    defined propagation speed.
    """
    circuit = QuantumCircuit(3)
    body = QuantumCircuit(3)
    body.ccx(0, 1, 2)
    annotation = InjectNoise(ref="noise_0", modifier_ref="box_0")
    circuit.append(BoxOp(body, annotations=[annotation]), [0, 1, 2])

    noise_model_paulis = {
        "noise_0": generate_noise_model_paulis(find_unique_box_instructions(circuit))["noise_0"]
    }
    bounds = {
        "box_0": PauliLindbladMap.from_components(
            np.full(len(noise_model_paulis["noise_0"]), TRIVIAL_BOUND),
            noise_model_paulis["noise_0"],
        )
    }

    with pytest.raises(ValueError, match="more than 2 qubits"):
        tighten_with_speed_limit(bounds, circuit, noise_model_paulis, Pauli("ZZI"))


def test_it_lightcone_evolve():
    """Test _evolve_by_gate with it_lightcone=True."""
    speed_limit_bounds = np.ones((2, 3))
    _evolve_by_gate(speed_limit_bounds, CXGate(), [0, 1], it_lightcone=True)
    assert speed_limit_bounds.shape == (2, 3)


def test_box_with_barrier(caplog):
    """Test that a Barrier inside a BoxOp is skipped and logged."""
    circuit = QuantumCircuit(2)
    body = QuantumCircuit(2)
    body.cx(0, 1)
    body.barrier(range(2))
    circuit.append(
        BoxOp(body, annotations=[InjectNoise(ref="noise_0", modifier_ref="box_0")]), [0, 1]
    )
    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(circuit))
    bounds = {
        "box_0": PauliLindbladMap.from_components(
            np.full(len(noise_model_paulis["noise_0"]), TRIVIAL_BOUND),
            noise_model_paulis["noise_0"],
        )
    }

    with caplog.at_level(logging.DEBUG, logger="qiskit_mitigation.slc.bounds.speed_limit"):
        tightened = tighten_with_speed_limit(bounds, circuit, noise_model_paulis, Pauli("ZZ"))
    assert "box_0" in tightened
    assert "Ignoring instruction of type" in caplog.text


def test_unsupported_observable_type():
    """Test passing unsupported observable type raises TypeError."""
    circuit, bounds, noise_model_paulis = _build_inputs()
    with pytest.raises(TypeError, match="Unsupported observable type"):
        tighten_with_speed_limit(bounds, circuit, noise_model_paulis, [123])


def test_inject_noise_site_before():
    """Test tighten_with_speed_limit respects InjectNoise.site='before'."""
    body0 = QuantumCircuit(3)
    body0.rx(0.4, 0)
    body0.cx(0, 1)

    body1 = QuantumCircuit(3)
    body1.cx(1, 2)

    def _trivial(noise_paulis: dict) -> dict[str, PauliLindbladMap]:
        return {
            f"box_{idx}": PauliLindbladMap.from_components(
                np.full(len(noise_paulis[f"noise_{idx}"]), TRIVIAL_BOUND),
                noise_paulis[f"noise_{idx}"],
            )
            for idx in range(2)
        }

    circ_mixed = QuantumCircuit(3)
    circ_mixed.append(
        BoxOp(
            body0,
            annotations=[
                InjectNoise(ref="noise_0", modifier_ref="box_0", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1, 2],
    )
    circ_mixed.append(
        BoxOp(
            body1,
            annotations=[
                InjectNoise(ref="noise_1", modifier_ref="box_1", site=InjectionSite.BEFORE)
            ],
        ),
        [0, 1, 2],
    )

    circ_ref = QuantumCircuit(3)
    circ_ref.append(
        BoxOp(
            body0,
            annotations=[
                InjectNoise(ref="noise_0", modifier_ref="box_0", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1, 2],
    )
    circ_ref.append(
        BoxOp(
            QuantumCircuit(3),
            annotations=[
                InjectNoise(ref="noise_1", modifier_ref="box_1", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1, 2],
    )
    circ_ref.compose(body1, inplace=True)

    circ_after = QuantumCircuit(3)
    circ_after.append(
        BoxOp(
            body0,
            annotations=[
                InjectNoise(ref="noise_0", modifier_ref="box_0", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1, 2],
    )
    circ_after.append(
        BoxOp(
            body1,
            annotations=[
                InjectNoise(ref="noise_1", modifier_ref="box_1", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1, 2],
    )

    noise_paulis = generate_noise_model_paulis(find_unique_box_instructions(circ_mixed))
    bounds = _trivial(noise_paulis)
    obs = Pauli("ZII")

    tight_mixed = tighten_with_speed_limit(bounds, circ_mixed, noise_paulis, obs)
    tight_ref = tighten_with_speed_limit(bounds, circ_ref, noise_paulis, obs)
    tight_after = tighten_with_speed_limit(bounds, circ_after, noise_paulis, obs)

    for box_id in ("box_0", "box_1"):
        np.testing.assert_allclose(tight_mixed[box_id].rates, tight_ref[box_id].rates)
    # With site='after' on box_1, qubit 1 is outside ZII's cone at box_1; with site='before', cx(1,2) spreads ZII to qubit 1 before hitting box_1's noise.
    assert not np.allclose(tight_mixed["box_1"].rates, tight_after["box_1"].rates)
