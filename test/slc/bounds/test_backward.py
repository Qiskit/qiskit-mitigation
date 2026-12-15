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

"""Tests for the backward bounds."""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import BoxOp
from qiskit_mitigation.slc.bounds import compute_backward_bounds, merge_bounds
from qiskit_mitigation.slc.bounds.trivial import trivial_bounds
from qiskit_mitigation.slc.utils import generate_noise_model_paulis
from samplomatic import InjectNoise
from samplomatic.annotations import InjectionSite
from samplomatic.transpiler import generate_boxing_pass_manager
from samplomatic.utils import find_unique_box_instructions

from .. import construct_trotter_circuit

RANDOM_SEED = 42


def test_max_num_boxes():
    """Test limiting the maximum number of BoxOps for which to compute backward bounds."""
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    num_qubits = 50
    circuit = construct_trotter_circuit(
        num_qubits=num_qubits,
        num_trotter_steps=4,
        rx_angle=np.pi / 16,
        rzz_angle=-np.pi / 2,
        use_clifford=False,
    )

    boxes_pm = generate_boxing_pass_manager(
        enable_gates=True,
        enable_measures=True,
        twirling_strategy="active",
        inject_noise_targets="all",
        inject_noise_strategy="individual_modification",
        measure_annotations="all",
        remove_barriers=False,
    )
    boxed_circuit = boxes_pm.run(circuit)

    instructions = find_unique_box_instructions(boxed_circuit)

    noise_model_paulis = generate_noise_model_paulis(instructions)

    max_num_boxes = 2
    backward_bounds = compute_backward_bounds(
        boxed_circuit,
        noise_model_paulis,
        evolution_max_terms=2000,
        max_num_boxes=max_num_boxes,
    )

    trivial = trivial_bounds(boxed_circuit, noise_model_paulis)

    # NOTE: here one would get the the noise model rates from the NoiseLearner
    noise_model_rates = {noise_id: None for noise_id in noise_model_paulis}

    merged_bounds = merge_bounds(
        boxed_circuit,
        backward_bounds,
        trivial,
        noise_model_rates,
        is_clifford_circuit=False,
    )

    with open(Path(__file__).parent.parent / "expected_bwd_bounds.pickle", "rb") as file:
        actual_bwd_bounds = {box: bounds for box, bounds in merged_bounds.items()}
        expected_bwd_bounds = pickle.load(file)
        for idx, key in enumerate(expected_bwd_bounds):
            assert key in actual_bwd_bounds
            expected = (
                np.full(len(expected_bwd_bounds[key]), 2.0)
                if idx >= max_num_boxes
                else expected_bwd_bounds[key]
            )
            assert np.allclose(actual_bwd_bounds[key].rates, expected)


def test_inject_noise_site_before():
    """Test compute_backward_bounds when InjectNoise annotations use site='before'."""
    body0 = QuantumCircuit(2)
    body0.rx(0.4, 0)

    body1 = QuantumCircuit(2)
    body1.rx(0.3, 0)
    body1.rzz(0.25, 0, 1)

    body2 = QuantumCircuit(2)
    body2.rz(0.5, 1)

    circ_mixed = QuantumCircuit(2)
    circ_mixed.append(
        BoxOp(
            body0,
            annotations=[
                InjectNoise(ref="noise_0", modifier_ref="box_0", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )
    circ_mixed.append(
        BoxOp(
            body1,
            annotations=[
                InjectNoise(ref="noise_1", modifier_ref="box_1", site=InjectionSite.BEFORE)
            ],
        ),
        [0, 1],
    )
    circ_mixed.append(
        BoxOp(
            body2,
            annotations=[
                InjectNoise(ref="noise_2", modifier_ref="box_2", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )

    circ_ref = QuantumCircuit(2)
    circ_ref.append(
        BoxOp(
            body0,
            annotations=[
                InjectNoise(ref="noise_0", modifier_ref="box_0", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )
    circ_ref.append(
        BoxOp(
            QuantumCircuit(2),
            annotations=[
                InjectNoise(ref="noise_1", modifier_ref="box_1", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )
    circ_ref.compose(body1, inplace=True)
    circ_ref.append(
        BoxOp(
            body2,
            annotations=[
                InjectNoise(ref="noise_2", modifier_ref="box_2", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )

    circ_after = QuantumCircuit(2)
    circ_after.append(
        BoxOp(
            body0,
            annotations=[
                InjectNoise(ref="noise_0", modifier_ref="box_0", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )
    circ_after.append(
        BoxOp(
            body1,
            annotations=[
                InjectNoise(ref="noise_1", modifier_ref="box_1", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )
    circ_after.append(
        BoxOp(
            body2,
            annotations=[
                InjectNoise(ref="noise_2", modifier_ref="box_2", site=InjectionSite.AFTER)
            ],
        ),
        [0, 1],
    )

    noise_model_paulis = generate_noise_model_paulis(find_unique_box_instructions(circ_mixed))
    bounds_mixed = compute_backward_bounds(circ_mixed, noise_model_paulis)
    bounds_ref = compute_backward_bounds(circ_ref, noise_model_paulis)
    bounds_after = compute_backward_bounds(circ_after, noise_model_paulis)

    for box_id in ("box_0", "box_1", "box_2"):
        np.testing.assert_allclose(bounds_mixed[box_id].rates, bounds_ref[box_id].rates)
    assert not np.allclose(bounds_mixed["box_1"].rates, bounds_after["box_1"].rates)


if __name__ == "__main__":
    test_max_num_boxes()
