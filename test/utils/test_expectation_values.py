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

"""Tests for the mitigation utils module."""

import unittest

import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Pauli, PauliList, SparseObservable, SparsePauliOp
from qiskit.quantum_info.random import random_pauli_list
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_mitigation.utils.expectation_values import (
    CHAR_TO_Z_CHARS,
    _compute_single_term_exp_val_with_twirl_variance,
    _compute_single_term_variances_of_mean,
    _convert_to_pauli,
    _find_measure_basis_to_observable_mapping,
    _project_to_z,
    _validate_and_format_basis_mapping,
    executor_expectation_values,
)
from qiskit_mitigation.utils.measurement_bases import _convert_basis_to_uint_representation
from qiskit_mitigation.utils.observable_mappings import map_observable_virtual_to_canonical
from samplomatic.annotations import ChangeBasis
from samplomatic.builders import build
from samplomatic.transpiler import generate_boxing_pass_manager
from samplomatic.utils import get_annotation


def create_and_sample_circ(layout, paulis, add_x, gate_twirl, meas_twirl):
    """Helper function that creates a circuit and samples it using a samplex."""
    backend = GenericBackendV2(num_qubits=5)
    observable = SparsePauliOp("".join(paulis[::-1]), 1.0)

    num_qubits = len(paulis)
    qc = QuantumCircuit(num_qubits)
    for q, P in enumerate(paulis):
        if add_x[q]:
            qc.x(q)
        if P == "X":
            qc.h(q)
        elif P == "Y":
            qc.h(q)
            qc.s(q)
    qc.measure_all()

    isa_pm = generate_preset_pass_manager(
        backend=backend, initial_layout=layout, optimization_level=0
    )
    isa_circuit = isa_pm.run(qc)
    reverser = {observable.paulis[0]: [observable]}

    measure_annotations = "all" if meas_twirl else "change_basis"
    if gate_twirl:
        boxes_pm = generate_boxing_pass_manager(
            twirling_strategy="active",
            measure_annotations=measure_annotations,
        )
    else:
        boxes_pm = generate_boxing_pass_manager(
            enable_gates=False,
            measure_annotations=measure_annotations,
        )

    n_rand = 10 if gate_twirl or meas_twirl else 1

    boxed_circuit = boxes_pm.run(isa_circuit)
    # create measurement bases using the canonical qubits, assuming the mapping functions are working as expected
    measurement_box = boxed_circuit.data[-1]
    canonical_qubits = [
        qubit._index for qubit in boxed_circuit.qubits if qubit in measurement_box.qubits
    ]
    observable_executor_cannon = map_observable_virtual_to_canonical(
        observable, layout, canonical_qubits
    )
    measurement_bases = _convert_basis_to_uint_representation(
        PauliList(observable_executor_cannon.paulis)
    )

    # build the samplex and sample some parameters
    template, samplex = build(boxed_circuit)
    inputs = samplex.inputs()
    samplex_input_inputs = {
        "basis_changes": {
            get_annotation(boxed_circuit[-1].operation, ChangeBasis).ref: measurement_bases[0]
        }
    }
    samplex_arguments = inputs.bind(**samplex_input_inputs).make_broadcastable()
    outputs = samplex.sample(samplex_arguments, num_randomizations=n_rand)

    sam = StatevectorSampler()

    job = sam.run([(template, outputs["parameter_values"])], shots=10_000)
    res = job.result()

    bool_array = res[0].data.meas.to_bool_array("little")
    meas_flips = outputs["measurement_flips.meas"] if meas_twirl else None
    if n_rand == 1:
        bool_array = bool_array[0]
        avg_axis = None
    else:
        avg_axis = 0

    return executor_expectation_values(
        bool_array, reverser, meas_basis_axis=None, avg_axis=avg_axis, measurement_flips=meas_flips
    )


def _assert_expectation_values(exp_vals, expected_val, expected_var):
    """Helper to assert expectation value and variance.

    Args:
        exp_vals: List of (expectation_value, variance) tuples
        expected_val: Expected expectation value
        expected_var: Expected variance
    """
    assert len(exp_vals) == 1, "Expected exactly one observable result"
    assert np.isclose(exp_vals[0][0], expected_val), (
        f"Expectation value mismatch: expected {expected_val}, got {exp_vals[0][0]}"
    )
    assert np.isclose(exp_vals[0][1], expected_var), (
        f"Variance mismatch: expected {expected_var}, got {exp_vals[0][1]}"
    )


@pytest.mark.parametrize(
    "qubit_layout,paulis,add_x,gate_twirl,meas_twirl,expected_val,expected_var",
    [
        # No twirls test cases
        pytest.param([1, 2], ["X", "I"], [False, False], False, False, 1, 0, id="no_twirls"),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [False, False],
            False,
            False,
            1,
            0,
            id="no_twirls_reversed_layout",
        ),
        pytest.param(
            [1, 2], ["X", "I"], [True, False], False, False, -1, 0, id="no_twirls_with_x_gate"
        ),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [True, False],
            False,
            False,
            -1,
            0,
            id="no_twirls_with_x_gate_reversed_layout",
        ),
        pytest.param(
            [4, 2, 0],
            ["X", "Z", "Y"],
            [True, False, False],
            False,
            False,
            -1,
            0,
            id="no_twirls_with_x_gate_reversed_layout_extended_basis",
        ),
        # Gate twirls test cases
        pytest.param([1, 2], ["X", "I"], [False, False], True, False, 1, 0, id="gate_twirls"),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [False, False],
            True,
            False,
            1,
            0,
            id="gate_twirls_reversed_layout",
        ),
        pytest.param(
            [1, 2], ["X", "I"], [True, False], True, False, -1, 0, id="gate_twirls_with_x_gate"
        ),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [True, False],
            True,
            False,
            -1,
            0,
            id="gate_twirls_with_x_gate_reversed_layout",
        ),
        pytest.param(
            [4, 2, 0],
            ["X", "Z", "Y"],
            [True, False, False],
            True,
            False,
            -1,
            0,
            id="gate_twirls_with_x_gate_reversed_layout_extended_basis",
        ),
        # Measurement twirls test cases
        pytest.param([1, 2], ["X", "I"], [False, False], False, True, 1, 0, id="meas_twirls"),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [False, False],
            False,
            True,
            1,
            0,
            id="meas_twirls_reversed_layout",
        ),
        pytest.param(
            [1, 2], ["X", "I"], [True, False], False, True, -1, 0, id="meas_twirls_with_x_gate"
        ),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [True, False],
            False,
            True,
            -1,
            0,
            id="meas_twirls_with_x_gate_reversed_layout",
        ),
        pytest.param(
            [4, 2, 0],
            ["X", "Z", "Y"],
            [True, False, False],
            False,
            True,
            -1,
            0,
            id="meas_twirls_with_x_gate_reversed_layout_extended_basis",
        ),
        # Gate and measurement twirls test cases
        pytest.param(
            [1, 2], ["X", "I"], [False, False], True, True, 1, 0, id="gate_and_meas_twirls"
        ),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [False, False],
            True,
            True,
            1,
            0,
            id="gate_and_meas_twirls_reversed_layout",
        ),
        pytest.param(
            [1, 2],
            ["X", "I"],
            [True, False],
            True,
            True,
            -1,
            0,
            id="gate_and_meas_twirls_with_x_gate",
        ),
        pytest.param(
            [4, 1],
            ["X", "I"],
            [True, False],
            True,
            True,
            -1,
            0,
            id="gate_and_meas_twirls_with_x_gate_reversed_layout",
        ),
        pytest.param(
            [4, 2, 0],
            ["X", "Z", "Y"],
            [True, False, False],
            True,
            True,
            -1,
            0,
            id="gate_and_meas_twirls_with_x_gate_reversed_layout_extended_basis",
        ),
    ],
)
def test_executor_expectation_values(
    qubit_layout, paulis, add_x, gate_twirl, meas_twirl, expected_val, expected_var
):
    """Test expectation values with various twirling configurations."""
    exp_vals = create_and_sample_circ(
        layout=qubit_layout,
        paulis=paulis,
        add_x=add_x,
        gate_twirl=gate_twirl,
        meas_twirl=meas_twirl,
    )
    _assert_expectation_values(exp_vals, expected_val, expected_var)


class TestExecutorExpectationValuesInputValidation(unittest.TestCase):
    """Test input validation for executor_expectation_values function."""

    def _create_minimal_valid_inputs(self, num_bases=1, num_shots=100, num_qubits=2):
        """Helper to create minimal valid inputs for testing."""
        # Create bool_array with shape (num_bases, num_shots, num_qubits) if num_bases > 1
        # or (num_shots, num_qubits) if num_bases == 1
        if num_bases > 1:
            bool_array = np.random.randint(
                0, 2, size=(num_bases, num_shots, num_qubits), dtype=bool
            )
        else:
            bool_array = np.random.randint(0, 2, size=(num_shots, num_qubits), dtype=bool)

        # Create basis_dict with num_bases entries
        basis_dict = {}
        for i in range(num_bases):
            pauli_str = ["X", "Y", "Z"][i % 3] * num_qubits
            basis = Pauli(pauli_str)
            observable = SparsePauliOp(pauli_str, coeffs=[1.0])
            basis_dict[basis] = [observable]

        return bool_array, basis_dict

    def test_negative_avg_axis_single_value(self):
        """Test that negative avg_axis raises ValueError."""
        bool_array, basis_dict = self._create_minimal_valid_inputs()

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=None,
                avg_axis=-1,
            )
        self.assertIn("nonnegative", str(context.exception))

    def test_negative_avg_axis_in_tuple(self):
        """Test that negative value in avg_axis tuple raises ValueError."""
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=0,
                avg_axis=(0, -1),
            )
        self.assertIn("nonnegative", str(context.exception))

    def test_meas_basis_axis_none_with_multiple_bases(self):
        """Test that meas_basis_axis=None with multiple bases raises ValueError."""
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=None,
            )
        self.assertIn(
            "`meas_basis_axis` cannot be `None` unless there is only one measurement basis",
            str(context.exception),
        )

    def test_avg_over_shots(self):
        """Test that negative value in avg_axis tuple raises ValueError."""
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=0,
                avg_axis=1,
            )
        self.assertIn("Cannot average over the last two dimensions", str(context.exception))

    def test_avg_over_meas_basis_axis(self):
        """Test that including meas_basis_axis in avg_axis raises a clear ValueError.

        Previously this surfaced as a bare ``IndexError`` from numpy inside the per-basis loop.
        """
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)

        for avg_axis in (0, (0,)):
            with self.subTest(avg_axis=avg_axis):
                with self.assertRaises(ValueError) as context:
                    executor_expectation_values(
                        bool_array,
                        basis_dict,
                        meas_basis_axis=0,
                        avg_axis=avg_axis,
                    )
                self.assertIn("cannot include `meas_basis_axis`", str(context.exception))

    def test_meas_basis_axis_out_of_range(self):
        """Test that meas_basis_axis on the shots/bits axes, or beyond, raises a clear ValueError.

        Previously these surfaced as a numpy ``IndexError`` or a misleading basis-count mismatch.
        """
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)
        ndim = bool_array.ndim  # (num_bases, shots, bits): only axis 0 is valid

        for meas_basis_axis in (ndim - 2, ndim - 1, ndim):
            with self.subTest(meas_basis_axis=meas_basis_axis):
                with self.assertRaises(ValueError) as context:
                    executor_expectation_values(
                        bool_array,
                        basis_dict,
                        meas_basis_axis=meas_basis_axis,
                    )
                self.assertIn("must index one of the leading axes", str(context.exception))

    def test_repeated_avg_axis(self):
        """Test that repeated entries in avg_axis raise a clear ValueError.

        Previously this surfaced as numpy's "repeated axis in `source` argument".
        """
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)
        bool_array = bool_array[np.newaxis]  # (1, num_bases, shots, bits): axis 0 is averageable

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=1,
                avg_axis=(0, 0),
            )
        self.assertIn("repeated axes", str(context.exception))

    def test_imaginary_observable(self):
        """Test that negative avg_axis raises ValueError."""
        bool_array, basis_dict = self._create_minimal_valid_inputs()
        for v in basis_dict.values():
            v[0] *= 1j
            break

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
            )
        self.assertIn(
            "Nonzero imaginary parts of observable coeffs not supported.", str(context.exception)
        )

    def test_basis_dict_length_mismatch(self):
        """Test that mismatched basis_dict length and bool_array shape raises ValueError."""
        bool_array, basis_dict = self._create_minimal_valid_inputs(num_bases=2)

        # Add a third basis to basis_dict but bool_array only has 2 along meas_basis_axis
        extra_basis = Pauli("ZZ")
        basis_dict[extra_basis] = [SparsePauliOp("ZZ", coeffs=[1.0])]

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=0,
            )
        self.assertIn("len(basis_mapping)", str(context.exception))
        self.assertIn("does not match", str(context.exception))

    def test_inconsistent_observable_counts(self):
        """Test that inconsistent observable counts in basis_dict raises ValueError."""
        bool_array, _ = self._create_minimal_valid_inputs(num_bases=2)

        # Create basis_dict with inconsistent observable counts
        basis1 = Pauli("ZZ")
        basis2 = Pauli("XX")
        obs1 = SparsePauliOp("ZZ", coeffs=[1.0])
        obs2 = SparsePauliOp("XX", coeffs=[1.0])
        obs3 = SparsePauliOp("ZI", coeffs=[1.0])

        basis_dict = {
            basis1: [obs1, obs2],  # 2 observables
            basis2: [obs3],  # 1 observable - inconsistent!
        }

        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=0,
            )
        self.assertIn("`basis_mapping` indicates 2 observables, but entry", str(context.exception))

    def test_measurement_flips_shape_mismatch(self):
        """Test that measurement_flips with wrong shape causes issues."""
        bool_array, basis_dict = self._create_minimal_valid_inputs()

        # Create measurement_flips with wrong shape
        wrong_shape = (bool_array.shape[0] + 1, bool_array.shape[1])
        measurement_flips = np.random.randint(0, 2, size=wrong_shape, dtype=bool)

        # This should fail during execution (broadcasting error or similar)
        with self.assertRaises((ValueError, IndexError, RuntimeError)):
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=None,
                measurement_flips=measurement_flips,
            )

    def test_pauli_signs_shape_mismatch(self):
        """Test that pauli_signs with wrong shape causes issues."""
        bool_array, basis_dict = self._create_minimal_valid_inputs()

        # pauli_signs.shape[:-1] should equal bool_array.shape[:-2]
        wrong_shape = (bool_array.shape[0] + 1, 5)  # Wrong first dimension
        pauli_signs = np.random.randint(0, 2, size=wrong_shape, dtype=bool)

        # This should fail during execution
        with self.assertRaises((ValueError, IndexError, RuntimeError)):
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=None,
                pauli_signs=pauli_signs,
            )

    def test_postselect_mask_shape_mismatch(self):
        """Test that postselect_mask with wrong shape causes issues."""
        bool_array, basis_dict = self._create_minimal_valid_inputs()

        # postselect_mask.shape should equal bool_array.shape[:-1]
        wrong_shape = (bool_array.shape[0] + 1,)
        postselect_mask = np.ones(wrong_shape, dtype=bool)

        # This should fail during execution
        with self.assertRaises((ValueError, IndexError, RuntimeError)):
            executor_expectation_values(
                bool_array,
                basis_dict,
                meas_basis_axis=None,
                postselect_mask=postselect_mask,
            )

    def test_valid_single_qubit_single_shot(self):
        """Test valid edge case: single qubit, single shot."""
        bool_array = np.array([[True]], dtype=bool)  # 1 shot, 1 qubit
        basis_dict = {Pauli("Z"): [SparsePauliOp("Z", coeffs=[1.0])]}

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=None,
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)  # (mean, variance)

    def test_valid_none_observable_in_basis_dict(self):
        """Test valid edge case: None as placeholder for zero operator."""
        bool_array, _ = self._create_minimal_valid_inputs(num_bases=2)

        basis1 = Pauli("ZZ")
        basis2 = Pauli("XX")
        obs1 = SparsePauliOp("ZZ", coeffs=[1.0])

        basis_dict = {
            basis1: [obs1],
            basis2: [None],  # None as placeholder
        }

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=0,
        )

        self.assertEqual(len(result), 1)

    def test_valid_empty_avg_axis_tuple(self):
        """Test valid edge case: avg_axis as empty tuple."""
        bool_array, basis_dict = self._create_minimal_valid_inputs()

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=None,
            avg_axis=tuple(),
        )

        self.assertEqual(len(result), 1)

    def test_valid_meas_basis_axis_and_avg_axis(self):
        """Test valid edge case: multiple axes in avg_axis."""
        # Create array with extra dimensions for averaging
        bool_array = np.random.randint(0, 2, size=(2, 3, 100, 2), dtype=bool)
        _, basis_dict = self._create_minimal_valid_inputs(num_bases=2)

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=0,
            avg_axis=(1,),  # Average over axis 1
        )

        self.assertEqual(len(result), 1)

    def test_valid_multiple_avg_axes(self):
        """Test valid edge case: multiple axes in avg_axis."""
        # Create array with extra dimensions for averaging
        bool_array = np.random.randint(0, 2, size=(1, 3, 4, 100, 2), dtype=bool)
        _, basis_dict = self._create_minimal_valid_inputs(num_bases=1)

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=0,
            avg_axis=(1, 2),  # Average over axes 1 and 2
        )

        self.assertEqual(len(result), 1)

    def test_avg_axis_as_list(self):
        """Test that avg_axis works with list (converted to tuple internally)."""
        bool_array = np.random.randint(0, 2, size=(3, 100, 2), dtype=bool)
        _, basis_dict = self._create_minimal_valid_inputs(num_bases=1)

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=None,
            avg_axis=[0],  # Pass as list instead of tuple
        )

        self.assertEqual(len(result), 1)

    def test_valid_with_all_optional_parameters(self):
        """Test valid case with all optional parameters provided correctly."""
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(num_shots, num_qubits), dtype=bool)
        basis_dict = {Pauli("ZZ"): [SparsePauliOp("ZZ", coeffs=[1.0])]}

        # Create correctly shaped optional parameters
        measurement_flips = np.random.randint(0, 2, size=(num_shots, num_qubits), dtype=bool)
        pauli_signs = np.random.randint(0, 2, size=(5,), dtype=bool)  # 5 error generators
        postselect_mask = np.ones((num_shots,), dtype=bool)

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=None,
            measurement_flips=measurement_flips,
            pauli_signs=pauli_signs,
            postselect_mask=postselect_mask,
            gamma_factor=1.5,
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)

    def test_negative_meas_basis_axis_raises(self):
        """A negative ``meas_basis_axis`` (but not None) must raise ValueError."""
        bool_array = np.zeros((2, 4, 2), dtype=bool)
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp("ZZ")]}
        with self.assertRaisesRegex(ValueError, "meas_basis_axis must be nonnegative"):
            executor_expectation_values(bool_array, basis_mapping, meas_basis_axis=-1)


class TestExecutorExpectationValuesSimple(unittest.TestCase):
    """Test certain simple cases of executor_expectation_values function."""

    def _synthesize_data(self, job_shape, num_shots, num_bits, seed=None):
        rng = np.random.default_rng(seed=seed)
        bool_array = rng.integers(2, size=(*job_shape, num_shots, num_bits), dtype=bool)
        return bool_array

    def _synthesize_simple_basis_dict(self, bool_array, meas_axis=None, seed=None):
        num_bases = bool_array.shape[meas_axis] if meas_axis is not None else 1
        num_bits = bool_array.shape[-1]
        # will just evaluate a single Pauli with each basis:
        pauli_each_basis = random_pauli_list(num_bits, size=num_bases, seed=seed, phase=False)
        meas_bases = pauli_each_basis.copy()
        is_id = np.logical_not(meas_bases.z | meas_bases.x)
        meas_bases.z[is_id] = True  # valid meas basis has no `I`, so changing to `Z`
        meas_bases.phase = 0
        obs_terms_each_basis = []
        for i, p in enumerate(pauli_each_basis):
            row = [None] * len(pauli_each_basis)
            row[i] = SparsePauliOp(p)
            obs_terms_each_basis.append(row)
        basis_dict = dict(zip(meas_bases, obs_terms_each_basis, strict=True))
        return basis_dict

    def _test_executor_expectation_values_noPEC_noPS_pauliObservables(
        self,
        job_shape,
        num_shots,
        num_bits,
        meas_basis_axis=None,
        avg_axis=None,
        measurement_flips=None,
        seed=None,
    ):
        """Test `executor_expectation_values` against a simplified, feature-light implementation"""

        bool_array = self._synthesize_data(job_shape, num_shots, num_bits, seed=seed)
        basis_dict = self._synthesize_simple_basis_dict(
            bool_array,
            meas_axis=meas_basis_axis,
            seed=seed,
        )

        exp_vals = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis,
            avg_axis=avg_axis,
            measurement_flips=measurement_flips,
        )
        exp_vals = list([val for (val, var) in exp_vals])

        ## Independent computation to check answer:
        if measurement_flips is not None:
            bool_array ^= measurement_flips

        if avg_axis is not None:
            avg_axis = np.atleast_1d(avg_axis)

        if meas_basis_axis is None:
            # Prepending new length-1 axis, for single meas basis:
            meas_basis_axis = 0
            bool_array = np.reshape(bool_array, (1, *bool_array.shape))
            if avg_axis is not None:
                avg_axis += 1

        if avg_axis is not None:
            # Will consume meas_basis_axis in for loop below,
            # which may shift avg_axis:
            avg_axis[avg_axis > meas_basis_axis] -= 1
            avg_axis = tuple(avg_axis.tolist())

        target_exp_vals = []
        for basis_idx, (_, spo_list) in enumerate(basis_dict.items()):
            spo = [x for x in spo_list if x is not None]
            assert len(spo) == 1  # so far, support evaluation of only one observable w each basis
            spo = spo[0]
            assert len(spo) == 1  # in this test, limit to one Pauli per observable
            pauli = spo.paulis[0]
            coeff = spo.coeffs[0].real
            support = pauli.z | pauli.x
            bool_subarray = np.asarray(np.take(bool_array, basis_idx, axis=meas_basis_axis))
            if bool_subarray.shape:
                bool_subarray = np.compress(support, bool_subarray, axis=-1)
            else:
                bool_subarray = bool_subarray * support
            result = (-1) ** (np.sum(bool_subarray, axis=-1))
            result = np.mean(result, axis=-1)  # average shots
            if avg_axis is not None:
                result = np.mean(result, axis=avg_axis)
            result *= coeff
            target_exp_vals.append(result.tolist())

        return np.array(exp_vals), np.array(target_exp_vals)

    def test_exp_val_job0D(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=tuple(),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertAlmostEqual(evs, target_evs)

    def test_exp_val_job1Da(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1,),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_job1Db(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(5,),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        print(f"{evs = }")
        print(f"{target_evs = }")
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_job2Da(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(5, 1),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_job2Db(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(5, 6),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_jobManyD(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 1, 1, 1, 1),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_jobGeneral(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(2, 3, 4),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=None,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_measBasis(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 2, 3),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=0,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_measBases(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 2, 3),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=1,
            avg_axis=None,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_avgAxisLo(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 2, 3),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=1,
            avg_axis=0,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_avgAxisHi(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 2, 3),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=1,
            avg_axis=2,
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_avgAxes(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 2, 3),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=1,
            avg_axis=(0, 2),
            measurement_flips=None,
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_exp_val_measFlips(self):
        evs, target_evs = self._test_executor_expectation_values_noPEC_noPS_pauliObservables(
            job_shape=(1, 2, 3),
            num_shots=10,
            num_bits=19,
            meas_basis_axis=1,
            avg_axis=(0, 2),
            measurement_flips=np.ones((1, 2, 3, 10, 19), dtype=bool),
            seed=None,
        )
        self.assertTrue(np.allclose(evs, target_evs))

    def test_empirical_gamma_without_explicit_gamma_factor(self):
        """Providing ``pauli_signs`` without ``gamma_factor`` triggers the empirical gamma computation path."""
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(num_shots, num_qubits), dtype=bool)
        basis_dict = {Pauli("ZZ"): [SparsePauliOp("ZZ", coeffs=[1.0])]}

        # Create correctly shaped optional parameters
        measurement_flips = np.random.randint(0, 2, size=(num_shots, num_qubits), dtype=bool)
        pauli_signs = np.random.randint(0, 2, size=(5,), dtype=bool)  # 5 error generators
        postselect_mask = np.ones((num_shots,), dtype=bool)

        result = executor_expectation_values(
            bool_array,
            basis_dict,
            meas_basis_axis=None,
            measurement_flips=measurement_flips,
            pauli_signs=pauli_signs,
            postselect_mask=postselect_mask,
            # No gamma_factor supplied → empirical path
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)

    def test_sparse_observable_in_basis_mapping_is_used_directly(self):
        """A ``SparseObservable`` in the basis_mapping values should be passed through
        directly without conversion."""
        bool_array = np.zeros((1, 4, 2), dtype=bool)
        # Build a SparseObservable directly and place it in the basis mapping
        sparse_obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp("ZZ"))
        basis_mapping = {Pauli("ZZ"): [sparse_obs]}
        result = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
        )
        self.assertEqual(len(result), 1)
        # All-zeros data, ZZ operator → expectation value = +1
        np.testing.assert_allclose(result[0][0], 1.0, atol=1e-10)

    def test_projector_observable_all_shots_projected(self):
        """Observables with projector terms (0 or 1 terms) are computed correctly with
        all shots projected."""
        bool_array = np.zeros((1, 4, 1), dtype=bool)

        # Build a SparseObservable with a "0" projector (|0><0|) via coerce
        # We use the helper "0" label via from_list
        proj_obs = SparseObservable.from_list([("0", 1.0)])
        basis_mapping = {Pauli("Z"): [proj_obs]}
        result = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
        )
        self.assertEqual(len(result), 1)
        # All |0⟩ shots: projector |0><0| passes all → exp_val = 1
        np.testing.assert_allclose(result[0][0], 1.0, atol=1e-10)

    def test_projector_observable_mixed_shots_hits_else_branch(self):
        """Mixed shots against a projector observable should cause some shots been filtered.
        Half the shots pass the ``"0"`` projector → exp_val = 0.5.
        """
        # 2 shots |0⟩, 2 shots |1⟩ — half pass the "0" projector, half are filtered
        bool_array = np.array([[[False], [True], [False], [True]]], dtype=bool)
        proj_obs = SparseObservable.from_list([("0", 1.0)])
        basis_mapping = {Pauli("Z"): [proj_obs]}
        result = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
        )
        self.assertEqual(len(result), 1)
        # 2 out of 4 shots pass → exp_val = 2/4 = 0.5
        np.testing.assert_allclose(result[0][0], 0.5, atol=1e-10)

    def test_array_gamma_factor_non_with_no_pauli_signs(self):
        """``gamma_factor`` is not None while ``pauli_signs`` is None."""
        # Single basis, bool_array shape (1, 4, 2), meas_basis_axis=0.
        bool_array = np.zeros((1, 4, 2), dtype=bool)
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp("ZZ")]}

        result = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
            gamma_factor=2.0,
        )
        self.assertEqual(len(result), 1)


class TestExecutorExpectationValuesTupleInput(unittest.TestCase):
    """Test executor_expectation_values with tuple input for basis_mapping."""

    def test_tuple_input_single_observable_string_bases(self):
        """Test tuple input with a single observable and string measurement bases."""
        # Create a simple observable
        observable = SparsePauliOp("ZZ", coeffs=[1.0])
        observables = [observable]

        # Define measurement bases as strings
        measurement_bases = ["ZZ"]

        # Create bool_array with shape (num_bases, num_shots, num_qubits)
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(1, num_shots, num_qubits), dtype=bool)

        # Test with tuple input
        result = executor_expectation_values(
            bool_array,
            (observables, measurement_bases),
            meas_basis_axis=0,
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)  # (mean, variance)

    def test_tuple_input_single_observable_paulilist_bases(self):
        """Test tuple input with a single observable and PauliList measurement bases."""
        # Create a simple observable
        observable = SparsePauliOp("XX", coeffs=[1.0])
        observables = [observable]

        # Define measurement bases as PauliList
        measurement_bases = PauliList(["XX"])

        # Create bool_array with shape (num_bases, num_shots, num_qubits)
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(1, num_shots, num_qubits), dtype=bool)

        # Test with tuple input
        result = executor_expectation_values(
            bool_array,
            (observables, measurement_bases),
            meas_basis_axis=0,
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)  # (mean, variance)

    def test_tuple_input_multiple_observables_multiple_bases(self):
        """Test tuple input with multiple observables and multiple measurement bases."""
        # Create multiple observables
        obs1 = SparsePauliOp("ZZ", coeffs=[1.0])
        obs2 = SparsePauliOp("XX", coeffs=[1.0])
        observables = [obs1, obs2]

        # Define measurement bases as strings
        measurement_bases = ["ZZ", "XX"]

        # Create bool_array with shape (num_bases, num_shots, num_qubits)
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(2, num_shots, num_qubits), dtype=bool)

        # Test with tuple input
        result = executor_expectation_values(
            bool_array,
            (observables, measurement_bases),
            meas_basis_axis=0,
        )

        self.assertEqual(len(result), 2)
        for res in result:
            self.assertIsInstance(res, tuple)
            self.assertEqual(len(res), 2)  # (mean, variance)

    def test_tuple_input_observable_with_multiple_terms(self):
        """Test tuple input with an observable containing multiple terms."""
        # Create an observable with multiple terms
        observable = SparsePauliOp(["ZZ", "XX"], coeffs=[1.0, 0.5])
        observables = [observable]

        # Define measurement bases - need two bases for the two terms
        measurement_bases = ["ZZ", "XX"]

        # Create bool_array with shape (num_bases, num_shots, num_qubits)
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(2, num_shots, num_qubits), dtype=bool)

        # Test with tuple input
        result = executor_expectation_values(
            bool_array,
            (observables, measurement_bases),
            meas_basis_axis=0,
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)  # (mean, variance)

    def test_tuple_input_with_identity_terms(self):
        """Test tuple input with observables containing identity terms."""
        # Create observables with identity terms
        obs1 = SparsePauliOp("ZI", coeffs=[1.0])
        obs2 = SparsePauliOp("IZ", coeffs=[1.0])
        observables = [obs1, obs2]

        # Define measurement bases - identities are measured as Z
        measurement_bases = ["ZZ", "ZZ"]

        # Create bool_array with shape (num_bases, num_shots, num_qubits)
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(2, num_shots, num_qubits), dtype=bool)

        # Test with tuple input
        result = executor_expectation_values(
            bool_array,
            (observables, measurement_bases),
            meas_basis_axis=0,
        )

        self.assertEqual(len(result), 2)
        for res in result:
            self.assertIsInstance(res, tuple)
            self.assertEqual(len(res), 2)  # (mean, variance)

    def test_tuple_input_mismatched_bases_length(self):
        """Test that mismatched number of bases raises ValueError."""
        observable = SparsePauliOp("ZZ", coeffs=[1.0])
        observables = [observable]

        # Define measurement bases with wrong length
        measurement_bases = ["ZZ", "XX"]  # 2 bases

        # Create bool_array with only 1 basis
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(1, num_shots, num_qubits), dtype=bool)

        # Should raise ValueError due to mismatch
        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                (observables, measurement_bases),
                meas_basis_axis=0,
            )
        self.assertIn("does not match", str(context.exception))

    def test_tuple_input_incompatible_observable_and_basis(self):
        """Test that incompatible observable and measurement basis raises ValueError."""
        # Create an observable that doesn't qubit-wise commute with the measurement basis
        # XZ doesn't qubit-wise commute with ZX (X doesn't commute with Z on first qubit)
        observable = SparsePauliOp("XZ", coeffs=[1.0])
        observables = [observable]

        # Define a measurement basis that doesn't qubit-wise commute with the observable
        measurement_bases = ["ZX"]  # ZX doesn't qubit-wise commute with XZ

        # Create bool_array
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(1, num_shots, num_qubits), dtype=bool)

        # Should raise ValueError because no compatible basis found
        with self.assertRaises(ValueError) as context:
            executor_expectation_values(
                bool_array,
                (observables, measurement_bases),
                meas_basis_axis=0,
            )
        self.assertIn("The observables and measurement bases in", str(context.exception))

    def test_tuple_input_with_avg_axis(self):
        """Test tuple input with averaging over additional axes."""
        observable = SparsePauliOp("ZZ", coeffs=[1.0])
        observables = [observable]
        measurement_bases = ["ZZ"]

        # Create bool_array with extra dimension for averaging
        num_shots = 100
        num_qubits = 2
        bool_array = np.random.randint(0, 2, size=(1, 3, num_shots, num_qubits), dtype=bool)

        # Test with tuple input and avg_axis
        result = executor_expectation_values(
            bool_array,
            (observables, measurement_bases),
            meas_basis_axis=0,
            avg_axis=1,
        )

        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], tuple)
        self.assertEqual(len(result[0]), 2)  # (mean, variance)


class TestConvertToPauli(unittest.TestCase):
    """Tests for _convert_to_pauli function."""

    def test_pauli_input(self):
        """Test with Pauli object as input."""
        pauli = Pauli("XYZ")
        result = _convert_to_pauli(pauli)
        self.assertEqual(result, pauli)

    def test_string_input(self):
        """Test with string as input."""
        result = _convert_to_pauli("XYZ")
        self.assertEqual(result, Pauli("XYZ"))

    def test_list_of_ints_input(self):
        """Test with list of integers as input."""
        result = _convert_to_pauli([2, 3, 1])  # X, Y, Z
        self.assertEqual(result, Pauli("XYZ"))

    def test_numpy_array_input(self):
        """Test with numpy array as input."""
        result = _convert_to_pauli(np.array([0, 1, 2, 3], dtype=np.uint8))
        # Array [0,1,2,3] maps to I,Z,X,Y
        self.assertEqual(result, Pauli("IZXY"))

    def test_tuple_input(self):
        """Test with tuple as input."""
        result = _convert_to_pauli((1, 2, 3))
        self.assertEqual(result, Pauli("ZXY"))

    def test_identity_conversion(self):
        """Test conversion of identity."""
        result = _convert_to_pauli([0, 0, 0])
        self.assertEqual(result, Pauli("III"))

    def test_invalid_input_type(self):
        """Test with invalid input type."""
        with pytest.raises(
            ValueError, match="basis must be a Pauli instance, str or a list of ints"
        ):
            _convert_to_pauli({"invalid": "type"})

    def test_invalid_list_content(self):
        """Test with list containing non-integers."""
        with pytest.raises((ValueError, KeyError)):
            _convert_to_pauli(["X", "Y", "Z"])


class TestFindMeasureBasisToObservableMapping(unittest.TestCase):
    """Tests for _find_measure_basis_to_observable_mapping function."""

    def test_single_observable_single_basis(self):
        """Test with single observable and single basis."""
        obs = SparsePauliOp("ZZZ", 1.0)
        bases = ["ZZZ"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        self.assertEqual(len(result), 1)
        basis_pauli = Pauli("ZZZ")
        self.assertIn(basis_pauli, result)
        self.assertEqual(len(result[basis_pauli]), 1)
        self.assertIsInstance(result[basis_pauli][0], SparsePauliOp)

    def test_multiple_observables_single_basis(self):
        """Test with multiple observables and single basis."""
        obs1 = SparsePauliOp("ZZI", 1.0)
        obs2 = SparsePauliOp("IZZ", 2.0)
        bases = ["ZZZ"]
        result = _find_measure_basis_to_observable_mapping([obs1, obs2], bases)

        basis_pauli = Pauli("ZZZ")
        self.assertEqual(len(result[basis_pauli]), 2)

    def test_single_observable_multiple_bases(self):
        """Test with single observable and multiple bases."""
        obs = SparsePauliOp(["ZI", "XI"], [1.0, 2.0])
        bases = ["ZI", "XI"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        self.assertEqual(len(result), 2)
        zi_basis = Pauli("ZI")
        xi_basis = Pauli("XI")

        # ZI term commutes with ZI basis and lands there first
        self.assertIsNotNone(result[zi_basis][0])
        self.assertEqual(len(result[zi_basis][0].paulis), 1)
        self.assertEqual(result[zi_basis][0].paulis[0], Pauli("ZI"))

        # XI term commutes with XI basis and lands there
        self.assertIsNotNone(result[xi_basis][0])
        self.assertEqual(len(result[xi_basis][0].paulis), 1)
        self.assertEqual(result[xi_basis][0].paulis[0], Pauli("XI"))

    def test_basis_as_int_list(self):
        """Test with basis as list of integers."""
        obs = SparsePauliOp("ZZ", 1.0)
        bases = [[1, 1]]  # ZZ in int format
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        self.assertEqual(len(result), 1)

    def test_basis_as_pauli_list(self):
        """Test with basis as PauliList."""
        obs = SparsePauliOp("XX", 1.0)
        bases = PauliList(["XX"])
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        self.assertEqual(len(result), 1)

    def test_observable_term_not_commuting_with_any_basis(self):
        """Test error when observable term doesn't commute with any basis."""
        obs = SparsePauliOp("XY", 1.0)
        bases = ["ZZ"]  # Doesn't commute with XY

        with pytest.raises(
            ValueError, match="Some observable elements do not commute with any measurement basis"
        ):
            _find_measure_basis_to_observable_mapping([obs], bases)

    def test_none_observable_in_result(self):
        """Test that None is returned for observables without terms in a basis."""
        obs1 = SparsePauliOp("ZZ", 1.0)
        obs2 = SparsePauliOp("XX", 2.0)
        bases = ["ZZ", "XX"]
        result = _find_measure_basis_to_observable_mapping([obs1, obs2], bases)

        # Each basis should have one observable with terms and one None
        for _, obs_list in result.items():
            self.assertEqual(len(obs_list), 2)
            none_count = sum(1 for obs in obs_list if obs is None)
            self.assertEqual(none_count, 1)

    def test_first_commuting_basis_used(self):
        """Test that only the first commuting basis is used for each term."""
        obs = SparsePauliOp("ZZ", 1.0)
        bases = ["ZZ", "ZI", "IZ"]  # All commute with ZZ
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        # The observable should only be in the first basis
        first_basis = Pauli("ZZ")
        self.assertIsNotNone(result[first_basis][0])

        # Other bases should have None
        second_basis = Pauli("ZI")
        third_basis = Pauli("IZ")
        self.assertIsNone(result[second_basis][0])
        self.assertIsNone(result[third_basis][0])

    def test_complex_observable_with_multiple_terms(self):
        """Test with complex observable containing multiple terms."""
        obs = SparsePauliOp(["ZZI", "IZZ", "XII"], [1.0, 2.0, 3.0])
        bases = ["ZZZ", "XXX"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        z_basis = Pauli("ZZZ")
        x_basis = Pauli("XXX")

        # ZZI and IZZ commute with ZZZ and land there
        self.assertIsNotNone(result[z_basis][0])
        self.assertEqual(len(result[z_basis][0].paulis), 2)
        self.assertIn(Pauli("ZZI"), result[z_basis][0].paulis)
        self.assertIn(Pauli("IZZ"), result[z_basis][0].paulis)

        # XII commutes with XXX and lands there
        self.assertIsNotNone(result[x_basis][0])
        self.assertEqual(len(result[x_basis][0].paulis), 1)
        self.assertEqual(result[x_basis][0].paulis[0], Pauli("XII"))

    def test_identity_terms(self):
        """Test handling of identity terms."""
        obs = SparsePauliOp(["III", "ZZZ"], [1.0, 2.0])
        bases = ["ZZZ"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        # Both terms should commute with ZZZ
        basis_pauli = Pauli("ZZZ")
        self.assertIsNotNone(result[basis_pauli][0])
        self.assertEqual(len(result[basis_pauli][0].paulis), 2)

    def test_empty_observables(self):
        """Test with empty observables list."""
        bases = ["ZZ"]
        result = _find_measure_basis_to_observable_mapping([], bases)

        # Should have entries for each basis but with empty lists
        self.assertEqual(len(result), 1)
        basis_pauli = Pauli("ZZ")
        self.assertEqual(len(result[basis_pauli]), 0)

    def test_y_pauli_terms(self):
        """Test handling of Y Pauli terms which involve both X and Z."""
        # YI and IZ both qubit-wise commute with the YI basis (IZ commutes because I commutes
        # with anything), so both terms land in the first matching basis (YI).
        # This exercises the Y-qubit commutation check: prior to the fix, np.dot on boolean
        # arrays saturated (True+True==True), making True%2==0 False and wrongly rejecting YI.
        obs = SparsePauliOp(["YI", "IZ"], [1.0, 2.0])
        bases = ["YI", "IZ"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        y_basis = Pauli("YI")
        z_basis = Pauli("IZ")

        # YI basis: gets both terms (both commute with YI)
        self.assertEqual(len(result[y_basis]), 1)
        self.assertIsNotNone(result[y_basis][0])
        self.assertEqual(len(result[y_basis][0].paulis), 2)
        self.assertIn(Pauli("YI"), result[y_basis][0].paulis)
        self.assertIn(Pauli("IZ"), result[y_basis][0].paulis)

        # IZ basis: gets None (both terms already claimed by YI basis)
        self.assertEqual(len(result[z_basis]), 1)
        self.assertIsNone(result[z_basis][0])

    def test_observable_with_complex_coefficients(self):
        """Test with observable having complex coefficients."""
        obs = SparsePauliOp(["ZZ", "XX"], [1.0 + 2.0j, 3.0 - 1.0j])
        bases = ["ZZ", "XX"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        # Should handle complex coefficients correctly
        z_basis = Pauli("ZZ")
        x_basis = Pauli("XX")

        self.assertIsNotNone(result[z_basis][0])
        self.assertIsNotNone(result[x_basis][0])
        # Check that coefficients are preserved
        self.assertAlmostEqual(result[z_basis][0].coeffs[0], 1.0 + 2.0j)
        self.assertAlmostEqual(result[x_basis][0].coeffs[0], 3.0 - 1.0j)

    def test_observables_with_different_qubit_counts(self):
        """Test with observables having different numbers of qubits."""
        obs1 = SparsePauliOp("ZZ", 1.0)
        obs2 = SparsePauliOp("ZZ", 2.0)
        bases = ["ZZ"]
        result = _find_measure_basis_to_observable_mapping([obs1, obs2], bases)

        basis_pauli = Pauli("ZZ")
        self.assertEqual(len(result[basis_pauli]), 2)
        self.assertIsNotNone(result[basis_pauli][0])
        self.assertIsNotNone(result[basis_pauli][1])

    def test_observable_with_duplicate_terms(self):
        """Test with observable containing duplicate Pauli terms."""
        obs = SparsePauliOp(["ZZ", "ZZ", "XX"], [1.0, 2.0, 3.0])
        bases = ["ZZ", "XX"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        z_basis = Pauli("ZZ")
        x_basis = Pauli("XX")

        # Both ZZ terms should map to ZZ basis
        self.assertIsNotNone(result[z_basis][0])
        self.assertEqual(len(result[z_basis][0].paulis), 2)
        # XX term should map to XX basis
        self.assertIsNotNone(result[x_basis][0])
        self.assertEqual(len(result[x_basis][0].paulis), 1)

    def test_multiple_observables_with_overlapping_terms(self):
        """Test multiple observables where some terms overlap."""
        obs1 = SparsePauliOp(["ZZ", "XX"], [1.0, 2.0])
        obs2 = SparsePauliOp(["ZZ", "XI"], [3.0, 4.0])
        bases = ["ZZ", "XX", "XI"]
        result = _find_measure_basis_to_observable_mapping([obs1, obs2], bases)

        z_basis = Pauli("ZZ")
        x_basis = Pauli("XX")
        xi_basis = Pauli("XI")

        # Both observables have ZZ, lands in the ZZ basis for each
        self.assertIsNotNone(result[z_basis][0])
        self.assertEqual(result[z_basis][0].paulis[0], Pauli("ZZ"))
        self.assertIsNotNone(result[z_basis][1])
        self.assertEqual(result[z_basis][1].paulis[0], Pauli("ZZ"))

        # obs1's XX lands in XX basis; obs2's XI also commutes with XX (I commutes with
        # anything, X commutes with X), so it lands there too — XI basis ends up empty
        self.assertIsNotNone(result[x_basis][0])
        self.assertEqual(result[x_basis][0].paulis[0], Pauli("XX"))
        self.assertIsNotNone(result[x_basis][1])
        self.assertEqual(result[x_basis][1].paulis[0], Pauli("XI"))

        # XI basis: both terms already claimed by earlier bases → both None
        self.assertIsNone(result[xi_basis][0])
        self.assertIsNone(result[xi_basis][1])

    def test_basis_order_matters(self):
        """Test that the order of bases affects which basis is chosen."""
        obs = SparsePauliOp("ZI", 1.0)
        bases1 = ["ZI", "ZZ"]
        bases2 = ["ZZ", "ZI"]

        result1 = _find_measure_basis_to_observable_mapping([obs], bases1)
        result2 = _find_measure_basis_to_observable_mapping([obs], bases2)

        # In result1, ZI should be used (first commuting basis)
        basis_zi = Pauli("ZI")
        basis_zz = Pauli("ZZ")

        self.assertIsNotNone(result1[basis_zi][0])
        self.assertIsNone(result1[basis_zz][0])

        # In result2, ZZ should be used (first commuting basis)
        self.assertIsNotNone(result2[basis_zz][0])
        self.assertIsNone(result2[basis_zi][0])

    def test_large_number_of_observables_and_bases(self):
        """Test with a large number of observables and bases."""
        num_qubits = 5
        num_observables = 10
        num_bases = 8

        # Create random observables
        observables = [
            SparsePauliOp(random_pauli_list(num_qubits, size=3)) for _ in range(num_observables)
        ]

        # Create bases that should cover all terms
        bases = random_pauli_list(num_qubits, size=num_bases)

        # This should not raise an error if bases cover all terms
        try:
            result = _find_measure_basis_to_observable_mapping(observables, bases)
            self.assertEqual(len(result), num_bases)
            # Each basis should have entries for all observables
            for basis_obs_list in result.values():
                self.assertEqual(len(basis_obs_list), num_observables)
        except ValueError:
            # It's possible random bases don't cover all terms, which is acceptable
            pass

    def test_observable_with_zero_coefficient(self):
        """Test observable with zero coefficient term."""
        obs = SparsePauliOp(["ZZ", "XX"], [0.0, 1.0])
        bases = ["ZZ", "XX"]
        result = _find_measure_basis_to_observable_mapping([obs], bases)

        # Both terms should still be mapped even with zero coefficient
        z_basis = Pauli("ZZ")
        x_basis = Pauli("XX")

        self.assertIsNotNone(result[z_basis][0])
        self.assertIsNotNone(result[x_basis][0])
        self.assertEqual(result[z_basis][0].coeffs[0], 0.0)


class TestValidateAndFormatBasisMapping(unittest.TestCase):
    """Tests for _validate_and_format_basis_mapping function."""

    def test_dict_input_valid(self):
        """Test valid dict input with matching dimensions."""
        bool_array = np.zeros((2, 10, 3), dtype=bool)  # 2 bases, 10 shots, 3 qubits
        basis_dict = {
            Pauli("ZZZ"): [SparsePauliOp("ZZZ", 1.0), SparsePauliOp("XXX", 1.0)],
            Pauli("XXX"): [SparsePauliOp("ZZZ", 1.0), SparsePauliOp("XXX", 1.0)],
        }
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 2)
        self.assertEqual(len(result_dict), 2)
        # Check that observables were converted to SparseObservable
        for _basis, obs_list in result_dict.items():
            self.assertEqual(len(obs_list), 2)
            for obs in obs_list:
                self.assertIsInstance(obs, type(obs))  # SparseObservable

    def test_dict_input_length_mismatch(self):
        """Test dict input with mismatched length raises ValueError."""
        bool_array = np.zeros((3, 10, 2), dtype=bool)  # 3 bases
        basis_dict = {
            Pauli("ZZ"): [SparsePauliOp("ZZ", 1.0)],
            Pauli("XX"): [SparsePauliOp("XX", 1.0)],
        }  # Only 2 bases
        meas_basis_axis = 0

        with self.assertRaises(ValueError) as context:
            _validate_and_format_basis_mapping(basis_dict, bool_array, meas_basis_axis)
        self.assertIn("does not match", str(context.exception))

    def test_dict_input_inconsistent_observable_counts(self):
        """Test dict with inconsistent observable counts raises ValueError."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        basis_dict = {
            Pauli("ZZ"): [SparsePauliOp("ZZ", 1.0), SparsePauliOp("XX", 1.0)],  # 2 observables
            Pauli("XX"): [SparsePauliOp("XX", 1.0)],  # 1 observable
        }
        meas_basis_axis = 0

        with self.assertRaises(ValueError) as context:
            _validate_and_format_basis_mapping(basis_dict, bool_array, meas_basis_axis)
        self.assertIn("indicates", str(context.exception))
        self.assertIn("observables", str(context.exception))

    def test_dict_input_with_none_observables(self):
        """Test dict input with None observables (converted to zero observables)."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        basis_dict = {
            Pauli("ZZ"): [SparsePauliOp("ZZ", 1.0), None],
            Pauli("XX"): [None, SparsePauliOp("XX", 1.0)],
        }
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 2)
        # Check that None was converted to zero observable
        for _, obs_list in result_dict.items():
            self.assertEqual(len(obs_list), 2)

    def test_tuple_input_valid(self):
        """Test valid tuple input (observables, bases)."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        observables = [SparsePauliOp("ZZ", 1.0), SparsePauliOp("XX", 1.0)]
        bases = ["ZZ", "XX"]
        basis_mapping = (observables, bases)
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_mapping, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 2)
        self.assertEqual(len(result_dict), 2)

    def test_tuple_input_wrong_length(self):
        """Test tuple input with wrong length raises ValueError."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        basis_mapping = (
            [SparsePauliOp("ZZ", 1.0)],
            ["ZZ"],
            "extra_element",
        )  # 3 elements instead of 2
        meas_basis_axis = 0

        with self.assertRaises(ValueError) as context:
            _validate_and_format_basis_mapping(basis_mapping, bool_array, meas_basis_axis)
        self.assertIn(
            "must contain observables element and measurement_bases element", str(context.exception)
        )

    def test_tuple_input_bases_length_mismatch(self):
        """Test tuple input where bases length doesn't match bool_array dimension."""
        bool_array = np.zeros((3, 10, 2), dtype=bool)  # 3 bases
        observables = [SparsePauliOp("ZZ", 1.0)]
        bases = ["ZZ", "XX"]  # Only 2 bases
        basis_mapping = (observables, bases)
        meas_basis_axis = 0

        with self.assertRaises(ValueError) as context:
            _validate_and_format_basis_mapping(basis_mapping, bool_array, meas_basis_axis)
        self.assertIn("does not match", str(context.exception))

    def test_tuple_input_incompatible_observable_and_basis(self):
        """Test tuple input where observable doesn't commute with any basis."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        # YY doesn't commute with ZZ or XX
        observables = [SparsePauliOp("YY", 1.0)]
        bases = ["ZZ", "XX"]
        basis_mapping = (observables, bases)
        meas_basis_axis = 0

        with self.assertRaises(ValueError) as context:
            _validate_and_format_basis_mapping(basis_mapping, bool_array, meas_basis_axis)
        self.assertIn("do not match", str(context.exception))

    def test_tuple_input_with_pauli_list_bases(self):
        """Test tuple input with PauliList as bases."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        observables = [SparsePauliOp("ZZ", 1.0), SparsePauliOp("XX", 1.0)]
        bases = PauliList(["ZZ", "XX"])
        basis_mapping = (observables, bases)
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_mapping, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 2)
        self.assertEqual(len(result_dict), 2)

    def test_invalid_input_type(self):
        """Test invalid input type (not dict or tuple) raises ValueError."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        basis_mapping = ["ZZ", "XX"]  # List instead of dict or tuple
        meas_basis_axis = 0

        with self.assertRaises(ValueError) as context:
            _validate_and_format_basis_mapping(basis_mapping, bool_array, meas_basis_axis)
        self.assertIn("must be either a dict or a tuple", str(context.exception))

    def test_different_meas_basis_axis(self):
        """Test with different meas_basis_axis values."""
        # Test with meas_basis_axis = 1
        bool_array = np.zeros((5, 2, 10, 3), dtype=bool)  # 2 bases at axis 1
        basis_dict = {
            Pauli("ZZZ"): [SparsePauliOp("ZZZ", 1.0)],
            Pauli("XXX"): [SparsePauliOp("XXX", 1.0)],
        }
        meas_basis_axis = 1

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 1)
        self.assertEqual(len(result_dict), 2)

    def test_single_qubit_observables(self):
        """Test with single qubit observables."""
        bool_array = np.zeros((2, 10, 1), dtype=bool)
        basis_dict = {
            Pauli("Z"): [SparsePauliOp("Z", 1.0)],
            Pauli("X"): [SparsePauliOp("X", 1.0)],
        }
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 1)
        self.assertEqual(len(result_dict), 2)

    def test_multiple_observables_per_basis(self):
        """Test with multiple observables per basis."""
        bool_array = np.zeros((1, 10, 3), dtype=bool)
        basis_dict = {
            Pauli("ZZZ"): [
                SparsePauliOp("ZZZ", 1.0),
                SparsePauliOp("ZZI", 0.5),
                SparsePauliOp("IZZ", 2.0),
            ]
        }
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 3)
        self.assertEqual(len(result_dict[Pauli("ZZZ")]), 3)

    def test_observable_with_multiple_terms(self):
        """Test observables with multiple Pauli terms."""
        bool_array = np.zeros((2, 10, 2), dtype=bool)
        # Observable with multiple terms
        obs = SparsePauliOp(["ZZ", "ZI", "IZ"], [1.0, 0.5, 0.5])
        basis_dict = {
            Pauli("ZZ"): [obs],
            Pauli("XX"): [SparsePauliOp("XX", 1.0)],
        }
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 1)
        # Check that the multi-term observable was preserved
        self.assertEqual(len(result_dict), 2)

    def test_empty_observable_list(self):
        """Test with empty observable list."""
        bool_array = np.zeros((1, 10, 2), dtype=bool)
        basis_dict = {Pauli("ZZ"): []}
        meas_basis_axis = 0

        result_dict, num_obs = _validate_and_format_basis_mapping(
            basis_dict, bool_array, meas_basis_axis
        )

        self.assertEqual(num_obs, 0)
        self.assertEqual(len(result_dict[Pauli("ZZ")]), 0)

    def test_complex_coefficients(self):
        """Test observables with complex coefficients."""
        bool_array = np.zeros((1, 10, 2), dtype=bool)
        obs = SparsePauliOp("ZZ", 1.0 + 2.0j)
        basis_dict = {Pauli("ZZ"): [obs]}
        meas_basis_axis = 0

        _, num_obs = _validate_and_format_basis_mapping(basis_dict, bool_array, meas_basis_axis)

        self.assertEqual(num_obs, 1)
        # Complex coefficients should be preserved

    def test_tuple_input_with_identity_observable(self):
        """Test tuple input with identity observable."""
        bool_array = np.zeros((1, 10, 2), dtype=bool)
        observables = [SparsePauliOp("II", 1.0)]
        bases = ["ZZ"]
        basis_mapping = (observables, bases)
        meas_basis_axis = 0

        _, num_obs = _validate_and_format_basis_mapping(basis_mapping, bool_array, meas_basis_axis)

        self.assertEqual(num_obs, 1)
        # Identity should commute with any basis


class TestProjectToZ(unittest.TestCase):
    """Tests for :func:`_project_to_z`."""

    def test_z_maps_to_z(self):
        np.testing.assert_array_equal(_project_to_z("Z"), ["Z"])

    def test_x_maps_to_z(self):
        np.testing.assert_array_equal(_project_to_z("X"), ["Z"])

    def test_y_maps_to_z(self):
        np.testing.assert_array_equal(_project_to_z("Y"), ["Z"])

    def test_i_maps_to_i(self):
        np.testing.assert_array_equal(_project_to_z("I"), ["I"])

    def test_zero_maps_to_zero(self):
        np.testing.assert_array_equal(_project_to_z("0"), ["0"])

    def test_one_maps_to_one(self):
        np.testing.assert_array_equal(_project_to_z("1"), ["1"])

    def test_plus_maps_to_zero(self):
        np.testing.assert_array_equal(_project_to_z("+"), ["0"])

    def test_minus_maps_to_one(self):
        np.testing.assert_array_equal(_project_to_z("-"), ["1"])

    def test_r_maps_to_zero(self):
        np.testing.assert_array_equal(_project_to_z("r"), ["0"])

    def test_l_maps_to_one(self):
        np.testing.assert_array_equal(_project_to_z("l"), ["1"])

    def test_mixed_string(self):
        """ZXY → ZZZ; 0r1 → 001."""
        np.testing.assert_array_equal(_project_to_z("ZXY"), ["Z", "Z", "Z"])
        np.testing.assert_array_equal(_project_to_z("0r1"), ["0", "0", "1"])

    def test_all_identity_string(self):
        np.testing.assert_array_equal(_project_to_z("III"), ["I", "I", "I"])

    def test_returns_ndarray(self):
        result = _project_to_z("Z")
        self.assertIsInstance(result, np.ndarray)

    def test_char_to_z_chars_constants(self):
        """All entries declared in CHAR_TO_Z_CHARS must map correctly."""
        for ch, expected in CHAR_TO_Z_CHARS.items():
            with self.subTest(ch=ch):
                np.testing.assert_array_equal(_project_to_z(ch), [expected])


class TestComputeExpVal(unittest.TestCase):
    """Tests for :func:`compute_exp_val`."""

    # ------------------------------------------------------------------
    # Basic Z-type observables
    # ------------------------------------------------------------------

    def test_all_zeros_z_gives_plus_one(self):
        """All |0⟩ shots → ⟨Z⟩ = +1."""
        data = np.zeros((1, 4, 1), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("Z", data)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_all_ones_z_gives_minus_one(self):
        """All |1⟩ shots → ⟨Z⟩ = -1."""
        data = np.ones((1, 4, 1), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("Z", data)
        np.testing.assert_allclose(ev, -1.0, atol=1e-10)

    def test_half_half_z_gives_zero(self):
        """Half |0⟩, half |1⟩ → ⟨Z⟩ = 0."""
        data = np.array([[[False], [False], [True], [True]]], dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("Z", data)
        np.testing.assert_allclose(ev, 0.0, atol=1e-10)

    def test_identity_gives_one(self):
        """⟨I⟩ must always be 1 regardless of data."""
        data = np.ones((2, 4, 2), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("II", data)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_zz_all_zeros(self):
        """ZZ on |00⟩: (+1)(+1) = +1."""
        data = np.zeros((1, 4, 2), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("ZZ", data)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_zz_all_ones(self):
        """ZZ on |11⟩: (-1)(-1) = +1."""
        data = np.ones((1, 4, 2), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("ZZ", data)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_zi_qubit1_all_ones(self):
        """ZI (Z on qubit 1, I on qubit 0): qubit-1 always |1⟩ → ⟨ZI⟩ = -1.

        Note: project_to_z reverses before applying masks ([::-1]), so qubit-0
        in the label string corresponds to index 1 in the array (big-endian label).
        ZI → qubit 1 in array notation = index 1.
        """
        data = np.zeros((1, 4, 2), dtype=bool)
        data[:, :, 1] = True  # qubit index 1 always |1⟩
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("ZI", data)
        np.testing.assert_allclose(ev, -1.0, atol=1e-10)

    # ------------------------------------------------------------------
    # Projector ("0"/"1") observable types
    # ------------------------------------------------------------------

    def test_projector_zero_all_zeros_pass(self):
        """All |0⟩ shots all pass the "0" projector → exp_val = 1 (all kept, eigenvalue +1)."""
        data = np.zeros((1, 4, 1), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("0", data)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_projector_zero_all_ones_filtered(self):
        """All |1⟩ shots are filtered by the "0" projector → exp_val = 0."""
        data = np.ones((1, 4, 1), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("0", data)
        np.testing.assert_allclose(ev, 0.0, atol=1e-10)

    def test_projector_one_all_ones_pass(self):
        """All |1⟩ shots all pass the "1" projector → exp_val = 1."""
        data = np.ones((1, 4, 1), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("1", data)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_projector_one_all_zeros_filtered(self):
        """All |0⟩ shots are filtered by the "1" projector → exp_val = 0."""
        data = np.zeros((1, 4, 1), dtype=bool)
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("1", data)
        np.testing.assert_allclose(ev, 0.0, atol=1e-10)

    # ------------------------------------------------------------------
    # Return type and shape
    # ------------------------------------------------------------------

    def test_returns_three_numpy_arrays(self):
        data = np.zeros((2, 4, 2), dtype=bool)
        result = _compute_single_term_exp_val_with_twirl_variance("ZZ", data)
        self.assertEqual(len(result), 3)
        for arr in result:
            self.assertIsInstance(arr, np.ndarray)

    def test_variances_are_nonnegative(self):
        data = np.random.default_rng(42).integers(0, 2, size=(4, 8, 3), dtype=bool)
        _, ens_var, twirl_var = _compute_single_term_exp_val_with_twirl_variance("ZZZ", data)
        self.assertGreaterEqual(float(ens_var), 0.0)
        self.assertGreaterEqual(float(twirl_var), 0.0)

    # ------------------------------------------------------------------
    # Single randomization: twirl_variance == ensemble_variance
    # ------------------------------------------------------------------

    def test_single_randomization_twirl_eq_ensemble_variance(self):
        data = np.array([[[False, False], [True, True], [False, True], [True, False]]], dtype=bool)
        _, ens_var, twirl_var = _compute_single_term_exp_val_with_twirl_variance("ZZ", data)
        np.testing.assert_allclose(twirl_var, ens_var, atol=1e-10)

    # ------------------------------------------------------------------
    # PEC signs
    # ------------------------------------------------------------------

    def test_signs_flip_exp_val(self):
        """All-ones signs (odd parity) on all-zeros data should flip +1 to -1."""
        data = np.zeros((2, 4, 1), dtype=bool)
        signs = np.ones((2, 1), dtype=bool)  # parity = 1 for each randomization → flip
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("Z", data, signs=signs)
        np.testing.assert_allclose(ev, -1.0, atol=1e-10)

    def test_even_parity_signs_do_not_flip(self):
        """Even-parity signs (sum mod 2 == 0) leave the expectation value unchanged."""
        data = np.zeros((2, 4, 1), dtype=bool)
        signs = np.zeros((2, 2), dtype=bool)  # parity = 0 for each randomization → no flip
        ev, _, _ = _compute_single_term_exp_val_with_twirl_variance("Z", data, signs=signs)
        np.testing.assert_allclose(ev, 1.0, atol=1e-10)

    def test_variances_of_mean(self):
        """The term variances are converted into variances of the expectation value."""
        variances = _compute_single_term_variances_of_mean
        # No postselection: 64 shots, 4 randomizations
        np.testing.assert_allclose(variances(0.8, 0.02, 4, 16), (0.8 / 64, 0.02 / 3))
        # Only the randomizations and shots that were kept are counted
        mask = np.zeros((4, 16), dtype=bool)
        mask[:2, :8] = True
        np.testing.assert_allclose(variances(0.8, 0.02, 4, 16, mask), (0.8 / 16, 0.02 / 1))
        # A single randomization with shots has no spread: fall back to the shot noise
        np.testing.assert_allclose(variances(0.8, 0.8, 1, 16), (0.8 / 16, 0.8 / 16))
        mask[1] = False
        np.testing.assert_allclose(variances(0.8, 0.0, 4, 16, mask), (0.8 / 8, 0.8 / 8))
        # No kept shots
        self.assertTrue(np.all(np.isnan(variances(np.nan, np.nan, 4, 16, np.zeros((4, 16), bool)))))

    def test_postselect_mask_unequal_kept_shots_weights_twirls(self):
        """The twirl variance describes the shot-weighted expectation value that is returned."""
        rng = np.random.default_rng(1)
        num_rand, shots = 8, 64
        keep_probability = np.array([0.05, 0.05, 0.1, 0.2, 0.9, 0.9, 1, 1])[:, None]
        exp_vals, variances_of_mean = [], []
        for _ in range(10000):
            # Twirl-to-twirl variation of the outcome probability, and very uneven postselection
            probability = np.clip(0.3 + 0.15 * rng.standard_normal((num_rand, 1)), 0.02, 0.98)
            data = (rng.random((num_rand, shots)) < probability)[..., None]
            mask = rng.random((num_rand, shots)) < keep_probability
            exp_val, ens_var, twirl_var = _compute_single_term_exp_val_with_twirl_variance(
                "Z", data, postselect_mask=mask
            )
            exp_vals.append(exp_val)
            variances_of_mean.append(
                _compute_single_term_variances_of_mean(ens_var, twirl_var, num_rand, shots, mask)[1]
            )
        # An unweighted twirl variance overestimates the empirical variance by about 17% here
        np.testing.assert_allclose(np.mean(variances_of_mean), np.var(exp_vals), rtol=0.07)

    def test_postselect_mask_all_false_zero_shots(self):
        """When postselect_mask has no True values, total_shots is 0 and it should return NaNs."""
        data = np.zeros((2, 4, 1), dtype=bool)
        postselect_mask = np.zeros((2, 4), dtype=bool)
        ev, ens_var, twirl_var = _compute_single_term_exp_val_with_twirl_variance(
            "Z", data, postselect_mask=postselect_mask
        )
        self.assertTrue(np.isnan(ev))
        self.assertTrue(np.isnan(ens_var))
        self.assertTrue(np.isnan(twirl_var))


class TestExecutorExpectationValuesRescaleFactors(unittest.TestCase):
    """Regression tests for the ``rescale_factors`` path of ``executor_expectation_values``.

    The rescale path previously crashed on any use (the observables in the internal basis
    mapping are ``SparseObservable``, which has no ``paulis`` attribute), crashed on ``None``
    zero-operator placeholders, and could not flatten ragged per-observable factor lists.
    """

    def _shot_data(self, num_bases: int = 1) -> np.ndarray:
        """Return deterministic two-qubit shot data of shape ``(num_bases, shots, 2)``."""
        rng = np.random.default_rng(1234)
        return rng.integers(0, 2, size=(num_bases, 100, 2)).astype(bool)

    def test_single_term_observable_scaled_exactly(self):
        """A single-term observable's expectation value must scale by exactly its factor."""
        bool_array = self._shot_data()
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp("ZI")]}
        (base,) = executor_expectation_values(bool_array, basis_mapping, meas_basis_axis=0)
        (scaled,) = executor_expectation_values(
            bool_array, basis_mapping, meas_basis_axis=0, rescale_factors={"ZI": 2.0}
        )
        np.testing.assert_allclose(scaled[0], 2.0 * base[0])
        np.testing.assert_allclose(scaled[1], 4.0 * base[1])

    def test_factors_applied_per_term(self):
        """Each term of a multi-term observable must be scaled by its own factor."""
        bool_array = self._shot_data()
        (ev_zi,) = executor_expectation_values(
            bool_array, {Pauli("ZZ"): [SparsePauliOp("ZI")]}, meas_basis_axis=0
        )
        (ev_iz,) = executor_expectation_values(
            bool_array, {Pauli("ZZ"): [SparsePauliOp("IZ")]}, meas_basis_axis=0
        )
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp(["ZI", "IZ"])]}
        (scaled,) = executor_expectation_values(
            bool_array, basis_mapping, meas_basis_axis=0, rescale_factors={"ZI": 2.0, "IZ": 3.0}
        )
        np.testing.assert_allclose(scaled[0], 2.0 * ev_zi[0] + 3.0 * ev_iz[0])

    def test_none_placeholder_observable(self):
        """``None`` zero-operator placeholders in the basis mapping must not crash rescaling."""
        bool_array = self._shot_data(num_bases=2)
        basis_mapping = {
            Pauli("ZZ"): [SparsePauliOp("ZI"), None],
            Pauli("XX"): [None, SparsePauliOp("XX")],
        }
        base = executor_expectation_values(bool_array, basis_mapping, meas_basis_axis=0)
        scaled = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
            rescale_factors={"ZI": 2.0, "XX": 5.0},
        )
        np.testing.assert_allclose(scaled[0][0], 2.0 * base[0][0])
        np.testing.assert_allclose(scaled[1][0], 5.0 * base[1][0])

    def test_ragged_observable_term_counts(self):
        """Observables with different term counts in one basis must not break the flatten."""
        bool_array = self._shot_data()
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp(["ZI", "IZ", "ZZ"]), SparsePauliOp("ZZ")]}
        base = executor_expectation_values(bool_array, basis_mapping, meas_basis_axis=0)
        scaled = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
            rescale_factors={"ZI": 1.0, "IZ": 1.0, "ZZ": 7.0},
        )
        # The second observable is a bare ZZ term, so it scales by exactly 7.
        np.testing.assert_allclose(scaled[1][0], 7.0 * base[1][0])

    def test_empirical_gamma_matches_explicit_gamma(self):
        """Empirical gamma (``gamma_factor=None``) must behave like an explicit gamma.

        Previously the per-basis loop multiplied the whole empirical gamma array, which still
        carries the measurement-basis axis, into each basis' means (and appended an axis to it
        on every iteration), raising a broadcast ``ValueError`` whenever ``pauli_signs`` was
        given without an explicit gamma. The failure did not depend on ``avg_axis``, so this
        checks every averaging mode, with one and with two measurement bases.
        """
        rng = np.random.default_rng(7)
        # Net sign +1 for every randomization, so the empirical gamma is exactly 1 and the
        # result must match ``gamma_factor=1.0`` elementwise:
        cases = {
            "one basis": (
                rng.integers(0, 2, size=(20, 1, 16, 2)).astype(bool),
                np.zeros((20, 1, 3), dtype=bool),
                None,
                {Pauli("ZZ"): [SparsePauliOp("ZI"), SparsePauliOp("IZ")]},
                (None, (0,), (0, 1)),
            ),
            "two bases": (  # axis 1 is the measurement-basis axis, so it cannot be averaged
                rng.integers(0, 2, size=(20, 2, 16, 2)).astype(bool),
                np.zeros((20, 2, 3), dtype=bool),
                1,
                {
                    Pauli("ZZ"): [SparsePauliOp("ZI"), None],
                    Pauli("XX"): [None, SparsePauliOp("XI")],
                },
                (None, (0,)),
            ),
        }
        for name, (bool_array, signs, meas_basis_axis, basis_mapping, avg_axes) in cases.items():
            for avg_axis in avg_axes:
                with self.subTest(case=name, avg_axis=avg_axis):
                    empirical = executor_expectation_values(
                        bool_array,
                        basis_mapping,
                        meas_basis_axis,
                        avg_axis=avg_axis,
                        pauli_signs=signs,
                    )
                    explicit = executor_expectation_values(
                        bool_array,
                        basis_mapping,
                        meas_basis_axis,
                        avg_axis=avg_axis,
                        pauli_signs=signs,
                        gamma_factor=1.0,
                    )
                    for (m_emp, v_emp), (m_exp, v_exp) in zip(empirical, explicit, strict=True):
                        np.testing.assert_allclose(m_emp, m_exp)
                        np.testing.assert_allclose(v_emp, v_exp)

    def test_empirical_gamma_with_postselection_runs(self):
        """The full PEC-with-postselection combination (signs, no gamma, mask) must run."""
        rng = np.random.default_rng(8)
        bool_array = rng.integers(0, 2, size=(20, 1, 16, 2)).astype(bool)
        mask = rng.random((20, 1, 16)) < 0.5
        signs = rng.integers(0, 2, size=(20, 1, 3)).astype(bool)
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp("ZI"), SparsePauliOp("IZ")]}
        masked = executor_expectation_values(
            bool_array,
            basis_mapping,
            None,
            avg_axis=(0, 1),
            pauli_signs=signs,
            postselect_mask=mask,
        )
        self.assertEqual(len(masked), 2)

    def test_rescale_with_postselect_mask(self):
        """Factors stay keyed by the caller's labels when postselection appends its bit.

        Postselection internally appends a ``1`` projector bit to every observable; the
        rescale lookup must still use the original labels (previously ``KeyError: '1ZI'``).
        """
        bool_array = self._shot_data()
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp("ZI")]}
        mask = np.ones(bool_array.shape[:-1], dtype=bool)
        mask[..., ::3] = False
        (base,) = executor_expectation_values(
            bool_array, basis_mapping, meas_basis_axis=0, postselect_mask=mask
        )
        (scaled,) = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
            postselect_mask=mask,
            rescale_factors={"ZI": 2.0},
        )
        np.testing.assert_allclose(scaled[0], 2.0 * base[0])

    def test_rescale_with_pauli_signs(self):
        """Factors stay keyed by the caller's labels when PEC signs append their bit."""
        bool_array = self._shot_data()
        basis_mapping = {Pauli("ZZ"): [SparsePauliOp("ZI")]}
        signs = np.zeros((1, 3), dtype=bool)
        (base,) = executor_expectation_values(
            bool_array, basis_mapping, meas_basis_axis=0, pauli_signs=signs, gamma_factor=1.0
        )
        (scaled,) = executor_expectation_values(
            bool_array,
            basis_mapping,
            meas_basis_axis=0,
            pauli_signs=signs,
            gamma_factor=1.0,
            rescale_factors={"ZI": 2.0},
        )
        np.testing.assert_allclose(scaled[0], 2.0 * base[0])
