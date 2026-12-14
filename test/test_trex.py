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

"""Tests for the ``TREX`` class."""

from __future__ import annotations

import unittest
import warnings
from unittest.mock import MagicMock, patch

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.quantum_info import Pauli, PauliLindbladMap, QubitSparsePauli, SparsePauliOp
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import Executor
from qiskit_mitigation import MitigationTask, find_combined_unique_layers
from qiskit_mitigation.trex import TREX
from samplomatic import build
from samplomatic.quantum_program import QuantumProgram, QuantumProgramResult, SamplexItem
from samplomatic.transpiler import generate_boxing_pass_manager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _measured_qubits(circuit: QuantumCircuit) -> list[int]:
    """Return the sorted indices of the qubits that ``circuit`` measures."""
    return sorted(
        {
            circuit.find_bit(instr.qubits[0]).index
            for instr in circuit.data
            if instr.operation.name.startswith("measure")
        }
    )


def _calibration_item(
    num_qubits: int, num_randomizations: int, meas_qubits: list[int] | None = None
) -> SamplexItem:
    """Build the calibration item of a boxed calibration circuit, as ``TREX.prepare`` does."""
    boxed_circuit = TREX()._prepare_calibration_circuit(num_qubits, meas_qubits=meas_qubits)
    template, samplex = build(boxed_circuit)
    return SamplexItem(circuit=template, samplex=samplex, shape=(num_randomizations,))


def _simple_circuit(num_qubits: int = 2) -> QuantumCircuit:
    """Return a simple non-parametric circuit."""
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def _fake_trex_item_result(
    num_randomizations: int,
    shots: int,
    num_qubits: int,
    cal_data: np.ndarray | None = None,
    flips: np.ndarray | None = None,
) -> dict:
    """Return a minimal TREX calibration item-result dict.

    Shape of calibration data: (randomizations, shots, num_qubits).
    """
    if cal_data is None:
        cal_data = np.zeros((num_randomizations, shots, num_qubits), dtype=bool)
    if flips is None:
        flips = np.zeros((num_randomizations, shots, num_qubits), dtype=bool)
    return {
        "_meas": cal_data,
        "measurement_flips._meas": flips,
    }


def _mock_mitigation_task(num_qubits: int = 2, meas_qubits: list[int] | None = None) -> MagicMock:
    """Return a MagicMock that looks like a MitigationTask with a circuit."""
    task = MagicMock()
    task.circuit = _simple_circuit(num_qubits)
    task.meas_qubits = meas_qubits
    return task


# ---------------------------------------------------------------------------
# TREX.__init__
# ---------------------------------------------------------------------------


class TestTREXInit(unittest.TestCase):
    """Tests for :meth:`TREX.__init__`."""

    def test_tasks_is_empty_list(self):
        """``tasks`` must be an empty list immediately after construction."""
        trex = TREX()
        self.assertEqual(trex.tasks, [])

    def test_noise_model_is_none(self):
        """``noise_model`` must be None immediately after construction."""
        trex = TREX()
        self.assertIsNone(trex.noise_model)

    def test_program_item_index_is_none(self):
        """``program_item_index`` must be None immediately after construction."""
        trex = TREX()
        self.assertIsNone(trex._program_item_index)
        self.assertIsNone(trex.program_item_index)


# ---------------------------------------------------------------------------
# TREX._edit_boxing_options
# ---------------------------------------------------------------------------


class TestEditBoxingOptions(unittest.TestCase):
    """Tests for :meth:`TREX._edit_boxing_options`."""

    def setUp(self):
        self.trex = TREX()

    def test_pass_manager_is_returned_unchanged(self):
        """A ``PassManager`` is returned as is, since it replaces the boxing options."""
        pass_manager = generate_boxing_pass_manager(enable_measures=True)
        result = self.trex._edit_boxing_options(pass_manager.run)
        self.assertEqual(result, pass_manager.run)

    def test_none_options_returns_defaults(self):
        """``None`` boxing_options must return default TREX options."""
        result = self.trex._edit_boxing_options(None)
        self.assertEqual(result, {"enable_measures": True, "measure_annotations": "all"})

    def test_missing_enable_measures_is_injected(self):
        """When ``enable_measures`` is absent, it is injected as ``True``."""
        options = {"some_key": "some_value"}
        result = self.trex._edit_boxing_options(options)
        self.assertTrue(result["enable_measures"])

    def test_missing_enable_measures_sets_measure_annotations_to_all(self):
        """When ``enable_measures`` is absent, ``measure_annotations`` is set to ``'all'``."""
        options = {}
        result = self.trex._edit_boxing_options(options)
        self.assertEqual(result["measure_annotations"], "all")

    def test_raises_when_enable_measures_is_false(self):
        """A ``False`` value for ``enable_measures`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.trex._edit_boxing_options({"enable_measures": False})

    def test_measure_annotations_overridden_to_all(self):
        """Any non-``'all'`` value for ``measure_annotations`` is replaced with ``'all'``."""
        options = {"enable_measures": True, "measure_annotations": "change_basis"}
        result = self.trex._edit_boxing_options(options)
        self.assertEqual(result["measure_annotations"], "all")

    def test_valid_options_returned_unchanged(self):
        """Options already containing the correct values are returned as-is."""
        options = {"enable_measures": True, "measure_annotations": "all"}
        result = self.trex._edit_boxing_options(options)
        self.assertTrue(result["enable_measures"])
        self.assertEqual(result["measure_annotations"], "all")


# ---------------------------------------------------------------------------
# TREX.has_calibration_result
# ---------------------------------------------------------------------------


class TestHasCalibrationResult(unittest.TestCase):
    """Tests for :meth:`TREX.has_calibration_result`."""

    def test_false_before_prepare(self):
        """Must return ``False`` when ``_program_item_index`` is ``None``."""
        trex = TREX()
        self.assertFalse(trex.has_calibration_result())

    def test_true_after_index_is_set(self):
        """Must return ``True`` when ``_program_item_index`` is set to any integer."""
        trex = TREX()
        trex._program_item_index = 0
        self.assertTrue(trex.has_calibration_result())

    def test_true_for_nonzero_index(self):
        """Must return ``True`` for index > 0."""
        trex = TREX()
        trex._program_item_index = 5
        self.assertTrue(trex.has_calibration_result())


# ---------------------------------------------------------------------------
# TREX._prepare_calibration_circuit  (instance method)
# ---------------------------------------------------------------------------


class TestPrepareCalibrationCircuit(unittest.TestCase):
    """Tests for :meth:`TREX._prepare_calibration_circuit`."""

    def test_returns_samplex_item(self):
        """Must return a ``SamplexItem``."""
        result = _calibration_item(2, num_randomizations=10)
        self.assertIsInstance(result, SamplexItem)

    def test_samplex_item_has_correct_shape(self):
        """The ``SamplexItem`` shape must equal ``(num_randomizations,)``."""
        num_randomizations = 7
        item = _calibration_item(2, num_randomizations=num_randomizations)
        self.assertEqual(item.shape, (num_randomizations,))

    def test_calibration_circuit_is_quantum_circuit(self):
        """The ``SamplexItem.circuit`` must be a ``QuantumCircuit``."""
        item = _calibration_item(2, num_randomizations=5)
        self.assertIsInstance(item.circuit, QuantumCircuit)

    def test_calibration_circuit_has_meas_register(self):
        """The calibration circuit must include a classical register named ``'_meas'``."""
        item = _calibration_item(2, num_randomizations=5)
        reg_names = [r.name for r in item.circuit.cregs]
        self.assertIn("_meas", reg_names)

    def test_num_qubits_is_the_given_number(self):
        """The calibration circuit and its ``_meas`` register span exactly the given qubits."""
        item = _calibration_item(4, num_randomizations=5)
        self.assertEqual(item.circuit.num_qubits, 4)
        (meas_reg,) = [r for r in item.circuit.cregs if r.name == "_meas"]
        self.assertEqual(meas_reg.size, 4)

    def test_single_qubit_circuit(self):
        """A single qubit must produce a valid 1-qubit calibration circuit."""
        item = _calibration_item(1, num_randomizations=3)
        self.assertIsInstance(item, SamplexItem)
        self.assertEqual(item.circuit.num_qubits, 1)

    def test_all_qubits_are_measured_without_meas_qubits(self):
        """Without ``meas_qubits`` every qubit of the calibration circuit is measured."""
        item = _calibration_item(4, num_randomizations=5)
        self.assertEqual(_measured_qubits(item.circuit), [0, 1, 2, 3])

    def test_only_meas_qubits_are_measured(self):
        """Only the given qubits are measured, each into the bit of its own index."""
        item = _calibration_item(6, num_randomizations=5, meas_qubits=[0, 3, 5])
        self.assertEqual(item.circuit.num_qubits, 6)
        self.assertEqual(item.circuit.cregs[0].size, 6)
        self.assertEqual(_measured_qubits(item.circuit), [0, 3, 5])
        measures = [
            instr for instr in item.circuit.data if instr.operation.name.startswith("measure")
        ]
        for instr in measures:
            self.assertEqual(
                item.circuit.find_bit(instr.qubits[0]).index,
                item.circuit.find_bit(instr.clbits[0]).index,
            )

    def test_unmeasured_columns_of_the_sampled_flips_are_zero(self):
        """Measurement flips are only drawn for the measured calibration columns."""
        item = _calibration_item(6, num_randomizations=200, meas_qubits=[0, 3, 5])
        flips = np.asarray(
            item.samplex.sample({}, num_randomizations=200)["measurement_flips._meas"]
        )
        mean = flips.mean(axis=tuple(range(flips.ndim - 1)))
        np.testing.assert_array_equal(mean[[1, 2, 4]], 0)
        self.assertTrue(np.all(mean[[0, 3, 5]] > 0))


# ---------------------------------------------------------------------------
# TREX.prepare
# ---------------------------------------------------------------------------


class TestPrepare(unittest.TestCase):
    """Tests for :meth:`TREX.prepare`."""

    def test_raises_when_no_tasks(self):
        """``prepare`` must raise ``ValueError`` when no tasks have been registered."""
        trex = TREX()
        mock_qp = MagicMock()
        mock_qp.items = []
        with self.assertRaises(ValueError):
            trex.prepare(num_randomizations=10, quantum_program=mock_qp)

    def test_appends_calibration_item_to_quantum_program(self):
        """``prepare`` must append exactly one calibration item to ``quantum_program.items``."""
        trex = TREX()
        task = _mock_mitigation_task()
        trex.tasks.append(task)
        mock_qp = MagicMock()
        mock_qp.items = []
        trex.prepare(num_randomizations=5, quantum_program=mock_qp)
        self.assertEqual(len(mock_qp.items), 1)

    def test_program_item_index_is_set(self):
        """``_program_item_index`` must be set after ``prepare`` is called."""
        trex = TREX()
        task = _mock_mitigation_task()
        trex.tasks.append(task)
        mock_qp = MagicMock()
        mock_qp.items = []
        trex.prepare(num_randomizations=5, quantum_program=mock_qp)
        self.assertIsNotNone(trex._program_item_index)

    def test_program_item_index_equals_original_list_length(self):
        """``_program_item_index`` must equal the length of ``quantum_program.items`` before the call."""
        trex = TREX()
        task = _mock_mitigation_task()
        trex.tasks.append(task)
        mock_qp = MagicMock()
        mock_qp.items = [MagicMock(), MagicMock()]  # two existing items
        trex.prepare(num_randomizations=5, quantum_program=mock_qp)
        self.assertEqual(trex._program_item_index, 2)

    def test_has_calibration_result_true_after_prepare(self):
        """``has_calibration_result`` must return ``True`` after ``prepare``."""
        trex = TREX()
        task = _mock_mitigation_task()
        trex.tasks.append(task)
        mock_qp = MagicMock()
        mock_qp.items = []
        trex.prepare(num_randomizations=5, quantum_program=mock_qp)
        self.assertTrue(trex.has_calibration_result())

    def test_returns_the_given_quantum_program(self):
        """``prepare`` must return the ``quantum_program`` instance it was given.

        Regression test: it used to return the ``QuantumProgram`` class object.
        """
        trex = TREX()
        task = _mock_mitigation_task()
        trex.tasks.append(task)
        mock_qp = MagicMock()
        mock_qp.items = []
        returned = trex.prepare(num_randomizations=5, quantum_program=mock_qp)
        self.assertIs(returned, mock_qp)


# ---------------------------------------------------------------------------
# TREX.compute_noise_model
# ---------------------------------------------------------------------------


class TestComputeNoiseModel(unittest.TestCase):
    """Tests for :meth:`TREX.compute_noise_model`."""

    def setUp(self):
        self.trex = TREX()
        self.trex._program_item_index = 0

    def test_raises_when_meas_key_missing(self):
        """Must raise ``ValueError`` when ``'_meas'`` key is absent from results."""
        mock_results = MagicMock()
        mock_results.__getitem__ = MagicMock(return_value={"wrong_key": np.zeros((1, 4, 2))})
        with self.assertRaises(ValueError):
            self.trex.compute_noise_model(mock_results)

    def test_returns_pauli_lindblad_map(self):
        """Must return a ``PauliLindbladMap``."""
        cal_data = np.zeros((2, 4, 2), dtype=bool)
        flips = np.zeros((2, 4, 2), dtype=bool)
        mock_results = MagicMock()
        mock_results.__getitem__ = MagicMock(
            return_value=_fake_trex_item_result(2, 4, 2, cal_data, flips)
        )
        result = self.trex.compute_noise_model(mock_results)
        self.assertIsInstance(result, PauliLindbladMap)

    def test_noise_model_stored_on_instance(self):
        """The returned ``PauliLindbladMap`` must also be stored as ``self.noise_model``."""
        cal_data = np.zeros((2, 4, 2), dtype=bool)
        flips = np.zeros((2, 4, 2), dtype=bool)
        mock_results = MagicMock()
        mock_results.__getitem__ = MagicMock(
            return_value=_fake_trex_item_result(2, 4, 2, cal_data, flips)
        )
        noise_model = self.trex.compute_noise_model(mock_results)
        self.assertIs(self.trex.noise_model, noise_model)

    def test_all_zeros_gives_zero_flip_rate(self):
        """All-zero calibration data with zero flips → zero flip rates for all qubits."""
        num_qubits = 2
        cal_data = np.zeros((4, 8, num_qubits), dtype=bool)
        flips = np.zeros((4, 8, num_qubits), dtype=bool)
        mock_results = MagicMock()
        mock_results.__getitem__ = MagicMock(
            return_value=_fake_trex_item_result(4, 8, num_qubits, cal_data, flips)
        )
        noise_model = self.trex.compute_noise_model(mock_results)
        self.assertIsInstance(noise_model, PauliLindbladMap)
        self.assertEqual(noise_model.num_qubits, num_qubits)

    def test_rate_is_the_lindblad_rate_of_the_flip_probability(self):
        """A flip probability ``p`` must be stored as the rate ``-ln(1 - 2p) / 2``."""
        meas = np.zeros((4, 8, 2), dtype=bool)
        meas[:, :2, 0] = True  # p = 0.25
        meas[:, :1, 1] = True  # p = 0.125
        results = QuantumProgramResult(
            [{"_meas": meas, "measurement_flips._meas": np.zeros_like(meas)}]
        )
        noise_model = self.trex.compute_noise_model(results)
        rates = {tuple(indices): rate for _, indices, rate in noise_model.to_sparse_list()}
        self.assertAlmostEqual(rates[(0,)], -0.5 * np.log(1 - 2 * 0.25))
        self.assertAlmostEqual(rates[(1,)], -0.5 * np.log(1 - 2 * 0.125))

    def test_measurement_flips_are_applied_to_the_flip_probability(self):
        """The flip probability is computed after XOR-ing the measurement flips."""
        meas = np.zeros((1, 8, 1), dtype=bool)
        meas[:, :2, 0] = True
        flips = np.zeros_like(meas)
        flips[:, :4, 0] = True  # after XOR, shots 2 and 3 are flipped: p = 0.25
        results = QuantumProgramResult([{"_meas": meas, "measurement_flips._meas": flips}])
        noise_model = self.trex.compute_noise_model(results)
        ((_, _, rate),) = noise_model.to_sparse_list()
        self.assertAlmostEqual(rate, -0.5 * np.log(1 - 2 * 0.25))

    def test_flip_probability_of_one_half_or_more_raises(self):
        """A qubit that is flipped in half of the shots or more cannot be mitigated."""
        for ones in (4, 6):
            with self.subTest(ones=ones):
                meas = np.zeros((1, 8, 1), dtype=bool)
                meas[:, :ones, 0] = True
                results = QuantumProgramResult(
                    [{"_meas": meas, "measurement_flips._meas": np.zeros_like(meas)}]
                )
                with self.assertRaisesRegex(ValueError, "qubit 0.*cannot be mitigated"):
                    self.trex.compute_noise_model(results)

    def test_version_0_1_does_not_validate_the_flip_probability(self):
        """Results of version 0.1 with a flip probability of 0.5 or more must still be loaded."""
        meas = np.zeros((1, 8, 2), dtype=bool)
        meas[:, :4, 0] = True  # p = 0.5: infinite rate
        meas[:, :6, 1] = True  # p = 0.75: NaN rate
        results = QuantumProgramResult(
            [{"_meas": meas, "measurement_flips._meas": np.zeros_like(meas)}]
        )
        self.trex.VERSION = "0.1"
        with np.errstate(all="ignore"):
            noise_model = self.trex.compute_noise_model(results)
        rates = noise_model.rates
        self.assertTrue(np.isposinf(rates[0]))
        self.assertTrue(np.isnan(rates[1]))

    def test_version_0_1_matches_version_0_2_below_one_half(self):
        """Both versions learn the same noise model when every flip probability is below 0.5."""
        meas = np.zeros((2, 8, 2), dtype=bool)
        meas[:, :2, 0] = True
        meas[:, :3, 1] = True
        results = QuantumProgramResult(
            [{"_meas": meas, "measurement_flips._meas": np.zeros_like(meas)}]
        )
        self.trex.VERSION = "0.1"
        old = self.trex.compute_noise_model(results)
        self.trex.VERSION = "0.2"
        new = self.trex.compute_noise_model(results)
        self.assertEqual(old, new)

    def test_deprecated_trex_cal_register_emits_warning_and_returns_noise_model(self):
        """When ``'_trex_cal'`` is present, a ``DeprecationWarning`` must be emitted and
        the noise model must still be computed correctly from ``'_trex_cal'`` data."""
        num_qubits = 2
        cal_data = np.zeros((2, 4, num_qubits), dtype=bool)
        flips = np.zeros((2, 4, num_qubits), dtype=bool)
        item_result = {
            "_trex_cal": cal_data,
            "measurement_flips._trex_cal": flips,
        }
        mock_results = MagicMock()
        mock_results.__getitem__ = MagicMock(return_value=item_result)

        with self.assertWarns(DeprecationWarning):
            noise_model = self.trex.compute_noise_model(mock_results)

        self.assertIsInstance(noise_model, PauliLindbladMap)
        self.assertEqual(noise_model.num_qubits, num_qubits)


# ---------------------------------------------------------------------------
# TREX.calculate_trex_factor  (instance method)
# ---------------------------------------------------------------------------


class TestCalculateTrexFactor(unittest.TestCase):
    """Tests for :meth:`TREX.calculate_trex_factor`."""

    def test_identity_noise_gives_factor_one(self):
        """An identity (zero-rate) noise model must produce a TREX factor of 1.0."""
        noise_data = PauliLindbladMap.identity(2)
        factor = TREX.calculate_trex_factor(noise_data, Pauli("ZZ"))
        self.assertIsInstance(factor, float)
        self.assertAlmostEqual(factor, 1.0)

    def test_identity_observable_has_unit_factor_input_noise_model(self):
        """Test identity observable produces a factor of one."""
        error_prop = 0.3
        error_rate = -0.5 * np.log(1.0 - 2.0 * error_prop)
        noise_model = PauliLindbladMap.from_sparse_list([("X", [0], error_rate)], num_qubits=1)

        result = TREX.calculate_trex_factor(noise_model, "I")

        self.assertEqual(result, 1.0)

    def test_narrower_noise_model_is_widened_when_it_covers_the_term(self):
        """A model narrower than the observable is padded if the term acts only on calibrated qubits."""
        error_prop = 0.1
        error_rate = -0.5 * np.log(1.0 - 2.0 * error_prop)
        noise_model = PauliLindbladMap.from_sparse_list([("X", [1], error_rate)], num_qubits=2)

        # the observable has 4 qubits, the model 2; the terms act only on qubits 0 and 1
        result = TREX.calculate_trex_factor(noise_model, "IIZI")  # acts on qubit 1
        self.assertAlmostEqual(result, 1 / (1 - 2 * error_prop))
        result = TREX.calculate_trex_factor(noise_model, "IIIZ")  # acts on qubit 0, noiseless
        self.assertAlmostEqual(result, 1.0)
        result = TREX.calculate_trex_factor(noise_model, "IIZZ")  # acts on qubits 0 and 1
        self.assertAlmostEqual(result, 1 / (1 - 2 * error_prop))

    def test_term_beyond_the_noise_model_raises(self):
        """A term acting on an uncalibrated qubit must raise, not be treated as noiseless."""
        noise_model = PauliLindbladMap.identity(2)
        with self.assertRaisesRegex(ValueError, "acts on qubit 2, but the TREX calibration"):
            TREX.calculate_trex_factor(noise_model, "ZII")

    def test_term_beyond_the_calibration_array_raises(self):
        """The array path raises with the same message as the model path."""
        cal_data = np.zeros((2, 8, 2), dtype=bool)
        with self.assertRaisesRegex(ValueError, "acts on qubit 2, but the TREX calibration"):
            TREX.calculate_trex_factor(cal_data, "ZII")

    def test_identity_term_never_raises_on_a_narrow_noise_model(self):
        """An identity term acts on no qubit, so it needs no calibration."""
        self.assertEqual(TREX.calculate_trex_factor(PauliLindbladMap.identity(1), "IIII"), 1.0)

    def test_numpy_array_input_all_zeros(self):
        """With all-zero calibration data array, ⟨Z⟩ = 1 → TREX factor = 1."""
        # Shape (randomizations, shots, num_qubits) = (2, 8, 2)
        cal_data = np.zeros((2, 8, 2), dtype=bool)
        factor = TREX.calculate_trex_factor(cal_data, Pauli("ZI"))
        self.assertAlmostEqual(factor, 1.0)

    def test_numpy_array_input_all_ones(self):
        """With all-ones calibration data (all qubits excited), eigenvalue = -1 → factor = -1."""
        cal_data = np.ones((2, 8, 2), dtype=bool)
        factor = TREX.calculate_trex_factor(cal_data, Pauli("ZI"))
        self.assertAlmostEqual(factor, -1.0)

    def test_string_observable_accepted(self):
        """A string observable label must be accepted without raising."""
        noise_data = PauliLindbladMap.identity(2)
        factor = TREX.calculate_trex_factor(noise_data, "ZZ")
        self.assertIsInstance(factor, float)

    def test_qubit_sparse_pauli_observable_accepted(self):
        """A ``QubitSparsePauli`` observable must be accepted without conversion."""
        noise_data = PauliLindbladMap.identity(2)
        factor = TREX.calculate_trex_factor(noise_data, QubitSparsePauli("ZZ"))
        self.assertAlmostEqual(factor, 1.0)

    def test_calculates_factor_based_on_noise_model_for_string_observable(self):
        """Test TREX factor is inverse fidelity of the observable support."""
        error_prop = 0.1
        error_rate = -0.5 * np.log(1.0 - 2.0 * error_prop)
        noise_model = PauliLindbladMap.from_sparse_list([("X", [0], error_rate)], num_qubits=2)

        result = TREX.calculate_trex_factor(noise_model, "IZ")
        # in single qubit case, the result should be 1 / (1 - 2*error_prop)
        self.assertEqual(result, 1 / (1 - 2 * error_prop))

    def test_calculates_factor_based_on_noise_model_for_pauli_observable(self):
        """Test non-Z Paulis are converted to Z support on the same qubits."""
        error_prop = 0.1
        error_rate = -0.5 * np.log(1.0 - 2.0 * error_prop)
        error_prop2 = 0.2
        error_rate2 = -0.5 * np.log(1.0 - 2.0 * error_prop2)
        noise_model = PauliLindbladMap.from_sparse_list(
            [("X", [0], error_rate), ("X", [1], error_rate2)], num_qubits=2
        )

        result = TREX.calculate_trex_factor(noise_model, Pauli("XY"))
        # in the two qubit case, the result should be the fidelity minus the errors cause by each
        # qubit, plus the errors caused by even number of qubits - which is both qubits
        self.assertEqual(
            result, 1 / (1 - (2 * error_prop + 2 * error_prop2 - 2 * error_prop * 2 * error_prop2))
        )

    def test_calculates_factor_based_on_calibration_circ_for_string_observable(self):
        """Test TREX factor is inverse fidelity of the observable support."""
        cal_data_flipped = np.zeros((10, 100, 2), dtype=bool)
        for rand in range(10):
            cal_data_flipped[rand, rand * 10 : (rand + 1) * 10, :] = True

        result = TREX.calculate_trex_factor(cal_data_flipped, "IZ")

        # in single qubit case, the result should be 1 / (1 - 2*error_prop)
        self.assertEqual(result, 1 / (1 - 2 * 0.1))

    def test_calculates_factor_based_on_calibration_circ_for_pauli_observable(self):
        """Test non-Z Paulis are converted to Z support on the same qubits."""
        cal_data_flipped = np.zeros((10, 100, 2), dtype=bool)
        for rand in range(10):
            cal_data_flipped[rand, rand * 10 : (rand + 1) * 10, 0] = True
        # flip the second qubit with no overlap with the first one
        cal_data_flipped[0, 10:30, 1] = True
        for rand in range(1, 8):
            cal_data_flipped[rand, rand * 10 + 10 : (rand + 1) * 10 + 20, 1] = True
        cal_data_flipped[8, 90:100, 1] = True
        cal_data_flipped[8, 0:10, 1] = True
        cal_data_flipped[9, :20, 1] = True

        result = TREX.calculate_trex_factor(cal_data_flipped, Pauli("XY"))
        # in the two qubit case, the result should be the fidelity minus the errors cause by each
        # qubit, plus the errors caused by randomization with even number of qubit flips
        # the flips have no overlap so the result should be 1 / (1 - (2*error_prop1 + 2*error_prop2)
        self.assertAlmostEqual(result, 1 / (1 - (2 * 0.1 + 2 * 0.2)))

    def test_noise_model_and_calibration_array_paths_agree(self):
        """The factor from the learned noise model equals the factor from the calibration array."""
        flip_probs = (1 / 8, 1 / 4)
        # Shots are the outer product of the two qubits' patterns, so the qubits flip independently.
        shots_0, shots_1 = 4, 8
        meas = np.zeros((2, shots_0 * shots_1, 2), dtype=bool)
        first, second = np.indices((shots_0, shots_1))
        meas[:, :, 0] = (second < shots_1 * flip_probs[0]).ravel()
        meas[:, :, 1] = (first < shots_0 * flip_probs[1]).ravel()
        results = QuantumProgramResult(
            [{"_meas": meas, "measurement_flips._meas": np.zeros_like(meas)}]
        )
        trex = TREX()
        trex._program_item_index = 0
        noise_model = trex.compute_noise_model(results)

        for observable in ("IZ", "ZI", "ZZ", "XY"):
            with self.subTest(observable=observable):
                self.assertAlmostEqual(
                    TREX.calculate_trex_factor(noise_model, observable),
                    TREX.calculate_trex_factor(meas, observable),
                )
        self.assertAlmostEqual(
            TREX.calculate_trex_factor(noise_model, "IZ"), 1 / (1 - 2 * flip_probs[0])
        )

    def test_noise_model_and_calibration_array_paths_agree_with_measurement_flips(self):
        """The two paths also agree when the measurement flips are non-trivial."""
        meas = np.zeros((1, 32, 1), dtype=bool)
        meas[0, :4, 0] = True
        flips = np.zeros_like(meas)
        flips[0, 4:8, 0] = True  # after the XOR, 8 of 32 shots are 1: flip probability 1/4
        results = QuantumProgramResult([{"_meas": meas, "measurement_flips._meas": flips}])
        trex = TREX()
        trex._program_item_index = 0
        noise_model = trex.compute_noise_model(results)
        flipped = np.logical_xor(meas, flips)
        factor = TREX.calculate_trex_factor(noise_model, "Z")
        self.assertAlmostEqual(factor, TREX.calculate_trex_factor(flipped, "Z"))
        self.assertAlmostEqual(factor, 1 / (1 - 2 * 0.25))


# ---------------------------------------------------------------------------
# TREX.trex_factors_each_term  (instance method)
# ---------------------------------------------------------------------------


class TestTrexFactorsEachTerm(unittest.TestCase):
    """Tests for :meth:`TREX.trex_factors_each_term`."""

    def _identity_noise(self, num_qubits: int) -> PauliLindbladMap:
        return PauliLindbladMap.identity(num_qubits)

    def test_returns_dict(self):
        """Must return a dictionary."""
        noise = self._identity_noise(2)
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        result = TREX.trex_factors_each_term(noise, obs)
        self.assertIsInstance(result, dict)

    def test_dict_keys_are_strings(self):
        """All keys in the returned dict must be strings."""
        noise = self._identity_noise(2)
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        result = TREX.trex_factors_each_term(noise, obs)
        for key in result:
            self.assertIsInstance(key, str)

    def test_dict_values_are_floats(self):
        """All values in the returned dict must be floats."""
        noise = self._identity_noise(2)
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        result = TREX.trex_factors_each_term(noise, obs)
        for value in result.values():
            self.assertIsInstance(value, float)

    def test_identity_noise_all_factors_are_one(self):
        """With identity noise, all TREX factors must equal 1.0."""
        noise = self._identity_noise(2)
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        result = TREX.trex_factors_each_term(noise, obs)
        for value in result.values():
            self.assertAlmostEqual(value, 1.0)

    def test_accepts_observables_array(self):
        """Must accept an ``ObservablesArray`` as observables."""
        noise = self._identity_noise(2)
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        result = TREX.trex_factors_each_term(noise, obs)
        self.assertIsInstance(result, dict)

    def test_multiple_terms_in_observable(self):
        """An observable with multiple terms (ZZ + ZI) produces entries for each term."""
        noise = self._identity_noise(2)
        obs = ObservablesArray([SparsePauliOp(["ZZ", "ZI"], [1.0, 1.0])])
        result = TREX.trex_factors_each_term(noise, obs)
        self.assertGreater(len(result), 0)

    def test_factors_kept_for_all_observables(self):
        """Terms of every observable must appear in the result, not just the last one's.

        Regression test: the factors dict used to be overwritten per observable, so only
        the final observable's terms survived.
        """
        noise = PauliLindbladMap.from_sparse_list(
            [("X", [0], 0.05), ("X", [1], 0.07)], num_qubits=2
        )
        obs = ObservablesArray([SparsePauliOp("ZI"), SparsePauliOp("IZ")])
        result = TREX.trex_factors_each_term(noise, obs)
        self.assertEqual(sorted(result), ["IZ", "ZI"])
        self.assertAlmostEqual(result["ZI"], TREX.calculate_trex_factor(noise, "ZI"))
        self.assertAlmostEqual(result["IZ"], TREX.calculate_trex_factor(noise, "IZ"))

    def test_accepts_sequence_of_sparse_pauli_ops(self):
        """A plain sequence of ``SparsePauliOp`` must give the same result as an array.

        Regression test: iterating a raw ``SparsePauliOp`` used to raise ``TypeError``.
        """
        noise = PauliLindbladMap.from_sparse_list(
            [("X", [0], 0.05), ("X", [1], 0.07)], num_qubits=2
        )
        observables = [SparsePauliOp("ZI"), SparsePauliOp("IZ")]
        from_sequence = TREX.trex_factors_each_term(noise, observables)
        from_array = TREX.trex_factors_each_term(noise, ObservablesArray(observables))
        self.assertEqual(from_sequence, from_array)
        self.assertEqual(sorted(from_sequence), ["IZ", "ZI"])


# ---------------------------------------------------------------------------
# TREX._add_data_to_passthrough_data  (instance method)
# ---------------------------------------------------------------------------


class TestAddDataToPassthroughData(unittest.TestCase):
    """Tests for :meth:`TREX._add_data_to_passthrough_data`."""

    def _mock_qp(self, passthrough_data):
        """Return a mock QuantumProgram with the given passthrough_data."""
        qp = MagicMock()
        qp.passthrough_data = passthrough_data
        return qp

    def test_creates_passthrough_data_when_none(self):
        """When ``passthrough_data`` is ``None``, it must be initialised with the data."""
        data = {"mitigation": "trex", "version": "0.1"}
        qp = self._mock_qp(None)
        TREX._add_data_to_passthrough_data(data, qp)
        self.assertEqual(qp.passthrough_data, {"qiskit_mitigation": [data]})

    def test_creates_qiskit_mitigation_key_when_absent(self):
        """When ``passthrough_data`` exists but lacks ``'qiskit_mitigation'``, the key must be added."""
        data = {"mitigation": "trex", "version": "0.1"}
        qp = self._mock_qp({"other_key": "value"})
        TREX._add_data_to_passthrough_data(data, qp)
        self.assertIn("qiskit_mitigation", qp.passthrough_data)
        self.assertEqual(qp.passthrough_data["qiskit_mitigation"], [data])

    def test_appends_when_qiskit_mitigation_key_exists(self):
        """When ``'qiskit_mitigation'`` already exists, new data must be appended."""
        existing = {"mitigation": "other", "version": "0.1"}
        data = {"mitigation": "trex", "version": "0.1"}
        qp = self._mock_qp({"qiskit_mitigation": [existing]})
        TREX._add_data_to_passthrough_data(data, qp)
        self.assertEqual(len(qp.passthrough_data["qiskit_mitigation"]), 2)
        self.assertIn(data, qp.passthrough_data["qiskit_mitigation"])

    def test_trex_calibration_flag_set_when_present(self):
        """Entries that already have a non-None ``'trex_calibration'`` key must have it set to ``True``."""
        existing = {"mitigation": "other", "trex_calibration": False}
        data = {"mitigation": "trex", "version": "0.1"}
        qp = self._mock_qp({"qiskit_mitigation": [existing]})
        TREX._add_data_to_passthrough_data(data, qp)
        # The pre-existing entry had trex_calibration set (non-None), so it should now be True
        self.assertTrue(existing["trex_calibration"])

    def test_trex_calibration_not_set_when_absent(self):
        """Entries without ``'trex_calibration'`` key must not have it added."""
        existing = {"mitigation": "other"}
        data = {"mitigation": "trex", "version": "0.1"}
        qp = self._mock_qp({"qiskit_mitigation": [existing]})
        TREX._add_data_to_passthrough_data(data, qp)
        self.assertNotIn("trex_calibration", existing)


# ---------------------------------------------------------------------------
# TREX._box_circuit
# ---------------------------------------------------------------------------


class TestTREXBoxCircuit(unittest.TestCase):
    """Tests for the TREX override of :meth:`_box_circuit`."""

    def setUp(self):
        self.trex = TREX()
        self.circuit = _simple_circuit()

    def test_pass_manager_is_used_for_boxing(self):
        """A ``PassManager`` boxes the circuit as is, without the TREX option checks."""
        pass_manager = generate_boxing_pass_manager(enable_measures=True)
        result = self.trex._box_circuit(self.circuit, pass_manager.run)
        self.assertTrue(any(inst.operation.name == "box" for inst in result.data))

    # --- happy path ---

    def test_returns_quantum_circuit(self):
        """The boxed circuit must return whatever the pass manager run produces."""
        sentinel = QuantumCircuit(2)
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = sentinel
            result = self.trex._box_circuit(self.circuit, {})
        self.assertIs(result, sentinel)

    def test_none_options_returns_quantum_circuit(self):
        """``None`` boxing_options must default gracefully and return a valid circuit."""
        sentinel = QuantumCircuit(2)
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = sentinel
            result = self.trex._box_circuit(self.circuit, None)
        self.assertIs(result, sentinel)

    # --- enable_measures default injection ---

    def test_enable_measures_injected_when_absent(self):
        """``enable_measures=True`` and ``measure_annotations='twirl'`` must be forwarded to
        ``generate_boxing_pass_manager`` even when absent from the caller's dict, and the
        original dict must be untouched."""
        options: dict = {}
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.trex._box_circuit(self.circuit, options)
        _, kwargs = mock_gen.call_args
        self.assertTrue(kwargs.get("enable_measures"))
        self.assertEqual(kwargs.get("measure_annotations"), "twirl")
        # Original dict must not have been mutated.
        self.assertNotIn("enable_measures", options)
        self.assertNotIn("measure_annotations", options)

    def test_none_options_forwards_twirl_defaults(self):
        """``None`` boxing_options must cause ``enable_measures=True`` and
        ``measure_annotations='twirl'`` to be forwarded to ``generate_boxing_pass_manager``."""
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.trex._box_circuit(self.circuit, None)
        _, kwargs = mock_gen.call_args
        self.assertTrue(kwargs.get("enable_measures"))
        self.assertEqual(kwargs.get("measure_annotations"), "twirl")

    # --- validation errors ---

    def test_raises_when_enable_measures_is_false(self):
        """A ``False`` value for ``enable_measures`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.trex._box_circuit(self.circuit, {"enable_measures": False})

    def test_raises_when_measure_annotations_is_not_twirl(self):
        """Any ``measure_annotations`` value other than ``'twirl'`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.trex._box_circuit(
                self.circuit, {"enable_measures": True, "measure_annotations": "change_basis"}
            )

    def test_raises_when_measure_annotations_is_all(self):
        """``measure_annotations='all'`` (used by TREX calibration, not _box_circuit) must raise."""
        with self.assertRaises(ValueError):
            self.trex._box_circuit(
                self.circuit, {"enable_measures": True, "measure_annotations": "all"}
            )

    def test_twirl_annotation_explicit_is_accepted(self):
        """Explicitly passing ``measure_annotations='twirl'`` must not raise."""
        sentinel = QuantumCircuit(2)
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = sentinel
            result = self.trex._box_circuit(
                self.circuit, {"enable_measures": True, "measure_annotations": "twirl"}
            )
        self.assertIs(result, sentinel)

    def test_raises_on_bad_boxing_options(self):
        """Options rejected by ``generate_boxing_pass_manager`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.trex._box_circuit(self.circuit, {"invalid_option_xyz": True})

    # --- original dict immutability for explicit enable_measures ---

    def test_original_dict_not_mutated_when_enable_measures_present(self):
        """When ``enable_measures`` is already in the input, the original dict must still
        be untouched after the call."""
        options = {"enable_measures": True, "measure_annotations": "twirl"}
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.trex._box_circuit(self.circuit, options)
        # Values must be unchanged.
        self.assertTrue(options["enable_measures"])
        self.assertEqual(options["measure_annotations"], "twirl")
        # No extra keys must have been added.
        self.assertEqual(set(options.keys()), {"enable_measures", "measure_annotations"})

    # --- noise injection ---

    def _forwarded_inject_noise_targets(self, options, **kwargs):
        """Return the ``inject_noise_targets`` that ``_box_circuit`` forwards to the boxing pass."""
        with patch("qiskit_mitigation.trex.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.trex._box_circuit(self.circuit, options, **kwargs)
        return mock_gen.call_args.kwargs["inject_noise_targets"]

    def test_disable_measure_noise_injection_replaces_measure_targets_with_none(self):
        """With ``disable_measure_noise_injection``, ``'all'`` and ``'measures'`` are forwarded as
        ``'none'`` and the original dict is untouched."""
        for targets in ("all", "measures"):
            with self.subTest(inject_noise_targets=targets):
                options = {"inject_noise_targets": targets}
                forwarded = self._forwarded_inject_noise_targets(
                    options, disable_measure_noise_injection=True
                )
                self.assertEqual(forwarded, "none")
                self.assertEqual(options, {"inject_noise_targets": targets})

    def test_disable_measure_noise_injection_keeps_other_targets(self):
        """``'gates'`` and ``'none'`` do not affect the measurements and are forwarded as is."""
        for targets in ("gates", "none"):
            with self.subTest(inject_noise_targets=targets):
                forwarded = self._forwarded_inject_noise_targets(
                    {"inject_noise_targets": targets}, disable_measure_noise_injection=True
                )
                self.assertEqual(forwarded, targets)

    def test_inject_noise_targets_is_forwarded_by_default(self):
        """Without ``disable_measure_noise_injection`` all the targets are forwarded as is."""
        for targets in ("all", "measures", "gates", "none"):
            with self.subTest(inject_noise_targets=targets):
                forwarded = self._forwarded_inject_noise_targets({"inject_noise_targets": targets})
                self.assertEqual(forwarded, targets)

    def test_prepare_with_inject_noise_targets_all_builds_the_calibration_item(self):
        """``prepare`` must not require noise maps when ``inject_noise_targets`` is ``'all'``."""
        task = MitigationTask()
        task.circuit = _simple_circuit()
        task.meas_qubits = None
        self.trex.tasks.append(task)
        quantum_program = self.trex.prepare(
            1, QuantumProgram(shots=1), custom_boxing_options={"inject_noise_targets": "all"}
        )
        self.assertEqual(len(quantum_program.items), 1)
        for instruction in self.trex.boxed_circuit:
            self.assertFalse(
                any(type(a).__name__ == "InjectNoise" for a in instruction.operation.annotations)
            )

    def test_prepare_calibration_circuit_keeps_noise_injection_by_default(self):
        """Called directly, ``_prepare_calibration_circuit`` keeps the user's noise injection so
        the layers match the boxes the user asked for, and does not build a samplex."""
        options = {"inject_noise_targets": "all"}
        boxed = TREX()._prepare_calibration_circuit(2, options)
        self.assertIsInstance(boxed, QuantumCircuit)
        self.assertTrue(
            any(
                type(a).__name__ == "InjectNoise"
                for instruction in boxed
                for a in instruction.operation.annotations
            )
        )
        disabled = TREX()._prepare_calibration_circuit(
            2, options, disable_measure_noise_injection=True
        )
        self.assertFalse(
            any(
                type(a).__name__ == "InjectNoise"
                for instruction in disabled
                for a in instruction.operation.annotations
            )
        )


# ---------------------------------------------------------------------------
# TREX.create_instance_from_passthrough_data
# ---------------------------------------------------------------------------


class TestTREXCreateInstanceFromPassthroughData(unittest.TestCase):
    """Tests for :meth:`TREX.create_instance_from_passthrough_data`."""

    @staticmethod
    def _minimal_passthrough(**overrides):
        data = {
            "mitigation": "trex",
            "version": "0.1",
            "program_item_index": 0,
        }
        data.update(overrides)
        return data

    def test_happy_path_returns_trex_instance(self):
        """A valid passthrough dict must return a ``TREX`` instance."""
        trex = TREX.create_instance_from_passthrough_data(self._minimal_passthrough())
        self.assertIsInstance(trex, TREX)

    def test_program_item_index_is_set(self):
        """``_program_item_index`` must match the value from the passthrough dict."""
        trex = TREX.create_instance_from_passthrough_data(
            self._minimal_passthrough(program_item_index=7)
        )
        self.assertEqual(trex._program_item_index, 7)

    def test_raises_when_version_key_missing(self):
        """Missing ``'version'`` key must raise ``ValueError``."""
        passthrough = self._minimal_passthrough()
        del passthrough["version"]
        with self.assertRaises(ValueError):
            TREX.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_mitigation_key_missing(self):
        """Missing ``'mitigation'`` key must raise ``ValueError``."""
        passthrough = self._minimal_passthrough()
        del passthrough["mitigation"]
        with self.assertRaises(ValueError):
            TREX.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_mitigation_is_not_trex(self):
        """A ``'mitigation'`` value other than ``'trex'`` must raise ``ValueError``."""
        passthrough = self._minimal_passthrough(mitigation="pec")
        with self.assertRaises(ValueError):
            TREX.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_mitigation_is_none(self):
        """``mitigation=None`` must raise ``ValueError``."""
        passthrough = self._minimal_passthrough(mitigation=None)
        with self.assertRaises(ValueError):
            TREX.create_instance_from_passthrough_data(passthrough)


# ---------------------------------------------------------------------------
# TREX shared by tasks that trim their measurements
# ---------------------------------------------------------------------------


def _x_on(num_qubits: int, *qubits: int) -> QuantumCircuit:
    """Return a circuit with an X gate on each of ``qubits``."""
    circuit = QuantumCircuit(num_qubits)
    for qubit in qubits:
        circuit.x(qubit)
    return circuit


def _calibration(num_qubits: int, flip_rates: dict[int, float], randomizations=4, shots=100):
    """Return a fake calibration item result in which qubit ``i`` flips with ``flip_rates[i]``."""
    data = np.zeros((randomizations, shots, num_qubits), dtype=bool)
    for qubit, rate in flip_rates.items():
        data[:, : round(rate * shots), qubit] = True
    return {"_meas": data, "measurement_flips._meas": np.zeros_like(data)}


SHOTS = 8


class TestTrexSharedByTrimmedTasks(unittest.TestCase):
    """The calibration measures the union of the qubits measured by all the tasks."""

    @staticmethod
    def _calibration_circuit(*tasks_args):
        """Prepare one task per ``(circuit, observable, trim)`` with one TREX; return the item circuit."""
        trex = TREX()
        program = None
        for circuit, observable, trim in tasks_args:
            program = MitigationTask().prepare(
                circuit,
                [SparsePauliOp(observable)],
                None,
                trex=trex,
                quantum_program=program,
                shots_per_randomization=SHOTS,
                num_randomizations=2,
                trim_measurements=trim,
            )
        trex.prepare(2, program)
        return program.items[-1].circuit

    def _cal(self, *tasks_args):
        """Return ``(width of the _meas register, measured qubits)`` of the calibration."""
        circuit = self._calibration_circuit(*tasks_args)
        return circuit.cregs[0].size, _measured_qubits(circuit)

    def test_calibration_measures_the_union_of_the_measured_qubits(self):
        low = (_x_on(6, 0, 1), "IIIIZZ", True)  # measures qubits 0, 1
        high = (_x_on(6, 3), "IIZIII", True)  # measures qubit 3
        self.assertEqual(self._cal(low), (2, [0, 1]))
        self.assertEqual(self._cal(high), (4, [3]))
        # qubit 2 is idle in both tasks, so it is not measured
        self.assertEqual(self._cal(low, high), (4, [0, 1, 3]))

    def test_union_of_overlapping_tasks_has_no_duplicates(self):
        first = (_x_on(6, 0, 2), "IIIZIZ", True)  # measures qubits 0, 2
        second = (_x_on(6, 2, 5), "ZIZIII", True)  # measures qubits 2, 3, 5
        self.assertEqual(self._cal(first, second), (6, [0, 2, 3, 5]))

    def test_tasks_that_do_not_trim_measure_their_whole_circuit(self):
        trimmed = (_x_on(6, 0), "IIIIIZ", True)
        untrimmed = (_x_on(3, 0), "IIZ", False)
        self.assertEqual(self._cal(trimmed, untrimmed), (3, [0, 1, 2]))
        untrimmed_wide = (_x_on(6, 0), "IIIIIZ", False)
        narrow = (_x_on(3, 0), "IIZ", True)
        self.assertEqual(self._cal(narrow, untrimmed_wide), (6, [0, 1, 2, 3, 4, 5]))

    def test_trimmed_and_untrimmed_tasks_are_united(self):
        trimmed = (_x_on(8, 7), "ZIIIIIII", True)  # measures qubit 7
        untrimmed = (_x_on(3, 0), "IIZ", False)  # measures qubits 0, 1, 2
        self.assertEqual(self._cal(trimmed, untrimmed), (8, [0, 1, 2, 7]))

    def test_idle_qubits_below_the_highest_measured_qubit_are_not_measured(self):
        """The register spans ``0..max`` so columns equal qubit indices, but gaps stay unmeasured."""
        circuit = self._calibration_circuit(
            (_x_on(6, 0), "IIIIIZ", True), (_x_on(6, 4), "IZIIII", True)
        )
        self.assertEqual(_measured_qubits(circuit), [0, 4])
        self.assertEqual(circuit.cregs[0].size, 5)

    def test_calibration_circuit_has_the_qubits_of_the_widest_task_circuit(self):
        """The calibration acts on the qubits of the task circuits even when they are wider than
        the highest measured qubit, while ``_meas`` still ends at the highest measured qubit."""
        narrow = (_x_on(3, 0), "IIZ", True)  # measures qubit 0
        wide = (_x_on(6, 1), "IIIIZI", True)  # measures qubit 1
        circuit = self._calibration_circuit(narrow, wide)
        self.assertEqual(circuit.num_qubits, 6)
        self.assertEqual(set(circuit.qubits), set(wide[0].qubits))
        self.assertEqual(circuit.cregs[0].size, 2)
        self.assertEqual(_measured_qubits(circuit), [0, 1])

    def test_tasks_with_different_support_use_their_own_calibration_columns(self):
        """Column ``i`` of the calibration is circuit qubit ``i`` for every task."""
        trex = TREX()
        low = MitigationTask()
        program = low.prepare(
            _x_on(3, 0, 1), [SparsePauliOp("IZZ")], None, trex=trex,
            shots_per_randomization=SHOTS, num_randomizations=1, trim_measurements=True,
        )  # fmt: skip
        high = MitigationTask()
        program = high.prepare(
            _x_on(5, 4), [SparsePauliOp("ZIIII")], None, trex=trex,
            quantum_program=program, shots_per_randomization=SHOTS, num_randomizations=1,
            trim_measurements=True,
        )  # fmt: skip
        self.assertEqual(low.meas_qubits, [0, 1])
        self.assertEqual(high.meas_qubits, [4])
        trex.prepare(1, program)
        # qubit 1 flips in 20% of the shots, qubit 4 in 10%, the rest never
        results = QuantumProgramResult(
            [
                {"_meas": np.ones((1, 1, SHOTS, 2), dtype=bool)},  # qubits 0 and 1, both |1>
                {"_meas": np.ones((1, 1, SHOTS, 1), dtype=bool)},  # qubit 4, |1>
                _calibration(5, {1: 0.2, 4: 0.1}),
            ]
        )
        # A flip probability p damps a Z term by 1 - 2p. ZZ on qubits 0 and 1 is damped by the
        # flip probability of qubit 1 only, Z on qubit 4 by its own.
        np.testing.assert_allclose(low.postprocess(results).data.evs, [1 / 0.6], atol=1e-9)
        np.testing.assert_allclose(high.postprocess(results).data.evs, [-1 / 0.8], atol=1e-9)

    def test_noise_model_narrower_than_the_circuit_is_widened(self):
        """The calibration register ends at the highest qubit measured by the single task."""
        task = MitigationTask()
        task.prepare(
            _x_on(5, 0, 1), [SparsePauliOp("IIIZZ")], None, trex=TREX(),
            shots_per_randomization=SHOTS, num_randomizations=1, trim_measurements=True,
        )  # fmt: skip
        data = np.ones((1, 1, SHOTS, 2), dtype=bool)
        noise_model = PauliLindbladMap.from_sparse_list([("X", [1], 0.2)], num_qubits=2)
        evs = task.postprocess({"_meas": data}, measure_noise_data=noise_model).data.evs
        # a Pauli-Lindblad rate of 0.2 on X damps Z by exp(-2 * 0.2)
        np.testing.assert_allclose(evs, [np.exp(0.4)], atol=1e-9)

    def test_calibration_prepared_too_early_fails_loudly_on_both_paths(self):
        """A calibration prepared before the last task was added does not cover its qubits."""
        trex = TREX()
        low, high = MitigationTask(), MitigationTask()
        program = low.prepare(
            _x_on(6, 0), [SparsePauliOp("IIIIIZ")], None, trex=trex,
            shots_per_randomization=SHOTS, num_randomizations=1, trim_measurements=True,
        )  # fmt: skip
        trex.prepare(1, program)  # too early: ``high`` is not registered yet
        self.assertEqual(program.items[-1].circuit.cregs[0].size, 1)
        high.prepare(
            _x_on(6, 4), [SparsePauliOp("IZIIII")], None, trex=trex, quantum_program=program,
            shots_per_randomization=SHOTS, num_randomizations=1, trim_measurements=True,
        )  # fmt: skip
        data = {"_meas": np.ones((1, 1, SHOTS, 1), dtype=bool)}
        model = PauliLindbladMap.from_sparse_list([("X", [0], 0.3)], num_qubits=1)
        with self.assertRaisesRegex(ValueError, "acts on qubit 4"):
            high.postprocess(data, measure_noise_data=model)
        with self.assertRaisesRegex(ValueError, "acts on qubit 4"):
            high.postprocess(data, measure_noise_data=np.zeros((1, 100, 1), dtype=bool))

    def test_calibration_array_with_too_few_qubits_raises(self):
        task = MitigationTask()
        task.prepare(
            _x_on(5, 4), [SparsePauliOp("ZIIII")], None,
            shots_per_randomization=SHOTS, num_randomizations=1, trim_measurements=True,
        )  # fmt: skip
        too_narrow = np.zeros((1, SHOTS, 2), dtype=bool)
        with self.assertRaisesRegex(ValueError, "calibration data has only 2 qubits"):
            task.postprocess(
                {"_meas": np.ones((1, 1, SHOTS, 1), dtype=bool)}, measure_noise_data=too_narrow
            )

    def test_calibration_array_path_uses_the_column_of_the_circuit_qubit(self):
        task = MitigationTask()
        task.prepare(
            _x_on(5, 1), [SparsePauliOp("IIIZI")], None,
            shots_per_randomization=SHOTS, num_randomizations=1, trim_measurements=True,
        )  # fmt: skip
        data = {"_meas": np.ones((1, 1, SHOTS, 1), dtype=bool)}
        cal = _calibration(4, {1: 0.25})["_meas"]
        evs = task.postprocess(data, measure_noise_data=cal).data.evs
        np.testing.assert_allclose(evs, [-1 / 0.5], atol=1e-9)

    def test_trex_version(self):
        self.assertEqual(TREX().VERSION, "0.2")


class TestTrexEndToEnd(unittest.TestCase):
    """Mitigate generated readout noise on a local simulator and compare with the ideal values."""

    NUM_QUBITS = 3
    # the Pauli-Lindblad rate of the bit flips of each qubit; the flip probability of a qubit is
    # (1 - exp(-2 * rate)) / 2, i.e. ~4.8%, ~13% and ~20%
    READOUT_RATES = (0.05, 0.15, 0.25)
    # little-endian labels, so the last character acts on qubit 0
    OBSERVABLES = ("IIZ", "IZI", "ZII", "IZZ", "ZIZ", "ZZI")
    # the circuit prepares (|00> + |11>) / sqrt(2) on qubits 0 and 1, and |1> on qubit 2
    IDEAL = (0.0, 0.0, -1.0, 1.0, 0.0, 0.0)

    @classmethod
    def setUpClass(cls):
        circuit = QuantumCircuit(cls.NUM_QUBITS)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.x(2)
        boxing_options = {"add_tags": "unique_box"}
        # ``trex=True`` also finds the measurement layer of the TREX boxing, to inject the noise to
        layers = find_combined_unique_layers(
            [circuit],
            custom_boxing_options=boxing_options,
            trex=True,
            trex_custom_boxing_options=boxing_options,
        )
        readout_noise = PauliLindbladMap.from_sparse_list(
            [("X", [qubit], rate) for qubit, rate in enumerate(cls.READOUT_RATES)],
            num_qubits=cls.NUM_QUBITS,
        )
        # only the readout noise is generated, the layers of gates are noiseless
        layer_noise_model = [
            (layer, readout_noise)
            for layer in layers
            if any(inst.name.startswith("measure") for inst in layer.operation.params[0])
        ]
        executor = Executor(
            AerSimulator(method="stabilizer"),
            options={
                "simulator": {
                    "layer_noise_model": layer_noise_model,
                    "seed_simulator": 1234,
                    "warn_absent": False,
                }
            },
        )

        cls.trex = TREX()
        cls.task = MitigationTask()
        program = cls.task.prepare(
            circuit,
            [SparsePauliOp(label) for label in cls.OBSERVABLES],
            None,
            num_randomizations=100,
            shots_per_randomization=100,
            custom_boxing_options=boxing_options,
            trex=cls.trex,
        )
        program = cls.trex.prepare(100, program, custom_boxing_options=boxing_options)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            cls.results = executor.run(program).result()

    def test_trex_mitigated_values_are_close_to_the_ideal_ones(self):
        result = self.task.postprocess(self.results)
        np.testing.assert_allclose(result.data.evs, self.IDEAL, atol=0.05)

    def test_mitigation_improves_on_the_unmitigated_values(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            unmitigated = self.task.postprocess(
                self.results[self.task._program_item_index], measure_noise_data=None
            )
        mitigated = self.task.postprocess(self.results)
        unmitigated_error = np.abs(unmitigated.data.evs - self.IDEAL)
        mitigated_error = np.abs(mitigated.data.evs - self.IDEAL)
        # the readout noise visibly damps the observables that have a non zero ideal value ...
        self.assertGreater(unmitigated_error[2], 0.1)
        self.assertGreater(unmitigated_error[3], 0.1)
        # ... and TREX removes the damping
        self.assertLess(mitigated_error[2], 0.05)
        self.assertLess(mitigated_error[3], 0.05)

    def test_noise_model_learned_from_the_calibration_matches_the_injected_noise(self):
        noise_model = self.trex.compute_noise_model(self.results)
        rates = {indices[0]: rate for _, indices, rate in noise_model.to_sparse_list()}
        for qubit, rate in enumerate(self.READOUT_RATES):
            self.assertAlmostEqual(rates[qubit], rate, delta=0.01)


if __name__ == "__main__":
    unittest.main()
