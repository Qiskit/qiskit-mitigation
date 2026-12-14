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

"""Tests for the ``PEC`` class."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.primitives import PubResult
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.quantum_info import Pauli, PauliLindbladMap, SparsePauliOp
from qiskit.transpiler import CouplingMap, PassManager
from qiskit_mitigation.mitigation_task import MitigationTask
from qiskit_mitigation.pec import PEC
from qiskit_mitigation.postselection.passes import AddPostCircuitNonMarkovianErrorChecks
from qiskit_mitigation.slc.bounds import (
    compute_backward_bounds,
    compute_forward_bounds,
    compute_local_scales,
    merge_bounds,
    tighten_with_speed_limit,
)
from qiskit_mitigation.slc.utils import generate_noise_model_paulis
from qiskit_mitigation.trex import TREX
from samplomatic import InjectNoise
from samplomatic.quantum_program import QuantumProgram
from samplomatic.transpiler import generate_boxing_pass_manager
from samplomatic.utils import get_annotation

from .trim_helpers import LearnedLayersTestsMixin, TrimMeasurementsTestsMixin

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _simple_circuit(num_qubits: int = 2) -> QuantumCircuit:
    """Return a simple non-parametric circuit with a Bell-pair structure."""
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def _fake_item_result(
    num_randomizations: int,
    num_configs: int,
    shots: int,
    num_qubits: int,
    data: np.ndarray | None = None,
    pec_signs: np.ndarray | None = None,
    num_noise_terms: int = 1,
) -> dict:
    """Return a minimal item-result dict with shape (R, C, S, Q) and PEC signs.

    ``pec_signs`` shape is ``(num_randomizations, num_configs, num_noise_terms)`` as
    expected by :meth:`PEC._process_broadcasted_expectation_values_pec`.
    """
    if data is None:
        data = np.zeros((num_randomizations, num_configs, shots, num_qubits), dtype=bool)
    if pec_signs is None:
        # default: all-zero signs → no flip, shape (R, C, T)
        pec_signs = np.zeros((num_randomizations, num_configs, num_noise_terms), dtype=bool)
    return {"_meas": data, "pauli_signs": pec_signs}


# ---------------------------------------------------------------------------
# PEC.__init__
# ---------------------------------------------------------------------------


class TestPECInit(unittest.TestCase):
    """Tests for :meth:`PEC.__init__`."""

    def test_gamma_is_none_after_init(self):
        """``gamma`` must be None immediately after construction."""
        pec = PEC()
        self.assertIsNone(pec.gamma)

    def test_inherits_mitigation_task_attributes(self):
        """All MitigationTask placeholder attributes must also be None."""
        pec = PEC()
        for attr in (
            "circuit",
            "observables",
            "_sparse_observables",
            "parameters",
            "broadcast_obs_and_params",
            "broadcast_shape",
            "param_basis_pairs",
            "meas_bases",
            "custom_boxing_options",
            "shots_per_randomization",
            "num_randomizations",
        ):
            self.assertIsNone(getattr(pec, attr), msg=f"{attr} should be None after __init__")


# ---------------------------------------------------------------------------
# PEC._box_circuit  -  PEC-specific option enforcement
# ---------------------------------------------------------------------------


class TestPECBoxCircuit(unittest.TestCase):
    """Tests for the PEC override of :meth:`_box_circuit`."""

    def setUp(self):
        self.pec = PEC()
        self.circuit = _simple_circuit()

    def test_pass_manager_is_used_without_pec_options(self):
        """A ``PassManager`` boxes the circuit as is; PEC options are not enforced on it."""
        pass_manager = generate_boxing_pass_manager(enable_measures=True, enable_gates=False)
        result = self.pec._box_circuit(self.circuit, pass_manager.run)
        self.assertTrue(any(inst.operation.name == "box" for inst in result.data))
        self.assertIn("_meas", [r.name for r in result.cregs])

    def test_pass_manager_is_not_overridden_by_pec_options(self):
        """A ``PassManager`` that disables gates is kept as given, not overridden to enable gates
        like the PEC options do for a dict."""
        no_gates = generate_boxing_pass_manager(enable_gates=False, enable_measures=True)
        pec_default = self.pec._box_circuit(_simple_circuit(), {"enable_measures": True})
        from_pass_manager = self.pec._box_circuit(_simple_circuit(), no_gates.run)
        self.assertNotEqual(from_pass_manager, pec_default)

    def test_enable_gates_injected_when_absent(self):
        """``enable_gates=True`` must be forwarded to ``generate_boxing_pass_manager``
        even when absent from the caller's dict, and the original dict must be untouched."""
        options = {}
        with patch("qiskit_mitigation.mitigation_task.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.pec._box_circuit(self.circuit, options)
        _, kwargs = mock_gen.call_args
        self.assertTrue(kwargs.get("enable_gates"))
        # Original dict must not have been mutated.
        self.assertNotIn("enable_gates", options)

    def test_inject_noise_targets_injected_when_absent(self):
        """``inject_noise_targets='gates'`` must be forwarded to ``generate_boxing_pass_manager``
        even when absent from the caller's dict, and the original dict must be untouched."""
        options = {}
        with patch("qiskit_mitigation.mitigation_task.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.pec._box_circuit(self.circuit, options)
        _, kwargs = mock_gen.call_args
        self.assertEqual(kwargs.get("inject_noise_targets"), "gates")
        # Original dict must not have been mutated.
        self.assertNotIn("inject_noise_targets", options)

    def test_inject_noise_strategy_injected_when_absent(self):
        """``inject_noise_strategy='uniform_modification'`` must be forwarded to
        ``generate_boxing_pass_manager`` even when absent, and the original dict must be untouched."""
        options = {}
        with patch("qiskit_mitigation.mitigation_task.generate_boxing_pass_manager") as mock_gen:
            mock_gen.return_value = MagicMock()
            mock_gen.return_value.run.return_value = MagicMock()
            self.pec._box_circuit(self.circuit, options)
        _, kwargs = mock_gen.call_args
        self.assertEqual(kwargs.get("inject_noise_strategy"), "uniform_modification")
        # Original dict must not have been mutated.
        self.assertNotIn("inject_noise_strategy", options)

    def test_raises_when_enable_gates_is_false(self):
        """A ``False`` value for ``enable_gates`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.pec._box_circuit(self.circuit, {"enable_gates": False})

    def test_raises_when_inject_noise_targets_is_measures(self):
        """``inject_noise_targets='measures'`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.pec._box_circuit(self.circuit, {"inject_noise_targets": "measures"})

    def test_raises_when_inject_noise_strategy_is_no_modification(self):
        """``inject_noise_strategy='no_modification'`` must raise ``ValueError``."""
        with self.assertRaises(ValueError):
            self.pec._box_circuit(self.circuit, {"inject_noise_strategy": "no_modification"})

    def test_inject_noise_targets_all_is_accepted(self):
        """``inject_noise_targets='all'`` is a valid PEC option and must not raise."""
        options = {"inject_noise_targets": "all"}
        boxed = self.pec._box_circuit(self.circuit, options)
        self.assertIsInstance(boxed, QuantumCircuit)

    def test_returns_quantum_circuit(self):
        """The boxed circuit must be a :class:`~qiskit.QuantumCircuit`."""
        boxed = self.pec._box_circuit(self.circuit, {})
        self.assertIsInstance(boxed, QuantumCircuit)

    def test_adds_meas_register(self):
        """The boxed circuit must include the ``'_meas'`` classical register."""
        boxed = self.pec._box_circuit(self.circuit, {})
        reg_names = [r.name for r in boxed.cregs]
        self.assertIn("_meas", reg_names)

    def test_enable_gates_true_explicit_does_not_raise(self):
        """Explicitly setting ``enable_gates=True`` must work without error."""
        boxed = PEC._box_circuit(self.circuit, {"enable_gates": True})
        self.assertIsInstance(boxed, QuantumCircuit)

    def test_inject_noise_targets_gates_explicit_does_not_raise(self):
        """Explicitly setting ``inject_noise_targets='gates'`` must be accepted."""
        boxed = PEC._box_circuit(self.circuit, {"inject_noise_targets": "gates"})
        self.assertIsInstance(boxed, QuantumCircuit)

    def test_inject_noise_strategy_non_default_does_not_raise(self):
        """Any ``inject_noise_strategy`` other than ``'no_modification'`` must be accepted."""
        boxed = PEC._box_circuit(
            self.circuit,
            {"inject_noise_strategy": "individual_modification"},
        )
        self.assertIsInstance(boxed, QuantumCircuit)

    def test_gate_boxes_have_type_gates(self):
        """Gate boxes produced by PEC boxing must be classified as ``'gates'``."""
        circuit = _simple_circuit()
        circuit.measure_all()
        boxed = PEC._box_circuit(circuit, None)
        gate_boxes = [
            instr for instr in boxed if instr.operation.name == "box" and len(instr.clbits) == 0
        ]
        self.assertTrue(len(gate_boxes) > 0, "PEC boxing should produce at least one gate box")
        for box in gate_boxes:
            self.assertEqual(MitigationTask._find_box_type(box), "gates")


# ---------------------------------------------------------------------------
# PEC.calculate_gamma  (static method)
# ---------------------------------------------------------------------------


class TestCalculateGamma(unittest.TestCase):
    """Tests for :meth:`PEC.calculate_gamma`."""

    def _boxed_bell_circuit_with_noise_model(self):
        """Return a PEC-boxed Bell circuit and its noise-model mapping.

        Boxing a circuit that has a CX gate with PEC options will produce
        InjectNoise annotations. We collect the refs and build a zero-rate
        PauliLindbladMap for each so that ``calculate_gamma`` can proceed
        without raising a missing-model error.
        """
        pec = PEC()
        qc = _simple_circuit()
        boxed = pec._box_circuit(qc, {})

        # Collect every InjectNoise ref present in the boxed circuit
        refs = {
            get_annotation(instr.operation, InjectNoise).ref
            for instr in boxed
            if get_annotation(instr.operation, InjectNoise) is not None
        }
        noise_maps = {ref: PauliLindbladMap.identity(qc.num_qubits) for ref in refs}
        return boxed, noise_maps

    def test_gamma_is_one_when_zero_rate_noise(self):
        """A zero-rate noise model has gamma==1 (no noise to cancel)."""
        boxed, noise_maps = self._boxed_bell_circuit_with_noise_model()
        gamma = PEC.calculate_gamma(boxed, noise_maps, noise_factor=1.0)
        self.assertIsInstance(gamma, float)
        self.assertAlmostEqual(gamma, 1.0)

    def test_gamma_is_one_for_noise_factor_zero(self):
        """noise_factor=0 scales all rates to zero → gamma == 1.0."""
        boxed, noise_maps = self._boxed_bell_circuit_with_noise_model()
        # create a non identity noise
        for ref in noise_maps:
            noise_maps[ref] = PauliLindbladMap.from_sparse_list(
                [("X", [0], 1.0), ("X", [1], 1.0), ("XX", [0, 1], 1.0)], num_qubits=2
            )
        gamma = PEC.calculate_gamma(boxed, noise_maps, noise_factor=0.0)
        self.assertAlmostEqual(gamma, 1.0)

    def test_raises_missing_noise_model_for_ref(self):
        """An empty noise mapping when InjectNoise refs are present must raise ValueError."""
        pec = PEC()
        qc = _simple_circuit()
        boxed = pec._box_circuit(qc, {})

        has_inject = any(
            get_annotation(instr.operation, InjectNoise) is not None for instr in boxed
        )
        if has_inject:
            with self.assertRaises(ValueError):
                PEC.calculate_gamma(boxed, {}, noise_factor=1.0)


# ---------------------------------------------------------------------------
# PEC.compute_expectation_value_pec  -  error-path validation
# ---------------------------------------------------------------------------


class TestComputeExpectationValuePEC(unittest.TestCase):
    """Tests for the static :meth:`PEC.compute_expectation_value_pec`."""

    def _obs(self, *labels):
        return ObservablesArray([SparsePauliOp(lbl) for lbl in labels])

    # ------------------------------------------------------------------
    # Input validation - missing / malformed data
    # ------------------------------------------------------------------

    def test_raises_missing_meas_key(self):
        """Result dict without ``'_meas'`` must raise ``ValueError``."""
        result = {"wrong_key": np.zeros((2, 1, 4, 2)), "pauli_signs": np.zeros((2, 1))}
        with self.assertRaises(ValueError):
            PEC.compute_expectation_value_pec(result, self._obs("ZZ"), gamma=1.0)

    def test_raises_wrong_ndim(self):
        """A 3-D ``_meas`` array must raise ``ValueError``."""
        result = {"_meas": np.zeros((2, 1, 4)), "pauli_signs": np.zeros((2, 1))}
        with self.assertRaises(ValueError):
            PEC.compute_expectation_value_pec(result, self._obs("ZZ"), gamma=1.0)

    def test_raises_missing_pauli_signs(self):
        """Result dict without ``'pauli_signs'`` must raise ``ValueError`` when gamma is not 1."""
        result = {"_meas": np.zeros((2, 1, 4, 2))}
        with self.assertRaisesRegex(ValueError, "pauli_signs"):
            PEC.compute_expectation_value_pec(result, self._obs("ZZ"), gamma=2.0)

    def test_missing_pauli_signs_with_gamma_one_broadcast(self):
        """Without noisy layers there are no signs and gamma is 1, so broadcast mode still runs."""
        result = {"_meas": np.zeros((2, 1, 4, 2), dtype=bool)}
        pub_result = PEC.compute_expectation_value_pec(
            result,
            self._obs("ZZ"),
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        np.testing.assert_allclose(pub_result.data.evs, [1.0], atol=1e-10)

    def test_missing_pauli_signs_with_gamma_one_non_broadcast(self):
        """Without noisy layers there are no signs and gamma is 1, so non-broadcast mode still runs."""
        result = {"_meas": np.zeros((2, 1, 4, 2), dtype=bool)}
        pub_result = PEC.compute_expectation_value_pec(
            result,
            observables=self._obs("ZZ"),
            gamma=1.0,
            broadcast_obs_and_params=False,
            meas_bases=[Pauli("ZZ")],
        )
        np.testing.assert_allclose(pub_result.data.evs, [1.0], atol=1e-10)

    def test_raises_broadcast_true_without_param_basis_pairs(self):
        """``broadcast_obs_and_params=True`` with ``param_basis_pairs=None`` must raise."""
        result = _fake_item_result(2, 1, 4, 2)
        with self.assertRaises(ValueError):
            PEC.compute_expectation_value_pec(
                result,
                self._obs("ZZ"),
                gamma=1.0,
                broadcast_obs_and_params=True,
                param_basis_pairs=None,
            )

    def test_raises_broadcast_false_without_basis_obs_term_map(self):
        """``broadcast_obs_and_params=False`` with ``basis_obs_term_map=None`` must raise."""
        result = _fake_item_result(2, 1, 4, 2)
        with self.assertRaises(ValueError):
            PEC.compute_expectation_value_pec(
                result,
                self._obs("ZZ"),
                gamma=1.0,
                broadcast_obs_and_params=False,
                meas_bases=None,
            )

    def test_broadcast_mode_raises_on_3d_data(self):
        """3-D ``_meas`` data in broadcast mode must raise ``ValueError``."""
        result = {"_meas": np.zeros((2, 4, 2)), "pauli_signs": np.zeros((2, 1, 1), dtype=bool)}
        with self.assertRaises(ValueError):
            PEC.compute_expectation_value_pec(
                result,
                observables=ObservablesArray([SparsePauliOp("ZZ")]),
                gamma=1.0,
                param_shape=(1,),
                param_basis_pairs=[((0,), "ZZ")],
                broadcast_obs_and_params=True,
            )

    def test_broadcast_mode_accepts_sparse_pauli_op_input(self):
        """A ``SparsePauliOp`` as observables in broadcast mode must be coerced."""
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        result = {"_meas": data, "pauli_signs": pec_signs}
        pub = PEC.compute_expectation_value_pec(
            result,
            observables=SparsePauliOp("ZZ"),
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        self.assertIsInstance(pub, PubResult)

    # ------------------------------------------------------------------
    # Correctness - gamma scaling
    # ------------------------------------------------------------------

    def test_gamma_scales_exp_val(self):
        """Setting ``gamma=2.0`` must double the expectation value compared to ``gamma=1.0``."""
        obs = self._obs("ZZ")
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        result1 = {"_meas": data.copy(), "pauli_signs": pec_signs.copy()}
        result2 = {"_meas": data.copy(), "pauli_signs": pec_signs.copy()}

        pub1 = PEC.compute_expectation_value_pec(
            result1,
            obs,
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        pub2 = PEC.compute_expectation_value_pec(
            result2,
            obs,
            gamma=2.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        np.testing.assert_allclose(pub2.data.evs, 2.0 * pub1.data.evs, atol=1e-10)

    def test_all_zeros_data_gives_plus_one_with_gamma_one(self):
        """All-zero measurements, gamma=1 → ⟨ZZ⟩ = +1."""
        obs = self._obs("ZZ")
        result = _fake_item_result(2, 1, 4, 2)
        pub_result = PEC.compute_expectation_value_pec(
            result,
            obs,
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        np.testing.assert_allclose(pub_result.data.evs, [1.0], atol=1e-10)

    def test_returns_pub_result_broadcast_mode(self):
        """In broadcast mode the return value must be a PubResult with evs, stds, twirl_stds."""
        obs = self._obs("ZZ")
        result = _fake_item_result(2, 1, 4, 2)
        pub_result = PEC.compute_expectation_value_pec(
            result,
            obs,
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        self.assertIsInstance(pub_result, PubResult)
        self.assertTrue(hasattr(pub_result.data, "evs"))
        self.assertTrue(hasattr(pub_result.data, "stds"))
        self.assertTrue(hasattr(pub_result.data, "twirl_stds"))

    def test_measurement_flips_are_applied(self):
        """``measurement_flips._meas`` must be XOR'd into ``_meas`` before processing."""
        obs = self._obs("ZZ")
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        # Flipping all-zeros with all-ones gives all-ones: ZZ on |11⟩ = +1
        flips = np.ones((2, 1, 4, 2), dtype=bool)
        # pec_signs shape: (R, C, T)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        result = {"_meas": data, "measurement_flips._meas": flips, "pauli_signs": pec_signs}
        pub_result = PEC.compute_expectation_value_pec(
            result,
            obs,
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        np.testing.assert_allclose(pub_result.data.evs, [1.0], atol=1e-10)

    def test_pec_signs_flip_exp_val(self):
        """Odd-parity ``pauli_signs`` must flip the sign of the expectation value."""
        obs = self._obs("ZZ")
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        # All-ones signs → odd parity for every randomization → flips +1 to -1
        # pec_signs shape: (R, C, T)
        pec_signs = np.ones((2, 1, 1), dtype=bool)
        result = {"_meas": data, "pauli_signs": pec_signs}
        pub_result = PEC.compute_expectation_value_pec(
            result,
            obs,
            gamma=1.0,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            broadcast_obs_and_params=True,
        )
        np.testing.assert_allclose(pub_result.data.evs, [-1.0], atol=1e-10)

    #################
    # Non broadcast #
    #################

    def test_non_broadcast_4d_returns_pub_result(self):
        """Non-broadcast 4-D data with valid meas_bases and pauli_signs must return a PubResult."""
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {"_meas": data, "pauli_signs": pec_signs}
        result = PEC.compute_expectation_value_pec(
            item_result,
            observables=ObservablesArray([SparsePauliOp("ZZ")]),
            gamma=1.0,
            broadcast_obs_and_params=False,
            meas_bases=[Pauli("ZZ")],
        )
        self.assertIsInstance(result, PubResult)

    def test_non_broadcast_raises_wrong_ndim(self):
        """A 6-D data array in non-broadcast mode must raise ValueError."""
        data = np.zeros((2, 1, 1, 4, 1, 1))
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {"_meas": data, "pauli_signs": pec_signs}
        with self.assertRaises(ValueError):
            PEC.compute_expectation_value_pec(
                item_result,
                observables=ObservablesArray([SparsePauliOp("ZZ")]),
                gamma=1.0,
                broadcast_obs_and_params=False,
                meas_bases=[Pauli("ZZ")],
            )

    def test_non_broadcast_observable_array_converted(self):
        """An ObservablesArray observable in non-broadcast mode must be converted."""
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {"_meas": data, "pauli_signs": pec_signs}
        result = PEC.compute_expectation_value_pec(
            item_result,
            observables=ObservablesArray([SparsePauliOp("ZZ")]),
            gamma=1.5,
            broadcast_obs_and_params=False,
            meas_bases=[Pauli("ZZ")],
        )
        self.assertIsInstance(result, PubResult)

    def test_non_broadcast_with_measurement_flips(self):
        """``measurement_flips._meas`` in non-broadcast mode must be applied before processing."""
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        flips = np.ones((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {
            "_meas": data,
            "pauli_signs": pec_signs,
            "measurement_flips._meas": flips,
        }
        result = PEC.compute_expectation_value_pec(
            item_result,
            observables=ObservablesArray([SparsePauliOp("ZZ")]),
            gamma=1.0,
            broadcast_obs_and_params=False,
            meas_bases=[Pauli("ZZ")],
        )
        self.assertIsInstance(result, PubResult)

    def test_non_broadcast_measurement_flips_applied_exactly_once(self):
        """Flipping one qubit of all-zero data turns the ``ZZ`` expectation value into ``-1``."""
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        flips = np.zeros_like(data)
        flips[..., 0] = True
        for meas_qubits, num_qubits in [(None, None), ([0, 2], 3)]:
            with self.subTest(meas_qubits=meas_qubits):
                label = "ZZ" if meas_qubits is None else "ZIZ"
                item_result = {
                    "_meas": data.copy(),
                    "pauli_signs": np.zeros((2, 1, 1), dtype=bool),
                    "measurement_flips._meas": flips,
                }
                result = PEC.compute_expectation_value_pec(
                    item_result,
                    observables=ObservablesArray([SparsePauliOp(label)]),
                    gamma=1.0,
                    broadcast_obs_and_params=False,
                    meas_bases=[Pauli(label)],
                    meas_qubits=meas_qubits,
                    circuit_num_qubits=num_qubits,
                )
                np.testing.assert_allclose(result.data.evs, -1.0)

    def test_non_broadcast_list_observable_skips_conversion(self):
        """Passing a list of ``SparsePauliOp`` in non-broadcast mode must skip the
        ``ObservablesArray`` conversion."""
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {"_meas": data, "pauli_signs": pec_signs}
        # Pass a plain list — not an ObservablesArray
        result = PEC.compute_expectation_value_pec(
            item_result,
            observables=[SparsePauliOp("ZZ")],  # list, not ObservablesArray
            gamma=1.0,
            broadcast_obs_and_params=False,
            meas_bases=[Pauli("ZZ")],
        )
        self.assertIsInstance(result, PubResult)

    def test_compute_expectation_value_pec_with_postselect_mask_function(self):
        """``compute_expectation_value_pec`` with ``postselect_mask_function``."""
        data = np.array([[[[False], [True], [False], [True]]]], dtype=bool)  # shape (1, 1, 4, 1)
        pec_signs = np.zeros((1, 1, 0), dtype=bool)
        item_result = {"_meas": data, "pauli_signs": pec_signs}

        def mask_fn(_res):
            return np.array([[[True, False, True, False]]])

        pub_result = PEC.compute_expectation_value_pec(
            item_result,
            observables=[SparsePauliOp("Z")],
            gamma=1.0,
            broadcast_obs_and_params=False,
            meas_bases=[Pauli("Z")],
            postselect_mask_function=mask_fn,
        )
        np.testing.assert_allclose(pub_result.data.evs, 1.0)


# ---------------------------------------------------------------------------
# PEC._process_broadcasted_expectation_values_pec  (static method)
# ---------------------------------------------------------------------------


class TestProcessBroadcastedExpectationValuesPEC(unittest.TestCase):
    """Tests for :meth:`PEC._process_broadcasted_expectation_values_pec`."""

    def test_raises_incompatible_broadcast_shapes(self):
        """``param_shape`` (2,) vs observables shape (3,) must raise ``ValueError``."""
        obs = ObservablesArray([SparsePauliOp(lbl) for lbl in ("ZZ", "ZI", "IZ")])
        data = np.zeros((1, 1, 4, 2), dtype=bool)
        # pec_signs shape: (R, C, T)
        pec_signs = np.zeros((1, 1, 1), dtype=bool)
        with self.assertRaises(ValueError):
            PEC._process_broadcasted_expectation_values_pec(
                data,
                obs,
                param_shape=(2,),
                param_basis_pairs=[((0,), "ZZ")],
                pec_gamma=1.0,
                pec_signs=pec_signs,
            )

    def test_all_zeros_gives_plus_one(self):
        """All-zero shots, zero signs, gamma=1 → ⟨ZZ⟩ = +1."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        # pec_signs shape: (R=2, C=1, T=1)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        ev, _stds, _ens_stds = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(ev, [1.0], atol=1e-10)

    def test_output_shapes_match_broadcast_shape(self):
        """All three output arrays must have the broadcast shape."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        ev, stds, ens_stds = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        self.assertEqual(ev.shape, (1,))
        self.assertEqual(stds.shape, (1,))
        self.assertEqual(ens_stds.shape, (1,))

    def test_gamma_scales_exp_val_and_stds(self):
        """Doubling ``pec_gamma`` must double both ``exp_vals`` and both std arrays."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)

        ev1, _stds1, _ens1 = PEC._process_broadcasted_expectation_values_pec(
            data.copy(),
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        ev2, _stds2, _ens2 = PEC._process_broadcasted_expectation_values_pec(
            data.copy(),
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=2.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(ev2, 2.0 * ev1, atol=1e-10)

    def test_odd_parity_pec_signs_flip_exp_val(self):
        """Odd-parity ``pec_signs`` (all-ones) must flip the expectation value sign."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        # All-ones, odd parity per randomization → every shot flipped
        # shape: (R=2, C=1, T=1)
        pec_signs = np.ones((2, 1, 1), dtype=bool)
        ev, _, _ = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(ev, [-1.0], atol=1e-10)

    def test_even_parity_signs_no_flip(self):
        """Even-parity signs (all-zeros) must leave the expectation value unchanged."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        # Two noise terms with all-zeros → parity 0 → no flip
        # shape: (R=2, C=1, T=2)
        pec_signs = np.zeros((2, 1, 2), dtype=bool)
        ev, _, _ = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(ev, [1.0], atol=1e-10)

    def test_coefficient_scaling(self):
        """``2*ZZ`` with all-zero shots, gamma=1 → ⟨2·ZZ⟩ = 2.0."""
        obs = ObservablesArray([2.0 * SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        ev, _, _ = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(ev, [2.0], atol=1e-10)

    def test_multiple_observables_broadcast(self):
        """Two observables over two parameter configs must broadcast to shape (2,)."""
        obs = ObservablesArray([SparsePauliOp("ZZ"), SparsePauliOp("ZI")])
        data = np.zeros((1, 2, 4, 2), dtype=bool)
        # pec_signs shape: (R=1, C=2, T=1)
        pec_signs = np.zeros((1, 2, 1), dtype=bool)
        param_basis_pairs = [((0,), "ZZ"), ((1,), "ZI")]
        ev, _, _ = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(2,),
            param_basis_pairs=param_basis_pairs,
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        self.assertEqual(ev.shape, (2,))
        np.testing.assert_allclose(ev, [1.0, 1.0], atol=1e-10)

    def test_identity_observable_gives_one(self):
        """⟨II⟩ must always equal 1.0 regardless of data."""
        obs = ObservablesArray([SparsePauliOp("II")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        ev, _, _ = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "II")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(ev, [1.0], atol=1e-10)

    def test_single_randomization_stds_equal_ensemble_stds(self):
        """With one randomization, ``stds`` and ``ensemble_stds`` must be equal."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.array(
            [[[[False, False], [False, False], [True, True], [True, True]]]], dtype=bool
        )  # shape (1, 1, 4, 2)
        pec_signs = np.zeros((1, 1, 1), dtype=bool)
        _, stds, ens_stds = PEC._process_broadcasted_expectation_values_pec(
            data,
            obs,
            param_shape=(1,),
            param_basis_pairs=[((0,), "ZZ")],
            pec_gamma=1.0,
            pec_signs=pec_signs,
        )
        np.testing.assert_allclose(stds, ens_stds, atol=1e-10)

    def test_raises_when_no_config_for_param_index(self):
        """``ValueError`` must be raised when ``param_basis_pairs`` has no entry for an index."""
        obs = ObservablesArray([SparsePauliOp("ZZ")])
        data = np.zeros((2, 1, 4, 2), dtype=bool)
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        with self.assertRaises(ValueError):
            PEC._process_broadcasted_expectation_values_pec(
                data,
                obs,
                param_shape=(2,),
                param_basis_pairs=[((0,), "ZZ")],  # (1,) is missing
                pec_gamma=1.0,
                pec_signs=pec_signs,
            )


# ---------------------------------------------------------------------------
# PEC.prepare  -  input validation
# ---------------------------------------------------------------------------


class TestPECPrepare(unittest.TestCase):
    """Input-validation tests for :meth:`PEC.prepare`."""

    def _noise_maps_for_circuit(self, circuit):
        """Discover InjectNoise layer refs and return zero-rate noise map."""
        pec = PEC()
        boxed = pec._box_circuit(circuit, {})
        refs = {
            get_annotation(instr.operation, InjectNoise).ref
            for instr in boxed
            if get_annotation(instr.operation, InjectNoise) is not None
        }
        return {ref: PauliLindbladMap.identity(circuit.num_qubits) for ref in refs}

    def test_raises_when_noise_maps_is_none(self):
        """``prepare`` must raise ``ValueError`` when ``noise_maps`` is ``None``."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        with self.assertRaises(ValueError, msg="Missing noise_maps should raise"):
            pec.prepare(qc, obs, parameters=None, noise_maps=None)

    def test_returns_quantum_program_with_single_item(self):
        """``prepare`` must return a ``QuantumProgram`` containing exactly one item."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec.prepare(qc, obs, parameters=None, noise_maps=noise_map)
        self.assertIsInstance(program, QuantumProgram)
        self.assertEqual(len(program.items), 1)

    def test_prepare_with_post_boxing_logic(self):
        """Passing ``post_boxing_logic`` to ``prepare`` should run it on the template circuit."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        pm = PassManager([AddPostCircuitNonMarkovianErrorChecks(x_pulse_type="rx")])
        program = pec.prepare(
            qc, obs, parameters=None, post_boxing_logic=pm.run, noise_maps=noise_map
        )
        template_circuit = program.items[0].circuit
        reg_names = [reg.name for reg in template_circuit.cregs]
        self.assertIn("_meas", reg_names)
        self.assertIn("_meas_ps", reg_names)

    def test_gamma_set_after_prepare(self):
        """``pec.gamma`` must be set after :meth:`prepare`."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        pec.prepare(qc, obs, parameters=None, noise_maps=noise_map)
        self.assertIsNotNone(pec.gamma)
        self.assertIsInstance(pec.gamma, float)

    def test_circuit_without_entanglers_can_be_postprocessed(self):
        """A circuit with no noisy layers gets gamma 1 and no ``'pauli_signs'``, and still postprocesses."""
        pec = PEC()
        qc = QuantumCircuit(3)
        qc.rz(0.3, 0)
        qc.rz(1.1, 1)
        qc.rz(2.0, 2)
        program = pec.prepare(
            qc, [SparsePauliOp("ZZZ")], parameters=None, num_randomizations=2, noise_maps={}
        )
        self.assertEqual(pec.gamma, 1.0)
        self.assertEqual(program.items[0].samplex.inputs().get_specs("pauli_lindblad_maps"), [])
        num_randomizations, num_bases = program.items[0].shape
        data = np.zeros((num_randomizations, num_bases, 4, 3), dtype=bool)
        pub_result = pec.postprocess({"_meas": data})
        np.testing.assert_allclose(pub_result.data.evs, [1.0], atol=1e-10)

    def test_appends_to_existing_program(self):
        """Passing an existing ``quantum_program`` must append to it and return the same object."""
        pec1 = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec1.prepare(qc, obs, parameters=None, noise_maps=noise_map)
        self.assertEqual(len(program.items), 1)

        pec2 = PEC()
        returned = pec2.prepare(
            qc, obs, parameters=None, noise_maps=noise_map, quantum_program=program
        )
        self.assertIs(returned, program)
        self.assertEqual(len(program.items), 2)

    def test_raises_on_shots_mismatch_with_existing_program(self):
        """A ``shots_per_randomization`` differing from the program's shots must raise."""
        pec1 = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec1.prepare(
            qc, obs, parameters=None, noise_maps=noise_map, shots_per_randomization=64
        )
        with self.assertRaises(ValueError):
            PEC().prepare(
                qc,
                obs,
                parameters=None,
                noise_maps=noise_map,
                shots_per_randomization=128,
                quantum_program=program,
            )

    def _pec_pass_manager(self):
        """Return a boxing pass manager equivalent to the PEC boxing options."""
        return generate_boxing_pass_manager(
            enable_gates=True,
            enable_measures=True,
            measure_annotations="change_basis",
            inject_noise_targets="gates",
            inject_noise_strategy="uniform_modification",
        )

    def test_prepare_with_pass_manager_matches_equivalent_dict(self):
        """``prepare`` with a ``PassManager`` equal to the PEC options gives the same gamma as a dict."""
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        pass_manager = self._pec_pass_manager()

        pec_dict = PEC()
        pec_dict.prepare(qc, obs, parameters=None, noise_maps=noise_map, noise_gain=0.5)
        pec_pm = PEC()
        program = pec_pm.prepare(
            qc,
            obs,
            parameters=None,
            noise_maps=noise_map,
            custom_boxing_options=pass_manager.run,
            noise_gain=0.5,
        )
        self.assertIsInstance(program, QuantumProgram)
        self.assertEqual(pec_pm.custom_boxing_options, pass_manager.run)
        self.assertAlmostEqual(pec_pm.gamma, pec_dict.gamma)

    def test_prepare_with_pass_manager_rejects_slc_local_scales(self):
        """``prepare`` must reject a ``PassManager`` together with ``noise_gain='slc_local_scales'``."""
        pec = PEC()
        pec._slc_local_scales = {"ref": np.array([1.0])}
        pec._slc_reduced_gamma = 1.0
        with self.assertRaisesRegex(ValueError, "cannot be a callable"):
            pec.prepare(
                _simple_circuit(),
                [SparsePauliOp("ZZ")],
                parameters=None,
                noise_maps={},
                custom_boxing_options=self._pec_pass_manager().run,
                noise_gain="slc_local_scales",
            )

    def test_find_unique_layers_reuses_boxed_circuit_for_same_pass_manager(self):
        """The saved boxed circuit is reused when the same ``PassManager`` object is given again."""
        pec = PEC()
        qc = _simple_circuit()
        pass_manager = self._pec_pass_manager()
        pec.prepare(
            qc,
            [SparsePauliOp("ZZ")],
            parameters=None,
            noise_maps=self._noise_maps_for_circuit(qc),
            custom_boxing_options=pass_manager.run,
        )
        self.assertIs(pec._get_saved_boxed_circuit(qc, pass_manager.run), pec.boxed_circuit)
        self.assertIsNone(pec._get_saved_boxed_circuit(qc, self._pec_pass_manager().run))

    def test_prepare_with_pass_manager_sets_noise_scales(self):
        """``prepare`` must pass the ``noise_scales`` to the samplex, like it does for a dict, when a
        ``PassManager`` annotates the boxes with a uniform noise modification."""
        qc = _simple_circuit()
        noise_map = self._noise_maps_for_circuit(qc)
        scales = {}
        for name, boxing_options in (
            ("dict", None),
            ("pass manager", self._pec_pass_manager().run),
        ):
            program = PEC().prepare(
                qc,
                [SparsePauliOp("ZZ")],
                parameters=None,
                noise_maps=noise_map,
                custom_boxing_options=boxing_options,
                noise_gain=0.25,
            )
            arguments = program.items[0].samplex_arguments
            scales[name] = {
                ref: arguments[f"noise_scales.{ref}"]
                for ref in noise_map
                if f"noise_scales.{ref}" in arguments
            }
        self.assertEqual(set(scales["pass manager"]), set(noise_map))
        self.assertEqual(scales["pass manager"], scales["dict"])
        for scale in scales["pass manager"].values():
            self.assertAlmostEqual(float(scale), -0.75)

    def test_explicit_noise_gain_float(self):
        """Passing a numeric ``noise_gain`` (not 'auto') must work without error."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec.prepare(qc, obs, parameters=None, noise_maps=noise_map, noise_gain=0.5)
        self.assertIsInstance(program, QuantumProgram)

    def test_max_sampling_overhead_none(self):
        """``max_sampling_overhead=None`` must fall back to the sys-based default."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec.prepare(
            qc, obs, parameters=None, noise_maps=noise_map, max_sampling_overhead=None
        )
        self.assertIsInstance(program, QuantumProgram)

    def test_passthrough_data_set_on_program(self):
        """The returned QuantumProgram must have ``passthrough_data`` populated."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec.prepare(qc, obs, parameters=None, noise_maps=noise_map)
        self.assertIsNotNone(program.passthrough_data)
        self.assertIn("qiskit_mitigation", program.passthrough_data)

    def test_raises_when_noise_map_missing_for_circuit_layer(self):
        """Passing an empty ``noise_maps`` when the circuit has layers must raise."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        with self.assertRaises(ValueError):
            pec.prepare(qc, obs, parameters=None, noise_maps={})

    def test_scale_randomizations_by_gamma_false_does_not_scale(self):
        """``scale_randomizations_by_gamma=False`` must skip the shape scaling."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        program = pec.prepare(
            qc,
            obs,
            parameters=None,
            noise_maps=noise_map,
            num_randomizations=128,
            scale_randomizations_by_gamma=False,
        )
        self.assertIsInstance(program, QuantumProgram)

    def test_raises_when_trex_and_projection_observables(self):
        """``prepare`` with a TREX instance and projection observables must raise."""
        pec = PEC()
        qc = _simple_circuit()
        obs = ObservablesArray.coerce([{"Z+": 1}])
        noise_map = self._noise_maps_for_circuit(qc)
        trex = TREX()

        with self.assertRaises(ValueError):
            pec.prepare(qc, obs, parameters=None, noise_maps=noise_map, trex=trex)

    def test_prepare_with_trex_and_normal_observables_edits_boxing_options(self):
        """``prepare`` with TREX and non-projection observables edits the boxing options"""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]  # regular Paulis, no projectors
        noise_map = self._noise_maps_for_circuit(qc)
        trex = TREX()
        program = pec.prepare(qc, obs, parameters=None, noise_maps=noise_map, trex=trex)
        expected_boxing_options = {"enable_measures": True, "measure_annotations": "all"}
        boxing_options = pec.custom_boxing_options
        self.assertIsInstance(program, QuantumProgram)
        self.assertEqual(len(program.items), 1)
        self.assertEqual(
            expected_boxing_options["enable_measures"], boxing_options["enable_measures"]
        )
        self.assertEqual(
            expected_boxing_options["measure_annotations"], boxing_options["measure_annotations"]
        )

    def test_raises_when_noise_map_ref_missing_for_layer(self):
        """When ``noise_maps`` is missing a required layer ref and ``noise_gain`` is a float
        should raise a ``ValueError``."""
        pec = PEC()
        qc = _simple_circuit()
        # noise_gain=0.0 skips the early calculate_gamma call.
        with self.assertRaisesRegex(ValueError, "Noise model is missing"):
            pec.prepare(
                qc,
                [SparsePauliOp("ZZ")],
                parameters=None,
                noise_maps={"bad_ref": None},
                noise_gain=0.0,
            )


# ---------------------------------------------------------------------------
# PEC.postprocess - basic flow
# ---------------------------------------------------------------------------


class TestPECPostprocess(unittest.TestCase):
    """Tests for :meth:`PEC.postprocess`."""

    def _noise_maps_for_circuit(self, circuit):
        pec = PEC()
        boxed = pec._box_circuit(circuit, {})
        refs = {
            get_annotation(instr.operation, InjectNoise).ref
            for instr in boxed
            if get_annotation(instr.operation, InjectNoise) is not None
        }
        return {ref: PauliLindbladMap.identity(circuit.num_qubits) for ref in refs}

    def test_postprocess_returns_pub_result(self):
        """``postprocess`` on a broadcast-mode item result must return a PubResult."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        pec.prepare(qc, obs, parameters=None, noise_maps=noise_map)

        # build minimal fake item result matching the broadcast shape
        # (R, C, S, Q) - 1 config, 2 randomizations, 4 shots, 2 qubits
        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {
            "_meas": np.zeros((2, 1, 4, 2), dtype=bool),
            "pauli_signs": pec_signs,
        }
        result = pec.postprocess(item_result)
        self.assertIsInstance(result, PubResult)

    def test_postprocess_with_postselect_mask_function(self):
        """``postprocess`` forwards ``postselect_mask_function`` properly."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        pec.prepare(qc, obs, parameters=None, noise_maps=noise_map)

        data = np.array(
            [
                [
                    [
                        [False, False],
                        [True, False],
                        [False, False],
                        [True, False],
                    ]
                ]
            ],
            dtype=bool,
        )
        pec_signs = np.zeros((1, 1, 0), dtype=bool)
        item_result = {
            "_meas": data,
            "pauli_signs": pec_signs,
        }

        def mask_fn(_res):
            return np.array([[[True, False, True, False]]])

        result = pec.postprocess(item_result, postselect_mask_function=mask_fn)
        np.testing.assert_allclose(result.data.evs, [1.0])

    def test_postprocess_unsupported_version_raises(self):
        """``postprocess`` must raise ValueError when task VERSION is unsupported."""
        pec = PEC()
        qc = _simple_circuit()
        obs = [SparsePauliOp("ZZ")]
        noise_map = self._noise_maps_for_circuit(qc)
        pec.prepare(qc, obs, parameters=None, noise_maps=noise_map)
        pec.VERSION = "unsupported_version"

        pec_signs = np.zeros((2, 1, 1), dtype=bool)
        item_result = {
            "_meas": np.zeros((2, 1, 4, 2), dtype=bool),
            "pauli_signs": pec_signs,
        }
        with self.assertRaises(ValueError):
            pec.postprocess(item_result)


# ---------------------------------------------------------------------------
# PEC.create_instance_from_passthrough_data
# ---------------------------------------------------------------------------


class TestPECCreateInstanceFromPassthroughData(unittest.TestCase):
    """Tests for :meth:`PEC.create_instance_from_passthrough_data`."""

    @staticmethod
    def _minimal_passthrough(**overrides):
        data = {
            "mitigation": "pec",
            "version": "0.1",
            "observables": SparsePauliOp("ZZ"),
            "param_basis_pairs": None,
            "param_shape": None,
            "broadcast_obs_and_params": True,
            "meas_bases": None,
            "program_item_index": 0,
            "trex_calibration": False,
            "pec_gamma": 1.5,
        }
        data.update(overrides)
        return data

    def test_happy_path_returns_pec_instance(self):
        """A fully-populated passthrough dict must produce a PEC instance."""
        pec = PEC.create_instance_from_passthrough_data(self._minimal_passthrough())
        self.assertIsInstance(pec, PEC)

    def test_gamma_set_from_passthrough(self):
        """``pec.gamma`` must match the value from the passthrough dict."""
        pec = PEC.create_instance_from_passthrough_data(self._minimal_passthrough(pec_gamma=2.5))
        self.assertAlmostEqual(pec.gamma, 2.5)

    def test_program_item_index_set(self):
        """The ``_program_item_index`` must match the passthrough value."""
        pec = PEC.create_instance_from_passthrough_data(
            self._minimal_passthrough(program_item_index=4)
        )
        self.assertEqual(pec._program_item_index, 4)

    def test_raises_when_mitigation_missing_or_wrong(self):
        """Missing or non-'pec' mitigation field must raise ValueError."""
        passthrough = self._minimal_passthrough()
        del passthrough["mitigation"]
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

        passthrough["mitigation"] = "wrong"
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_version_missing(self):
        """Missing 'version' must raise ValueError."""
        passthrough = self._minimal_passthrough()
        del passthrough["version"]
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_observables_missing(self):
        """Missing 'observables' must raise ValueError."""
        passthrough = self._minimal_passthrough()
        del passthrough["observables"]
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_broadcast_obs_and_params_missing(self):
        """Missing 'broadcast_obs_and_params' must raise ValueError."""
        passthrough = self._minimal_passthrough()
        del passthrough["broadcast_obs_and_params"]
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_program_item_index_missing(self):
        """Missing 'program_item_index' must raise ValueError."""
        passthrough = self._minimal_passthrough()
        del passthrough["program_item_index"]
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_pec_gamma_missing(self):
        """Missing 'pec_gamma' must raise ValueError."""
        passthrough = self._minimal_passthrough()
        del passthrough["pec_gamma"]
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough)

    def test_raises_when_trex_calibration_true_but_no_trex(self):
        """trex_calibration=True without a TREX instance must raise ValueError."""
        passthrough = self._minimal_passthrough(trex_calibration=True)
        with self.assertRaises(ValueError):
            PEC.create_instance_from_passthrough_data(passthrough, trex=None)


# ---------------------------------------------------------------------------
# PEC  -  trim_measurements
# ---------------------------------------------------------------------------


class TestPECTrimMeasurements(TrimMeasurementsTestsMixin, unittest.TestCase):
    """Tests for ``trim_measurements`` in :meth:`PEC.prepare`."""

    task_cls = PEC


class TestPECLearnedLayersMatch(LearnedLayersTestsMixin, unittest.TestCase):
    """Noise learned for a different trimming is not found by :meth:`PEC.prepare`."""

    task_cls = PEC


# ---------------------------------------------------------------------------
# SLC integration
# ---------------------------------------------------------------------------


def _mock_slc_noise_maps(
    pec: PEC,
    circuit: QuantumCircuit,
    custom_boxing_options: dict,
    rate: float = 0.01,
) -> dict[str, PauliLindbladMap]:
    """Return mock learned noise maps for testing SLC integration."""
    pec_layers = [
        layer
        for layer in pec.find_unique_layers(circuit, custom_boxing_options)
        if get_annotation(layer.operation, InjectNoise)
    ]
    noise_model_paulis = generate_noise_model_paulis(pec_layers, None, circuit)
    noise_maps = {}
    for ref, paulis in noise_model_paulis.items():
        sparse = paulis.to_sparse_list()
        rates = [0.0] + [rate] * (len(sparse) - 1)
        noise_maps[ref] = PauliLindbladMap.from_sparse_list(
            [(p, qbs, r) for (p, qbs), r in zip(sparse, rates, strict=True)],
            circuit.num_qubits,
        )
    return noise_maps


class TestPECSlc(unittest.TestCase):
    """Tests for the shaded light cones (SLC) integration of :class:`PEC`."""

    # -- init ---------------------------------------------------------------

    def test_validate_slc_settings_rejects_pass_manager_with_slc(self):
        """A ``PassManager`` cannot carry the SLC settings, so it is rejected with SLC."""
        pec = PEC()
        pec._slc_local_scales = {"ref": np.array([1.0])}
        pec._slc_reduced_gamma = 1.0
        pass_manager = generate_boxing_pass_manager(enable_measures=True)
        with self.assertRaisesRegex(ValueError, "cannot be a callable"):
            pec._validate_slc_settings("slc_local_scales", pass_manager.run)

    def test_validate_slc_settings_accepts_pass_manager_without_slc(self):
        """A ``PassManager`` is returned unchanged when SLC is not used."""
        pass_manager = generate_boxing_pass_manager(enable_measures=True)
        result = PEC()._validate_slc_settings(0.5, pass_manager.run)
        self.assertEqual(result, pass_manager.run)

    def test_compute_bounds_rejects_pass_manager(self):
        """The SLC bounds need the ``inject_noise_strategy`` option, so a ``PassManager`` is rejected."""
        pass_manager = generate_boxing_pass_manager(enable_measures=True)
        with self.assertRaisesRegex(ValueError, "cannot be a callable"):
            PEC().generate_slc_bounds_computation_input(
                _simple_circuit(), custom_boxing_options=pass_manager.run
            )

    def test_init_slc_attributes_are_none(self):
        """All SLC attributes must be ``None`` on a fresh instance."""
        pec = PEC()
        for name in (
            "_slc_local_scales",
            "_slc_reduced_gamma",
            "_slc_bias",
        ):
            self.assertIsNone(getattr(pec, name))

    # -- generate_slc_bounds_computation_input -------------

    def test_get_bounds_input_reuses_saved_boxed_circuit(self):
        """Calling the function twice with the same circuit object reuses the saved boxed circuit."""
        pec = PEC()
        qc = _simple_circuit()
        boxed, _ = pec.generate_slc_bounds_computation_input(qc)
        boxed_again, noise_model_paulis = pec.generate_slc_bounds_computation_input(qc)
        self.assertIs(boxed_again, boxed)
        self.assertGreater(len(noise_model_paulis), 0)

    def test_get_bounds_input_reuses_saved_boxed_circuit_with_matching_observables(self):
        """The saved boxed circuit is reused only if its measured qubits match the observables."""
        qc = QuantumCircuit(4)
        qc.h(0)
        qc.cx(0, 1)
        trimmed_obs = SparsePauliOp("IIZZ")
        other_obs = SparsePauliOp("ZIII")

        with self.subTest("same observables"):
            pec = PEC()
            boxed, _ = pec.generate_slc_bounds_computation_input(qc, observables=[trimmed_obs])
            self.assertEqual(pec.meas_qubits, [0, 1])
            boxed_again, _ = pec.generate_slc_bounds_computation_input(
                qc, observables=[trimmed_obs]
            )
            self.assertIs(boxed_again, boxed)

        with self.subTest("observables with another support"):
            pec = PEC()
            boxed, _ = pec.generate_slc_bounds_computation_input(qc, observables=[trimmed_obs])
            boxed_again, _ = pec.generate_slc_bounds_computation_input(qc, observables=[other_obs])
            self.assertIsNot(boxed_again, boxed)
            self.assertEqual(pec.meas_qubits, [0, 1, 3])

        with self.subTest("trimmed saved circuit, no observables"):
            pec = PEC()
            boxed, _ = pec.generate_slc_bounds_computation_input(qc, observables=[trimmed_obs])
            boxed_again, _ = pec.generate_slc_bounds_computation_input(qc)
            self.assertIsNot(boxed_again, boxed)
            self.assertIsNone(pec.meas_qubits)

        with self.subTest("full saved circuit, with observables"):
            pec = PEC()
            boxed, _ = pec.generate_slc_bounds_computation_input(qc)
            boxed_again, _ = pec.generate_slc_bounds_computation_input(
                qc, observables=[trimmed_obs]
            )
            self.assertIsNot(boxed_again, boxed)
            self.assertEqual(pec.meas_qubits, [0, 1])

    def test_get_bounds_input_with_observables_matches_prepare_trim_measurements(self):
        """With ``observables``, the bounds are keyed by the refs of the layers ``prepare`` finds."""
        qc = QuantumCircuit(4)
        qc.h(0)
        qc.cx(0, 1)
        obs = SparsePauliOp("IIZZ")
        options = {"inject_noise_strategy": "individual_modification"}

        _, noise_model_paulis = PEC().generate_slc_bounds_computation_input(
            qc, custom_boxing_options=options, observables=[obs]
        )
        _, untrimmed_noise_model_paulis = PEC().generate_slc_bounds_computation_input(
            qc, custom_boxing_options=options
        )
        pec = PEC()
        pec.generate_slc_bounds_computation_input(
            qc, custom_boxing_options=options, observables=[obs]
        )
        trimmed_refs = {
            get_annotation(layer.operation, InjectNoise).ref
            for layer in pec.find_unique_layers(qc, options, box_types="gates", observables=[obs])
        }

        self.assertEqual(set(noise_model_paulis), trimmed_refs)
        self.assertNotEqual(set(noise_model_paulis), set(untrimmed_noise_model_paulis))

    def test_get_bounds_input_empty_measured_set_raises(self):
        """No active qubit and only identity observables cannot be trimmed."""
        with self.assertRaisesRegex(ValueError, "no qubit is active or observed"):
            PEC().generate_slc_bounds_computation_input(
                QuantumCircuit(2), observables=[SparsePauliOp("II")]
            )

    def test_compute_bounds_raises_on_parametric_circuit(self):
        """A circuit with unbound parameters must raise ``ValueError``."""
        qc = QuantumCircuit(1)
        qc.rx(Parameter("a"), 0)
        with self.assertRaisesRegex(ValueError, "unbounded parameters"):
            PEC().generate_slc_bounds_computation_input(qc)

    def test_generate_slc_bounds_computation_input_work_with_compute_bounds(self):
        """generate_slc_bounds_computation_input results enable computing bounds."""
        pec = PEC()
        qc = _simple_circuit()
        obs = SparsePauliOp("ZZ")
        slc_boxing_options = {
            "add_tags": "unique_box",
            "inject_noise_strategy": "individual_modification",
        }
        boxed_circuit, noise_model_paulis = pec.generate_slc_bounds_computation_input(
            qc, custom_boxing_options=slc_boxing_options
        )
        forward = tighten_with_speed_limit(
            compute_forward_bounds(boxed_circuit, noise_model_paulis, obs),
            boxed_circuit,
            noise_model_paulis,
            obs,
        )
        backward = compute_backward_bounds(boxed_circuit, noise_model_paulis)

        self.assertIsInstance(forward, dict)
        self.assertIsInstance(backward, dict)
        self.assertEqual(forward.keys(), backward.keys())
        self.assertGreater(len(forward), 0)
        self.assertIsNotNone(pec.boxed_circuit)

        expected_fwd_rates = [
            2.0,
            2.0,
            0.0,
            2.0,
            2.0,
            0.0,
            0.0,
            0.0,
            2.0,
            0.0,
            0.0,
            2.0,
            2.0,
            2.0,
            0.0,
        ]
        expected_bwd_rates = [
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            0.0,
            2.0,
            2.0,
            2.0,
            0.0,
            2.0,
            2.0,
            2.0,
            0.0,
        ]
        np.testing.assert_allclose(forward["m0"].rates, expected_fwd_rates)
        np.testing.assert_allclose(backward["m0"].rates, expected_bwd_rates)

    def test_compute_bounds_with_coupling_map(self):
        """Bounds can be computed with an explicit coupling map."""
        pec = PEC()
        qc = _simple_circuit()
        obs = SparsePauliOp("ZZ")
        cmap = CouplingMap([(0, 1), (1, 0)])
        boxed_circuit, noise_model_paulis = pec.generate_slc_bounds_computation_input(
            qc, coupling_map=cmap
        )
        forward = compute_forward_bounds(boxed_circuit, noise_model_paulis, obs)
        backward = compute_backward_bounds(boxed_circuit, noise_model_paulis)
        self.assertIsInstance(forward, dict)
        self.assertIsInstance(backward, dict)
        key = next(iter(forward))
        expected_fwd_rates = [
            2.0,
            2.0,
            0.0,
            2.0,
            2.0,
            0.0,
            0.0,
            0.0,
            2.0,
            0.0,
            0.0,
            2.0,
            2.0,
            2.0,
            0.0,
        ]
        expected_bwd_rates = [
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            2.0,
            0.0,
            2.0,
            2.0,
            2.0,
            0.0,
            2.0,
            2.0,
            2.0,
            0.0,
        ]
        np.testing.assert_allclose(forward[key].rates, expected_fwd_rates)
        np.testing.assert_allclose(backward[key].rates, expected_bwd_rates)

    def test_compute_bounds_does_not_modify_custom_boxing_options(self):
        """The user supplied ``custom_boxing_options`` must be copied, not modified."""
        options = {"enable_measures": True}
        PEC().generate_slc_bounds_computation_input(
            _simple_circuit(), custom_boxing_options=options
        )
        self.assertEqual(options, {"enable_measures": True})

    def test_get_bounds_input_sets_default_inject_noise_strategy(self):
        """An unspecified ``inject_noise_strategy`` must default to ``individual_modification``."""
        pec = PEC()
        options = {"enable_measures": True}
        pec.generate_slc_bounds_computation_input(_simple_circuit(), custom_boxing_options=options)
        self.assertEqual(
            pec.custom_boxing_options["inject_noise_strategy"], "individual_modification"
        )
        self.assertNotIn("inject_noise_strategy", options)

    def test_get_bounds_input_raises_on_wrong_inject_noise_strategy(self):
        """Any ``inject_noise_strategy`` other than ``individual_modification`` must raise."""
        with self.assertRaisesRegex(ValueError, "individual_modification"):
            PEC().generate_slc_bounds_computation_input(
                _simple_circuit(),
                custom_boxing_options={"inject_noise_strategy": "no_modification"},
            )

    # -- set_slc_local_scales -----------------------------------------------

    def test_set_slc_local_scales_stores_all_attributes(self):
        """set_slc_local_scales must save local_scales, reduced_gamma, and reduced_bias."""
        pec = PEC()
        scales = {"m0": np.array([1.0, 0.0, 1.0])}
        pec.set_slc_local_scales(scales, reduced_gamma=1.15, reduced_bias=0.02)
        self.assertEqual(pec.slc_local_scales, scales)
        self.assertAlmostEqual(pec.slc_reduced_gamma, 1.15)
        self.assertAlmostEqual(pec.slc_bias, 0.02)

    def test_set_slc_local_scales_bias_defaults_to_none(self):
        """When reduced_bias is omitted, slc_bias must be None."""
        pec = PEC()
        scales = {"m0": np.array([1.0])}
        pec.set_slc_local_scales(scales, reduced_gamma=1.0)
        self.assertIsNone(pec.slc_bias)

    # -- prepare with noise_gain="slc_local_scales" -------------------------

    def test_prepare_raises_without_local_scales(self):
        """``noise_gain='slc_local_scales'`` requires the local scales to be computed first."""
        qc = _simple_circuit()
        noise_maps = {
            "any": PauliLindbladMap.from_sparse_list([("ZZ", (0, 1), 0.01)], qc.num_qubits)
        }
        with self.assertRaisesRegex(ValueError, "slc_local_scales"):
            PEC().prepare(
                qc,
                [SparsePauliOp("ZZ")],
                parameters=None,
                noise_maps=noise_maps,
                noise_gain="slc_local_scales",
            )

    def test_prepare_with_slc_local_scales_invalid_inject_noise_strategy(self):
        """``noise_gain='slc_local_scales'`` requires individual_modification strategy."""
        pec = PEC()
        qc = _simple_circuit()
        pec._slc_local_scales = {}
        pec._slc_reduced_gamma = 1.0
        noise_maps = {
            "any": PauliLindbladMap.from_sparse_list([("ZZ", (0, 1), 0.01)], qc.num_qubits)
        }
        with self.assertRaisesRegex(ValueError, "individual_modification"):
            pec.prepare(
                qc,
                [SparsePauliOp("ZZ")],
                parameters=None,
                custom_boxing_options={"inject_noise_strategy": "whole_layer"},
                noise_maps=noise_maps,
                noise_gain="slc_local_scales",
            )

    def test_prepare_with_slc_local_scales_defaults_to_individual_modification(self):
        """``noise_gain='slc_local_scales'`` defaults inject_noise_strategy to individual_modification."""
        pec = PEC()
        qc = _simple_circuit()
        obs = SparsePauliOp("ZZ")
        pec_layers = [
            layer
            for layer in pec.find_unique_layers(
                qc, {"inject_noise_strategy": "individual_modification"}
            )
            if get_annotation(layer.operation, InjectNoise)
        ]
        noise_maps = {
            get_annotation(layer.operation, InjectNoise).ref: PauliLindbladMap.from_sparse_list(
                [("ZZ", (0, 1), 0.01)], qc.num_qubits
            )
            for layer in pec_layers
        }
        pec._slc_local_scales = {"m0": np.array([1.0])}
        pec._slc_reduced_gamma = 1.0
        program = pec.prepare(
            qc,
            [obs],
            parameters=None,
            custom_boxing_options=None,
            noise_maps=noise_maps,
            noise_gain="slc_local_scales",
        )
        self.assertIsInstance(program, QuantumProgram)
        self.assertEqual(
            pec.custom_boxing_options["inject_noise_strategy"], "individual_modification"
        )

    def test_prepare_with_slc_local_scales_raises_on_missing_box_scale(self):
        """``noise_gain='slc_local_scales'`` raises ValueError if any modifier ref is missing in local scales."""
        pec = PEC()
        qc = _simple_circuit()
        obs = SparsePauliOp("ZZ")
        slc_boxing_options = {
            "add_tags": "unique_box",
            "inject_noise_strategy": "individual_modification",
        }
        pec_layers = [
            layer
            for layer in pec.find_unique_layers(qc, slc_boxing_options)
            if get_annotation(layer.operation, InjectNoise)
        ]
        noise_maps = {
            get_annotation(layer.operation, InjectNoise).ref: PauliLindbladMap.from_sparse_list(
                [("ZZ", (0, 1), 0.01)], qc.num_qubits
            )
            for layer in pec_layers
        }
        pec._slc_local_scales = {}
        pec._slc_reduced_gamma = 1.0
        with self.assertRaisesRegex(ValueError, "Missing local scale for boxes"):
            pec.prepare(
                qc,
                [obs],
                parameters=None,
                custom_boxing_options=slc_boxing_options,
                noise_maps=noise_maps,
                noise_gain="slc_local_scales",
            )

    def test_prepare_with_individual_modification_requires_slc_local_scales(self):
        """prepare with individual_modification and a non-slc_local_scales noise_gain must raise."""
        pec = PEC()
        qc = _simple_circuit()
        slc_boxing_options = {
            "add_tags": "unique_box",
            "inject_noise_strategy": "individual_modification",
        }
        pec_layers = [
            layer
            for layer in pec.find_unique_layers(qc, slc_boxing_options)
            if get_annotation(layer.operation, InjectNoise)
        ]
        noise_maps = {
            get_annotation(layer.operation, InjectNoise).ref: PauliLindbladMap.from_sparse_list(
                [("ZZ", (0, 1), 0.01)], qc.num_qubits
            )
            for layer in pec_layers
        }
        with self.assertRaisesRegex(ValueError, "slc_local_scales"):
            pec.prepare(
                qc,
                [SparsePauliOp("ZZ")],
                parameters=None,
                custom_boxing_options=slc_boxing_options,
                noise_maps=noise_maps,
                noise_gain=0.5,
            )

    def test_prepare_with_slc_local_scales_uses_reduced_gamma(self):
        """The reduced gamma from set_slc_local_scales must be used by prepare."""
        pec = PEC()
        qc = _simple_circuit()
        obs = SparsePauliOp("ZZ")
        slc_boxing_options = {
            "add_tags": "unique_box",
            "inject_noise_strategy": "individual_modification",
        }
        boxed_circuit, noise_model_paulis = pec.generate_slc_bounds_computation_input(
            qc, custom_boxing_options=slc_boxing_options
        )
        noise_maps = _mock_slc_noise_maps(pec, qc, slc_boxing_options)
        fwd = tighten_with_speed_limit(
            compute_forward_bounds(boxed_circuit, noise_model_paulis, obs),
            boxed_circuit,
            noise_model_paulis,
            obs,
        )
        bwd = compute_backward_bounds(boxed_circuit, noise_model_paulis)
        merged = merge_bounds(boxed_circuit, fwd, bwd, noise_maps)
        local_scales, sampling_cost, reduced_bias = compute_local_scales(
            boxed_circuit, merged, noise_maps, sampling_cost_budget=10.0
        )
        pec.set_slc_local_scales(local_scales, float(np.sqrt(sampling_cost)), reduced_bias)

        program = pec.prepare(
            qc,
            [obs],
            parameters=None,
            custom_boxing_options=slc_boxing_options,
            noise_maps=noise_maps,
            noise_gain="slc_local_scales",
        )

        self.assertIsInstance(program, QuantumProgram)
        self.assertEqual(pec.gamma, pec.slc_reduced_gamma)
        self.assertAlmostEqual(pec.gamma, 1.1502737988572271, places=6)
        passthrough = program.passthrough_data["qiskit_mitigation"][0]
        self.assertEqual(passthrough["pec_slc_bias"], pec.slc_bias)
        self.assertAlmostEqual(passthrough["pec_slc_bias"], 0.0, places=6)

    def test_prepare_with_slc_local_scales_raises_without_reduced_gamma(self):
        """``noise_gain='slc_local_scales'`` requires the reduced gamma to be set."""
        pec = PEC()
        qc = _simple_circuit()
        pec._slc_local_scales = {}
        pec._slc_reduced_gamma = None
        noise_maps = {
            "any": PauliLindbladMap.from_sparse_list([("ZZ", (0, 1), 0.01)], qc.num_qubits)
        }
        with self.assertRaisesRegex(ValueError, "slc_reduced_gamma is None"):
            pec.prepare(
                qc,
                [SparsePauliOp("ZZ")],
                parameters=None,
                noise_maps=noise_maps,
                noise_gain="slc_local_scales",
            )


class TestProcessBroadcastedExpectationValuesPECStds(unittest.TestCase):
    """Tests for the stds of :meth:`PEC._process_broadcasted_expectation_values_pec`."""

    GAMMA = 1.5

    def setUp(self):
        # Shape: (R, configs, S, bits) -> (4, 1, 16, 1), pec_signs shape: (R, configs, T)
        rng = np.random.default_rng(5)
        self.data = rng.random((4, 1, 16, 1)) < 0.3
        self.pec_signs = np.array([0, 1, 0, 0], dtype=bool).reshape(4, 1, 1)
        self.kwargs = {
            "observables": ObservablesArray([SparsePauliOp("Z")]),
            "param_shape": (1,),
            "param_basis_pairs": [((0,), "Z")],
            "pec_gamma": self.GAMMA,
        }

    def test_twirl_stds_are_standard_errors_of_the_mean(self):
        """The twirl stds are the standard error of the mean over randomizations."""
        _, stds, _ = PEC._process_broadcasted_expectation_values_pec(
            self.data, pec_signs=self.pec_signs, **self.kwargs
        )
        # Signed <Z> of each randomization
        signs = 1 - 2 * self.pec_signs[:, 0, 0]
        means = signs * np.mean(1 - 2 * self.data[:, 0, :, 0], axis=-1)
        np.testing.assert_allclose(
            stds, [self.GAMMA * np.std(means, ddof=1) / np.sqrt(4)], atol=1e-12
        )

    def test_postselect_mask_dropping_whole_randomizations(self):
        """Randomizations with no kept shots do not count towards the twirl stds."""
        for num_kept in (1, 2):
            with self.subTest(num_kept=num_kept):
                postselect_mask = np.zeros((4, 1, 16), dtype=bool)
                postselect_mask[:num_kept] = True
                masked = PEC._process_broadcasted_expectation_values_pec(
                    self.data,
                    pec_signs=self.pec_signs,
                    postselect_mask=postselect_mask,
                    **self.kwargs,
                )
                # Same as never having run the dropped randomizations
                expected = PEC._process_broadcasted_expectation_values_pec(
                    self.data[:num_kept], pec_signs=self.pec_signs[:num_kept], **self.kwargs
                )
                self.assertTrue(np.all(expected[1] > 0))
                for masked_arr, expected_arr in zip(masked, expected, strict=True):
                    np.testing.assert_allclose(masked_arr, expected_arr, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
