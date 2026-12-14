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

"""Executor-based expectation value calculation using Twirled Readout Error eXtinction (TREX) mitigation method."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from qiskit.circuit import ClassicalRegister, QuantumCircuit
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.quantum_info import (
    Pauli,
    PauliLindbladMap,
    QubitSparsePauli,
    SparsePauliOp,
)
from samplomatic import build
from samplomatic.quantum_program import QuantumProgram, QuantumProgramResult, SamplexItem
from samplomatic.transpiler import generate_boxing_pass_manager

from qiskit_mitigation.utils.custom_boxing import _run_custom_boxing


class TREX:
    """Mitigates readout errors in expectation values using the Twirled Readout Error eXtinction (TREX) method.

    The class enables adding a readout error calibration item to a QuantumProgram shared by one
    or more mitigation tasks, that can be executed on hardware using the Executor. The
    calibration results are post processed into a measurement noise model, which is used to
    calculate scale factors that correct the expectation values computed by the connected
    mitigation tasks.
    """

    VERSION = "0.2"

    def __init__(self):
        """Instantiate a TREX task."""
        self.tasks = []
        self.noise_model = None
        self.boxed_circuit = None
        self._program_item_index: int | None = None

    @property
    def program_item_index(self) -> int | None:
        """The index of the TREX calibration item in the quantum program.

        ``None`` if :meth:`prepare` has not been called yet.
        """
        return self._program_item_index

    @staticmethod
    def _edit_boxing_options(
        boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None,
    ) -> dict | Callable[[QuantumCircuit], QuantumCircuit]:
        """Add the boxing options that a task needs in order to use TREX.

        Measurements are enabled and annotated for all qubits. The given dict is not modified.
        A callable is returned unchanged, since it replaces the boxing options and cannot be edited.

        Args:
            boxing_options: The boxing options of a mitigation task. If ``None``, the TREX
                boxing options only are returned.

        Returns:
            A new dict with the boxing options, including the options required by TREX, or the
            given custom boxing function.

        Raises:
            ValueError: If ``boxing_options["enable_measures"]`` is ``False``.
        """
        if boxing_options is not None and not isinstance(boxing_options, dict):
            return boxing_options
        if boxing_options is None:
            return {"enable_measures": True, "measure_annotations": "all"}
        edited_boxing_options = boxing_options.copy()
        if "enable_measures" not in boxing_options:
            edited_boxing_options["enable_measures"] = True
            edited_boxing_options["measure_annotations"] = "all"
            return edited_boxing_options
        if not edited_boxing_options["enable_measures"]:
            raise ValueError('boxing_options["enable_measures"] may not be False.')
        if (
            "measure_annotations" in edited_boxing_options
            and edited_boxing_options["measure_annotations"] != "all"
        ):
            edited_boxing_options["measure_annotations"] = "all"
        return edited_boxing_options

    @staticmethod
    def create_instance_from_passthrough_data(passthrough: dict[str, Any]) -> TREX:
        """Create a MitigationTask instance from a passthrough dictionary loaded from a quantum program.

        Args:
            passthrough: Passthrough_data dictionary loaded from a quantum program.
            trex: A TREX instance containing a calibration circuit results executed in the same quantum program.
                Should remain ``None`` in case TREX mitigation was not used or a TREX calibration was not executed as
                part of the same quantum program.

        Returns:
            A MitigationTask instance.
        """
        mitigation_type = passthrough.get("mitigation")
        if mitigation_type is None or mitigation_type != "trex":
            raise ValueError("'mitigation' field of the passthrough_data must be 'trex'")
        if (version := passthrough.get("version")) is None:
            raise ValueError("Missing 'version' in passthrough data.")

        program_item_index = passthrough.get("program_item_index")
        trex_task = TREX()
        trex_task.VERSION = version
        trex_task._program_item_index = program_item_index
        return trex_task

    def prepare(
        self,
        num_randomizations: int,
        quantum_program: QuantumProgram,
        custom_boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None = None,
    ) -> QuantumProgram:
        """Adds a TREX calibration item to the quantum program.

        The created calibration circuit measures the union of the qubits measured by the tasks
        connected to this instance. A task that does not trim its measurements contributes all the
        qubits of its circuit. The classical register of the measurement is named ``_meas`` and has
        ``m + 1`` bits, where ``m`` is the largest measured qubit index, so that column ``i`` of the
        calibration is always circuit qubit ``i``. Columns of qubits that no task measures are not
        measured and always hold zeros. The quantum register of the calibration circuit has as many
        qubits as the widest circuit of the tasks.

        The calibration item is built without noise maps, so if ``custom_boxing_options`` sets
        ``inject_noise_targets`` to ``"all"`` or ``"measures"``, it is replaced with ``"none"`` in
        the calibration circuit.

        Args:
            num_randomizations: Number of randomizations for the TREX calibration.
            quantum_program: The quantum program to add an item for.
            custom_boxing_options: The custom boxing options that will be used by :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` function.
                Alternatively, a callable that receives a :class:`~qiskit.circuit.QuantumCircuit` and
                returns a boxed :class:`~qiskit.circuit.QuantumCircuit` can be given, for example
                ``pass_manager.run``. In this case, it is used to box the calibration circuit
                instead, and the boxing options are not used.

        Returns:
            The input :class:`~.QuantumProgram` instance with added TREX calibration item.
        """
        if len(self.tasks) == 0:
            raise ValueError(
                "A TREX must be connected to at least one mitigation task to create a calibration task."
            )
        circuits = [task.circuit for task in self.tasks]
        cal_qubits = self._calibration_qubits(circuits, [task.meas_qubits for task in self.tasks])

        boxed_circuit = self._prepare_calibration_circuit(
            max(circuit.num_qubits for circuit in circuits),
            custom_boxing_options,
            cal_qubits,
            disable_measure_noise_injection=True,
        )
        template_trex_circuit, trex_samplex = build(boxed_circuit)
        self._program_item_index = len(quantum_program.items)
        quantum_program.items.append(
            SamplexItem(
                circuit=template_trex_circuit,
                samplex=trex_samplex,
                shape=(num_randomizations,),
            )
        )

        data_for_passthrough = {
            "version": self.VERSION,
            "mitigation": "trex",
            "program_item_index": self._program_item_index,
        }

        self._add_data_to_passthrough_data(data_for_passthrough, quantum_program)
        return quantum_program

    def has_calibration_result(self) -> bool:
        """Whether a TREX calibration task has been added to the quantum program."""
        return self._program_item_index is not None

    @staticmethod
    def _add_data_to_passthrough_data(
        data: dict[str, Any], quantum_program: QuantumProgram
    ) -> None:
        """Add ``data`` into ``quantum_program`` passthrough_data."""
        if quantum_program.passthrough_data is None:
            quantum_program.passthrough_data = {"qiskit_mitigation": [data]}
        else:
            passthrough_data = quantum_program.passthrough_data
            if "qiskit_mitigation" not in passthrough_data:
                passthrough_data["qiskit_mitigation"] = [data]
            else:
                passthrough_data["qiskit_mitigation"].append(data)
        qiskit_mitigation_passthrough = quantum_program.passthrough_data["qiskit_mitigation"]
        for task_passthrough in qiskit_mitigation_passthrough:
            if task_passthrough.get("trex_calibration", None) is not None:
                task_passthrough["trex_calibration"] = True

    @staticmethod
    def _calibration_qubits(
        circuits: Sequence[QuantumCircuit], meas_qubits_list: Sequence[Sequence[int] | None]
    ) -> list[int]:
        """Return the qubits measured by the TREX calibration circuit of the given circuits.

        Args:
            circuits: The circuits of the tasks that use the calibration.
            meas_qubits_list: For each circuit, the qubits it measures. ``None`` means that all the
                qubits of the circuit are measured.

        Returns:
            The sorted union of the qubits measured by the circuits.
        """
        return sorted(
            set().union(
                *(
                    meas_qubits if meas_qubits is not None else range(circuit.num_qubits)
                    for circuit, meas_qubits in zip(circuits, meas_qubits_list, strict=True)
                )
            )
        )

    @classmethod
    def _box_circuit(
        cls,
        circuit: QuantumCircuit,
        boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None,
        disable_measure_noise_injection: bool = False,
    ) -> QuantumCircuit:
        """Group the operations in the given ``circuit`` into boxes.

        This function uses the :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` to group the operations in
        the given circuit into boxes. The input custom boxing options are used as input for the boxing function.

        Args:
            circuit: The circuit to group into boxes.
            boxing_options: Dictionary of :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` options.
                If ``None``, default trex boxing options are used. If a callable is given, it is
                called on the circuit and must return the boxed circuit, and the boxing options are
                not used.
            disable_measure_noise_injection: If ``True`` and ``inject_noise_targets`` is ``"all"`` or
                ``"measures"``, it is replaced with ``"none"``. The calibration item is built
                without noise maps, so its measurements must not inject noise.

        Returns:
            The boxed circuit.

        Raises:
            ValueError: If ``boxing_options["enable_measures"]`` is False.
            ValueError: If ``boxing_options["measure_annotations"]`` is not `twirl`.
            ValueError: If the boxing function fails to run.
            TypeError: If ``boxing_options`` is not a dict, ``None`` or a callable, or the callable
                does not return a :class:`~qiskit.circuit.QuantumCircuit`.
        """
        if boxing_options is not None and not isinstance(boxing_options, dict):
            return _run_custom_boxing(circuit, boxing_options)
        if boxing_options is None:
            boxing_options = {}
        edited_boxing_options = boxing_options.copy()
        if "enable_measures" not in edited_boxing_options:
            edited_boxing_options["enable_measures"] = True
            edited_boxing_options["measure_annotations"] = "twirl"
        elif not edited_boxing_options["enable_measures"]:
            raise ValueError('boxing_options["enable_measures"] may not be False.')
        if (
            "measure_annotations" in edited_boxing_options
            and edited_boxing_options["measure_annotations"] != "twirl"
        ):
            raise ValueError('boxing_options["measure_annotations"] must be `twirl`.')
        if disable_measure_noise_injection and edited_boxing_options.get(
            "inject_noise_targets"
        ) in ("all", "measures"):
            edited_boxing_options["inject_noise_targets"] = "none"
        try:
            boxing_pm = generate_boxing_pass_manager(**edited_boxing_options)
        except Exception as ex:
            raise ValueError(
                f"Failed to generate boxing pass manager with the following error, {ex}"
            ) from ex
        return boxing_pm.run(circuit)

    def _prepare_calibration_circuit(
        self,
        num_qubits: int,
        custom_boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None = None,
        meas_qubits: Sequence[int] | None = None,
        disable_measure_noise_injection: bool = False,
    ) -> QuantumCircuit:
        """Creates a boxed TREX calibration circuit.

        The calibration circuit has ``num_qubits`` qubits and a ``_meas`` register with a size of
        ``max(meas_qubits) + 1`` (``num_qubits`` bits if ``meas_qubits`` is ``None``), in which qubit ``i`` is measured
        into bit ``i``. The boxed calibration circuit is saved in ``self.boxed_circuit``.

        Args:
            num_qubits: The number of qubits of the calibration circuit.
            custom_boxing_options: The custom boxing options that will be used by :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` function.
                If a callable is given, it is called on the circuit and must return the boxed
                circuit, and the boxing options are not used.
            meas_qubits: The qubits to measure. Bits of the other qubits are not written. If
                ``None``, all the ``num_qubits`` qubits are measured.
            disable_measure_noise_injection: Whether to disable noise injection in the measurement
                boxes, see :meth:`_box_circuit`.

        Returns:
            The boxed calibration circuit for TREX factors calculation.
        """
        num_bits = num_qubits if meas_qubits is None else max(meas_qubits) + 1
        classical_cal_reg = ClassicalRegister(num_bits, name="_meas")
        trex_circuit = QuantumCircuit(num_qubits)
        trex_circuit.add_register(classical_cal_reg)
        if meas_qubits is None:
            trex_circuit.measure_all(add_bits=False)
        else:
            trex_circuit.barrier()
            trex_circuit.measure(list(meas_qubits), [classical_cal_reg[q] for q in meas_qubits])
        self.boxed_circuit = TREX._box_circuit(
            trex_circuit, custom_boxing_options, disable_measure_noise_injection
        )
        return self.boxed_circuit

    def compute_noise_model(self, results: QuantumProgramResult) -> PauliLindbladMap:
        """Compute noise model from program results.

        Args:
            results: QuantumProgramResult which contains the TREX calibration circuit results.

        Returns:
            The learned readout noise model as a ``PauliLindbladMap``.
        """
        calc_noise_model_func = VERSION_TO_CALC_NOISE_FUNC[self.VERSION]
        return calc_noise_model_func(self, results)

    def _compute_noise_model_0_1(self, results: QuantumProgramResult) -> PauliLindbladMap:
        """Compute noise model from program results for TREX version 0.1.

        A qubit with a measured flip probability of ``0.5`` or higher is not rejected, so its rate
        is infinite or NaN. This allows loading results that were produced before the validation
        of version 0.2 was added.

        Args:
            results: QuantumProgramResult which contains the TREX calibration circuit results.

        Returns:
            The learned readout noise model as a ``PauliLindbladMap``.
        """
        return self._learn_noise_model(results, validate_flip_probability=False)

    def _compute_noise_model_0_2(self, results: QuantumProgramResult) -> PauliLindbladMap:
        """Compute noise model from program results for TREX version 0.2.

        Args:
            results: QuantumProgramResult which contains the TREX calibration circuit results.

        Returns:
            The learned readout noise model as a ``PauliLindbladMap``.

        Raises:
            ValueError: If the measured flip probability of a qubit is ``0.5`` or higher.
        """
        return self._learn_noise_model(results, validate_flip_probability=True)

    def _learn_noise_model(
        self, results: QuantumProgramResult, validate_flip_probability: bool
    ) -> PauliLindbladMap:
        """Learn the readout noise model from the TREX calibration results.

        Args:
            results: QuantumProgramResult which contains the TREX calibration circuit results.
            validate_flip_probability: Whether to raise if the measured flip probability of a qubit
                is ``0.5`` or higher.

        Returns:
            The learned readout noise model as a ``PauliLindbladMap``.
        """
        calibration_result = results[self._program_item_index]
        if "_trex_cal" not in calibration_result and "_meas" not in calibration_result:
            raise ValueError("Dedicated TREX calibration circuit is missing from the results.")

        if "_trex_cal" in calibration_result:
            warnings.warn(
                "Register name of '_trex_cal' for TREX calibration result is deprecated. "
                "Use newer version of qiskit-mitigation to create calibration with `_meas` as register name.",
                DeprecationWarning,
                stacklevel=3,
            )
            trex_noise_calibration_data = calibration_result["_trex_cal"]
            trex_calibration_measurement_flips = calibration_result["measurement_flips._trex_cal"]
        else:
            trex_noise_calibration_data = calibration_result["_meas"]
            trex_calibration_measurement_flips = calibration_result["measurement_flips._meas"]
        noise_calibration_data_flipped = np.logical_xor(
            trex_noise_calibration_data, trex_calibration_measurement_flips
        )
        # the shape of the calibration data is (randomizations, shots, measured_qubit)
        num_qubits = noise_calibration_data_flipped.shape[-1]
        noise_list = []
        for qubit_index in range(num_qubits):
            excited_state_count = np.sum(noise_calibration_data_flipped[:, :, qubit_index])
            total_shots = len(noise_calibration_data_flipped[:, :, qubit_index].flatten())
            flip_rate = excited_state_count / total_shots
            if validate_flip_probability and flip_rate >= 0.5:
                raise ValueError(
                    f"The measured flip probability of qubit {qubit_index} is {flip_rate}, which "
                    "is not below 0.5. The readout noise of this qubit cannot be mitigated."
                )
            # A ``PauliLindbladMap`` rate ``r`` of an ``X`` term flips the qubit with probability
            # ``(1 - exp(-2r)) / 2``, so the rate matching the flip probability ``p`` is
            # ``-ln(1 - 2p) / 2``. Its Pauli fidelity for ``Z`` is then ``1 - 2p``.
            rate = -np.log(1 - 2 * flip_rate) / 2
            noise_list.append(("X", [qubit_index], rate))
        readout_noise = PauliLindbladMap.from_sparse_list(noise_list, num_qubits=num_qubits)
        self.noise_model = readout_noise
        return readout_noise

    @staticmethod
    def calculate_trex_factor(
        noise_data: PauliLindbladMap | np.ndarray,
        observable_term: Pauli | QubitSparsePauli | str,
    ) -> float:
        """Calculate TREX factor relevant for a given observable term based on noise model.

        Args:
            noise_data: PauliLindbladMap containing measurement noise model or a result of TREX
                calibration execution.
            observable_term: observable term to calculate TREX factor for.

        Returns:
            TREX factor for the observable term.
        """
        if isinstance(observable_term, QubitSparsePauli):
            sparse_pauli = observable_term
        else:
            sparse_pauli = QubitSparsePauli(observable_term)
        num_calibrated_qubits = (
            noise_data.num_qubits
            if isinstance(noise_data, PauliLindbladMap)
            else noise_data.shape[-1]
        )
        # A term acting on a qubit that was not calibrated has no noise data. Fail instead of
        # assuming that this qubit has no noise, which would silently skip its mitigation.
        if len(sparse_pauli.indices) > 0 and max(sparse_pauli.indices) >= num_calibrated_qubits:
            raise ValueError(
                f"The observable term acts on qubit {max(sparse_pauli.indices)}, but the TREX "
                f"calibration data has only {num_calibrated_qubits} qubits."
            )
        if isinstance(noise_data, PauliLindbladMap):
            num_qubits = max(noise_data.num_qubits, sparse_pauli.num_qubits)
            z_sparse_pauli = QubitSparsePauli(
                ("Z" * len(sparse_pauli.indices), sparse_pauli.indices),
                num_qubits=num_qubits,
            )
            if noise_data.num_qubits != num_qubits:
                # The calibration is narrower than the circuit of the observable, but covers all
                # the qubits the term acts on. Pad it with identity on the remaining qubits, which
                # the term does not touch, so that the widths match.
                noise_data = PauliLindbladMap.from_sparse_list(
                    noise_data.to_sparse_list(), num_qubits=num_qubits
                )
            trex_factor: float = 1 / noise_data.pauli_fidelity(z_sparse_pauli)
            return trex_factor
        # The input is a result of TREX calibration execution treat every non identity Pauli as Z
        evals = np.prod(1 - 2 * noise_data[..., sparse_pauli.indices], axis=-1)
        shots = (
            noise_data.shape[0] * noise_data.shape[-2]
        )  # randomizations * shots_per_randomizations

        # Compute trex factor
        trex_factor = 1 / (np.sum(evals) / shots)
        return trex_factor

    @staticmethod
    def trex_factors_each_term(
        measurement_noise_map: PauliLindbladMap,
        observables: ObservablesArray | Sequence[SparsePauliOp],
    ) -> dict[str, float]:
        r"""Calculates TREX mitigation algorithm's expectation value scale factor for each Pauli term in each observable.

        Calculates :math:`\langle Z^N \rangle` for each non-identity Pauli term in each observable using learned
        measurement noise, where :math:`N` are the non-identity indices in the term.

        Args:
            measurement_noise_map: Learned measurement noise in PauliLindbladMap format.
            observables: Observables in which the TREX algorithm mitigates their expectation values.

        Returns:
            A dictionary mapping Pauli terms to their expectation values scale factors.
        """
        observables = ObservablesArray.coerce(observables).ravel()

        scales_each_observable: dict[str, float] = {}
        for observable in observables:
            scales_each_observable.update(
                {
                    str(obs_term): TREX.calculate_trex_factor(measurement_noise_map, obs_term)
                    for obs_term in observable
                }
            )
        return scales_each_observable


VERSION_TO_CALC_NOISE_FUNC = {
    "0.1": TREX._compute_noise_model_0_1,
    "0.2": TREX._compute_noise_model_0_2,
}
