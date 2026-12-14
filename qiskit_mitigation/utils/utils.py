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

"""Utility functions for mitigation methods."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

from qiskit import QuantumCircuit
from qiskit.circuit import CircuitInstruction
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.quantum_info import SparsePauliOp
from samplomatic.quantum_program import QuantumProgramResult
from samplomatic.utils import find_unique_box_instructions

from qiskit_mitigation.trex import TREX
from qiskit_mitigation.utils.meas_qubits import derive_meas_qubits

if TYPE_CHECKING:
    from qiskit_mitigation.mitigation_task import MitigationTask


def load_tasks_from_result(
    result: QuantumProgramResult, return_trex: bool = False
) -> list[MitigationTask]:
    """Load ``MitigationTask`` objects from an execution result using the passthrough_data saved in the result.

    Args:
        result: The result object to load the tasks from.
        return_trex: If True, include TREX calibration element in the returned list of MitigationTask objects.

    Returns:
        List of ``MitigationTask`` objects that created the program of the given result.
    """
    from qiskit_mitigation.mitigation_task import MitigationTask
    from qiskit_mitigation.pec import PEC
    from qiskit_mitigation.zne.gate_folding import GateFolding
    from qiskit_mitigation.zne.pea import PEA

    if not isinstance(passthrough := result.passthrough_data, dict):
        raise ValueError(
            "Wrong type for passthrough data: Expected a 'dict', found "
            f"'{type(result.passthrough_data)}'."
        )

    if (mitigation_passthrough := passthrough.get("qiskit_mitigation", None)) is None:
        raise ValueError("Missing 'qiskit_mitigation' in passthrough data.")
    if not isinstance(mitigation_passthrough, Sequence) or len(mitigation_passthrough) == 0:
        raise ValueError("'qiskit_mitigation' in passthrough data is empty or not a list.")

    # check if there is TREX calibration task in the program
    trex = None
    for task_passthrough in mitigation_passthrough:
        mitigation_type = task_passthrough.get("mitigation", None)
        if mitigation_type == "trex":
            trex = TREX.create_instance_from_passthrough_data(task_passthrough)
    tasks = []
    for task_passthrough in mitigation_passthrough:
        mitigation_type = task_passthrough.get("mitigation", None)
        trex_calibration = task_passthrough.get("trex_calibration", None)
        version = task_passthrough.get("version", None)
        if version is None:
            raise ValueError("missing version in one of the passthrough data items.")
        if trex_calibration and trex is None:
            raise ValueError(
                "The program contains a task that is using TREX mitigation in which the calibration "
                "circuit was part of the same program, but the TREX calibration result is not found in the program results."
            )
        match mitigation_type:
            case None:
                tasks.append(
                    MitigationTask.create_instance_from_passthrough_data(task_passthrough, trex)
                )
            case "pec":
                tasks.append(PEC.create_instance_from_passthrough_data(task_passthrough, trex))
            case "gate_folding":
                tasks.append(
                    GateFolding.create_instance_from_passthrough_data(task_passthrough, trex)
                )
            case "pea":
                tasks.append(PEA.create_instance_from_passthrough_data(task_passthrough, trex))
            case "trex":
                if return_trex:
                    tasks.append(TREX.create_instance_from_passthrough_data(task_passthrough))  # type: ignore[arg-type]
            case _:
                raise ValueError("Unknown mitigation type in one of the passthrough data items.")
    return tasks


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


def find_combined_unique_layers(
    circuits: list[QuantumCircuit],
    mitigation_types: list[MitigationTask] | None = None,
    custom_boxing_options: dict
    | Callable[[QuantumCircuit], QuantumCircuit]
    | list[dict | Callable[[QuantumCircuit], QuantumCircuit]]
    | None = None,
    box_types: Literal["gates", "measurement", "all"] = "all",
    observables: Sequence[ObservablesArray | Sequence[SparsePauliOp]] | None = None,
    trex: bool = False,
    trex_custom_boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None = None,
) -> list[CircuitInstruction]:
    """Return the unique boxed layers found across the given circuits using the given boxing options.

    The returned list contains one instance of each distinct boxed layer (represented as a :class:`~.CircuitInstruction`) appearing in the input circuits.
    Some mitigation methods enforce relevant boxing options. By supplying the wanted mitigation methods, these options are enforced when boxing the circuits to find unique layers.
    Supplying the wanted mitigation methods is recommended to ensure that the unique layers used for learning will be equal to those used in execution.
    The returned boxes can be filtered so only boxes containing measurements, only boxes containing solely gates or all types of boxes are returned.

    .. note::
        When a :class:`~qiskit_mitigation.TREX` is used, ``prepare`` adds boxing options to the
        measurement boxes of the tasks. These options are added here only if ``trex`` is ``True``.
        Otherwise, the measurement boxes found do not match the measurement boxes of a task prepared
        with TREX.

    Args:
        circuits: The circuits to find the unique layers for.
        mitigation_types: List of initiated mitigation classes that the circuits will be mitigated with. Each mitigation method might enforce boxing options that will affect the unique layers.
            If given, the list must be the same length as ``circuits``.
        custom_boxing_options: The custom boxing options that will be used by :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` function to find the unique layers.
            If a single dict is given, the same custom boxing option will be used for all tasks. If a callable that receives a circuit and returns a boxed circuit (for example ``pass_manager.run``) is given, it is used to box the circuits instead.
            If ``None`` is given, the default boxing option will be used.
        box_types: Can be either ``"gates"``, ``"measurement"`` or ``"all"``, corresponding to filter boxes with only gate layers, only measurement layers or all layers, respectively.
        observables: If given, one entry (an observables array or a sequence of observables) per
            circuit. The layers are then found for circuits whose measurements are trimmed to the
            active and observed qubits, exactly as when ``prepare`` is called with
            ``trim_measurements=True`` and the same observables. If ``None`` (default), all the
            qubits are measured.

            .. warning::
                Pass ``observables`` if and only if ``trim_measurements=True`` is passed to
                ``prepare`` of the tasks, together with the same observables. The measured qubits
                change the boxing, so layers learned with a different choice are not found by
                ``prepare``.
        trex: Find the layers as if all the tasks share a :class:`~qiskit_mitigation.TREX`. If
            ``True``, the boxing options that ``prepare`` enforces when a TREX is used (measurement
            boxes annotated for all qubits) are added for all circuits, and the measurement layer
            of the TREX calibration circuit is returned as well, exactly as ``TREX.prepare``
            creates it for tasks that measure the qubits of the given circuits. The
            measurement layers of the individual circuits are returned too. Whether the tasks in
            ``mitigation_types`` have a TREX is ignored when finding the layers.
        trex_custom_boxing_options: The custom boxing options of the TREX calibration circuit, i.e.
            the ``custom_boxing_options`` passed to :meth:`~qiskit_mitigation.TREX.prepare`. These are
            independent of ``custom_boxing_options``, which are the options of the individual
            tasks. Can be given only if ``trex`` is ``True``.

    Returns:
        Unique boxed layers found across the given circuits using the given boxing options.

    Raises:
        ValueError: If the length of ``mitigation_types``, ``custom_boxing_options`` or
            ``observables`` does not match the number of circuits.
        ValueError: If ``trex_custom_boxing_options`` is given and ``trex`` is ``False``.
        ValueError: If ``observables`` is given and, for some circuit, no qubit is active or
            observed.
        ValueError: If the boxing options contradict the options required by the mitigation
            methods or by TREX, or the custom boxing function fails to run.
    """
    from qiskit_mitigation.mitigation_task import MitigationTask

    if mitigation_types is None:
        mitigation_types = [MitigationTask()] * len(circuits)
    if len(mitigation_types) != len(circuits):
        raise ValueError("Number of mitigation_types does not match number of circuits.")
    if observables is not None and len(observables) != len(circuits):
        raise ValueError("Number of observables does not match number of circuits.")
    if isinstance(custom_boxing_options, list) and len(custom_boxing_options) != len(circuits):
        raise ValueError("Number of custom boxing options does not match number of circuits.")
    if trex_custom_boxing_options is not None and not trex:
        raise ValueError("`trex_custom_boxing_options` can be given only if `trex` is True.")
    if len(circuits) == 0:
        return []

    if (
        box_types in ("measurement", "all")
        and not trex
        and any(task.trex is not None for task in mitigation_types)
    ):
        warnings.warn(
            "Some of the tasks have a TREX, but no TREX boxing options were added, so the "
            "measurement boxes may not match the measurement boxes of the tasks prepared with "
            "TREX. Pass `trex=True` to add these boxing options.",
            UserWarning,
            stacklevel=2,
        )

    boxing_options_list: list[dict | Callable[[QuantumCircuit], QuantumCircuit] | None]
    if custom_boxing_options is None:
        boxing_options_list = [None] * len(circuits)
    elif isinstance(custom_boxing_options, list):
        boxing_options_list = list(custom_boxing_options)
    else:
        boxing_options_list = [custom_boxing_options] * len(circuits)

    # The TREX options are added before the measured qubits are derived, as ``prepare`` does
    if trex:
        boxing_options_list = [
            TREX._edit_boxing_options(options) for options in boxing_options_list
        ]

    prepared_circuits = [circuit.remove_final_measurements(inplace=False) for circuit in circuits]

    meas_qubits_list: Sequence[list[int] | None]
    if observables is None:
        meas_qubits_list = [None] * len(circuits)
    else:
        meas_qubits_list = [
            derive_meas_qubits(circuit, obs, boxing_options)
            for circuit, obs, boxing_options in zip(
                prepared_circuits, observables, boxing_options_list, strict=True
            )
        ]

    boxed_circuits = (
        task._box_circuit(circuit, boxing_options, meas_qubits)
        for task, circuit, boxing_options, meas_qubits in zip(
            mitigation_types, prepared_circuits, boxing_options_list, meas_qubits_list, strict=True
        )
    )
    instructions = [box for boxed_circuit in boxed_circuits for box in boxed_circuit]
    if trex:
        # Add the calibration layer, created exactly as ``TREX.prepare`` creates it. Its
        # annotations differ from those of the measurement boxes of the circuits, so both are kept.
        cal_qubits = TREX._calibration_qubits(circuits, meas_qubits_list)
        instructions.extend(
            TREX()._prepare_calibration_circuit(
                max(circuit.num_qubits for circuit in circuits),
                trex_custom_boxing_options,
                cal_qubits,
                disable_measure_noise_injection=True,
            )
        )
    unique_boxes: list[CircuitInstruction] = find_unique_box_instructions(
        instructions=instructions, normalize_annotations=None, undress_boxes=True
    )
    box_types_filter = ["gates", "measurement"] if box_types == "all" else (box_types,)
    return [
        unique_box
        for unique_box in unique_boxes
        if MitigationTask._find_box_type(unique_box) in box_types_filter
    ]
