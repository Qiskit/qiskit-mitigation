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

"""Executor-based expectation value calculation using Probabilistic Error Cancellation (PEC) mitigation method."""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np
from qiskit import QuantumCircuit
from qiskit.primitives import DataBin, PubResult
from qiskit.primitives.containers.bindings_array import BindingsArray
from qiskit.primitives.containers.observables_array import ObservablesArray
from qiskit.quantum_info import (
    Pauli,
    PauliLindbladMap,
    PauliList,
    QubitSparsePauliList,
    SparsePauliOp,
)
from qiskit.transpiler import CouplingMap
from samplomatic import InjectNoise, build
from samplomatic.quantum_program import (
    QuantumProgram,
    QuantumProgramItemResult,
    QuantumProgramResult,
    SamplexItem,
)
from samplomatic.utils import get_annotation

from qiskit_mitigation.mitigation_task import MitigationTask
from qiskit_mitigation.slc.utils import generate_noise_model_paulis
from qiskit_mitigation.trex import TREX
from qiskit_mitigation.utils.expectation_values import (
    _compute_single_term_exp_val_with_twirl_variance,
    _compute_single_term_variances_of_mean,
    executor_expectation_values,
)
from qiskit_mitigation.utils.meas_qubits import (
    _expand_meas_data_and_apply_flips,
    derive_meas_qubits,
)
from qiskit_mitigation.utils.measurement_bases import (
    _convert_pauli_basis,
    _identify_measure_basis,
)


class PEC(MitigationTask):
    """Calculates expectation values of observables using Probabilistic Error Cancellation (PEC) mitigation method.

    The class enables preparing a QuantumProgram with circuit mitigated using PEC method,
    that can be executed on hardware using the Executor, and post process the results to calculate mitigated
    expectation values of given observables.
    The task parameters should be given as input to the prepare function, and the relevant
    variables needed for post-processing are saved internally:

    .. code-block:: python

        pec = PEC()
        program = pec.prepare(circuit=circuit,
                              observables=observables,
                              parameters=parameter_valuesת
                              noise_maps=learned_noise)
        job = executor.run(program)
        results = job.result()
        mitigated_result = pec.postprocess(results)

    To calculate expectation values of a loaded job result, a PEC task can be created from the job results with all the internal variables needed for post-processing.
    Alternatively, the variables required for post-processing can be given as input directly to the ``compute_expectation_value`` static method.
    Example for running post-processing for a loaded result:

    .. code-block:: python

        pec = PEC()
        program = pec.prepare(circuit=circuit,
                              observables=observables,
                              parameters=parameter_valuesת
                              noise_maps=learned_noise)
        job_id = executor.run(program).job_id

        job = service.job(job_id)
        results = job.result()
        pec = load_tasks_from_result(results)[0]
        mitigated_result = pec.postprocess(results)

    """

    def __init__(self):
        """Instantiate a PEC task."""
        super().__init__()
        self.gamma = None
        # attributes relevant for slc integration
        self._slc_local_scales: dict[str, np.ndarray] | None = None
        self._slc_reduced_gamma: float | None = None
        self._slc_bias: float | None = None

    @classmethod
    def _box_circuit(
        cls,
        circuit: QuantumCircuit,
        boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None,
        meas_qubits: Sequence[int] | None = None,
    ) -> QuantumCircuit:
        """Group the operations in the given ``circuit`` into boxes.

        This function removes the final measurement layer from the given circuit and adds a new
        measurement layer with a dedicated register name. Then, it uses the
        :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` to group the operations in a
        circuit into boxes.
        The function forces the boxing options to contain options that are needed for PEC mitigated circuit.

        Args:
            circuit: The circuit to group into boxes.
            boxing_options: Dictionary of boxing options. If ``None``, default boxing options are used.
                If a callable is given, it is called on the circuit and must return the boxed
                circuit, and the PEC options are not enforced.
            meas_qubits: Circuit qubit indices to measure. If ``None``, all qubits are measured.

        Returns:
            The boxed circuit.

        Raises:
            ValueError: If ``boxing_options`` contradict required boxing PEC parameters -
                ``boxing_options["enable_measures"]`` is False,
                ``boxing_options["enable_gates"]`` is False,
                ``boxing_options["inject_noise_targets"]`` not in ["gates", "all"],
                ``boxing_options["inject_noise_strategy"]``is "no_modification".
            ValueError: If the boxing function fails to run.
        """
        if boxing_options is not None and not isinstance(boxing_options, dict):
            return super()._box_circuit(circuit, boxing_options, meas_qubits)
        if boxing_options is None:
            boxing_options = {}
        # Force PEC related options
        edited_boxing_options = boxing_options.copy()
        if "enable_gates" not in edited_boxing_options:
            edited_boxing_options["enable_gates"] = True
        elif not edited_boxing_options["enable_gates"]:
            raise ValueError('boxing_options["enable_gates"] may not be False')
        if "inject_noise_targets" not in edited_boxing_options:
            edited_boxing_options["inject_noise_targets"] = "gates"
        elif edited_boxing_options["inject_noise_targets"] not in ["gates", "all"]:
            raise ValueError(
                'boxing_options["inject_noise_targets"] must be one of "gates" or "all".'
            )
        if "inject_noise_strategy" not in edited_boxing_options:
            edited_boxing_options["inject_noise_strategy"] = "uniform_modification"
        elif edited_boxing_options["inject_noise_strategy"] == "no_modification":
            raise ValueError(
                'boxing_options["inject_noise_strategy"] may not be ``no_modification``.'
            )

        return super()._box_circuit(circuit, edited_boxing_options, meas_qubits)

    def prepare(
        self,
        circuit: QuantumCircuit,
        observables: ObservablesArray | Sequence[SparsePauliOp],
        parameters: np.ndarray | BindingsArray | None,
        custom_boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None = None,
        shots_per_randomization: int = 64,
        num_randomizations: int = 128,
        broadcast_obs_and_params: bool = False,
        trex: TREX | None = None,
        quantum_program: QuantumProgram | None = None,
        trim_measurements: bool = False,
        post_boxing_logic: Callable[[QuantumCircuit], QuantumCircuit] | None = None,
        *,
        noise_maps: dict[str, PauliLindbladMap] | None = None,
        scale_randomizations_by_gamma: bool = True,
        noise_gain: float | Literal["auto", "slc_local_scales"] = "auto",
        max_sampling_overhead: float | None = 100,
    ) -> QuantumProgram:
        """Creates a :class:`~.QuantumProgram` with PEC mitigated item for executing via Executor.

        Creates an item for a :class:`~.QuantumProgram`, that can be executed via Executor and is PEC mitigated
        (injects inverse noise to cancel the learned noise).
        If a ``quantum_program`` is provided, the new item will be added to the existing program,
        otherwise, a new program will be created, containing only the created item.
        In the created program item the final measurement layer of the given circuit is removed and a new
        measurement layer with a dedicated classical register named ``_meas`` is added.
        If ``broadcast_obs_and_params`` is True, the observables and parameters will be broadcasted
        using the samplomatic broadcasting rules, to allow attaching some of the parameters to some
        of the observables. Otherwise, every parameter will be executed for each observable (outer
        product of the parameters and observables). Note that the post-processing of an outer
        product is usually faster.
        If a ``post_boxing_logic`` is provided, it is called on the template circuit after boxing and
        building the template circuit, and the circuit it returns is used as the template in the
        created program item.

        Args:
            circuit: The quantum circuit.
            observables: The observables to calculate their expectation values.
            parameters: The parameters of a parametric circuit.
            custom_boxing_options: The custom boxing options that will be used by :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` function.
                Alternatively, a callable that receives a :class:`~qiskit.circuit.QuantumCircuit` and
                returns a :class:`~qiskit.circuit.QuantumCircuit` can be given, for example
                ``pass_manager.run`` of a :class:`~qiskit.transpiler.PassManager`. In this case, it
                replaces the boxing that is done with
                :meth:`~samplomatic.transpiler.generate_boxing_pass_manager`, and the PEC boxing options
                are not enforced. The returned circuit must be a **boxed circuit**: its operations must be
                grouped into annotated boxes, as :meth:`~samplomatic.transpiler.generate_boxing_pass_manager`
                does.

                .. warning::
                    Use with caution. The annotations of the boxes define important details of the way
                    the final executed circuit is created, so the boxes produced by a custom boxing
                    function must be consistent with the mitigation method and the rest of the workflow.
            shots_per_randomization: The number of shots per randomization.
            num_randomizations: The number of randomizations.
            broadcast_obs_and_params: Whether to broadcast observables and parameters.
            trex: A TREX mitigation instance that will be used to mitigate readout errors.
            quantum_program: The quantum program to add an item for. If None, a new program will be created.
            trim_measurements: Whether to measure only the qubits that have instructions on them or
                are in the support of the observables, instead of all the qubits of the circuit.
                The measured qubits are available in ``meas_qubits`` after the call.

                .. warning::
                    Trimming changes the boxing of the circuit, so ``noise_maps`` must be learned on
                    the layers of a trimmed circuit: pass ``observables`` to the layer finder
                    (:func:`~qiskit_mitigation.find_combined_unique_layers` or
                    :meth:`~qiskit_mitigation.MitigationTask.find_unique_layers`) if and only if
                    ``trim_measurements=True`` is passed to ``prepare``, and pass the same observables.
            post_boxing_logic: A callable that receives the template circuit created for the
                quantum program and returns a new circuit, for example ``pass_manager.run``. Note
                that it is called on the circuit **after** boxing and building the template
                circuit. If ``None``, the template circuit is not changed.
            noise_maps: A mapping between layer ref to a noise model to use for PEC mitigation
                method. The dict might contain layers not present in the given circuit, but must contain all
                the mitigated layers. Assumes that the unique layers used for noise learning were extracted
                using the ``find_unique_layers`` method with the same custom boxing options, and with
                ``observables`` passed if and only if ``trim_measurements=True``.
            scale_randomizations_by_gamma: Whether to automatically scale the number of randomizations by gamma**2.
            noise_gain: The fraction of noise to keep after the mitigation.
                A value of ``0`` corresponds to removing the full learned noise.
                A value of ``1`` corresponds to no removal of the learned noise.
                A value between ``0`` and ``1`` corresponds to partially removing the learned noise.
                A value greater than one corresponds to amplifying the learned noise.
                A value of "slc_local_scales" corresponds to partially removing the learned noise of each box according to the
                local scales learned using shaded light-cones (slc). In order to compute those local scales, first use
                :meth:`generate_slc_bounds_computation_input` and the :mod:`qiskit_mitigation.slc.bounds` functions, and then use :meth:`set_slc_local_scales` (see its documentation).
                If ``"auto"``, the value in the range ``[0, 1]`` will be chosen automatically by the formula ``1 - log(max_overhead) / log(gamma^2)``.
            max_sampling_overhead: If scale_randomizations_by_gamma is True, limit the multiplicative ratio of the number of randomizations.

        Returns:
            A :class:`~.QuantumProgram` with PEC mitigated item that can be executed via Executor.

        Raises:
            ValueError: If ``trim_measurements`` is ``True`` and no qubit is active or observed.
        """
        if noise_maps is None:
            raise ValueError("noise_maps is missing")
        custom_boxing_options = self._validate_slc_settings(noise_gain, custom_boxing_options)

        # add measurement twirls to the task if TREX is on
        if trex is not None:
            if self._has_projection_operators(observables):
                raise ValueError(
                    "TREX mitigation is currently not supported when observables contain "
                    "projection operators. You can decompose into pauli operators if the "
                    "exponential cost is acceptable."
                )
            custom_boxing_options = trex._edit_boxing_options(custom_boxing_options)
        # save variables in the class
        prepared_circuit = self._save_basic_variables(
            circuit,
            observables,
            parameters,
            custom_boxing_options,
            shots_per_randomization,
            num_randomizations,
            broadcast_obs_and_params,
            trex,
            quantum_program,
            trim_measurements,
        )

        boxed_circuit = self._box_circuit(
            prepared_circuit, self.custom_boxing_options, self.meas_qubits
        )
        self.boxed_circuit = boxed_circuit
        # Build the template and the samplex
        template, samplex = build(boxed_circuit)
        if post_boxing_logic is not None:
            template = self._run_post_boxing_logic(template, post_boxing_logic)

        # Prepare samplex_arguments
        samplex_arguments, shape = self._create_samplex_arguments(samplex, boxed_circuit)

        # set max_overhead
        if max_sampling_overhead is None:
            # This is a backup max number of shots, intended to stop python
            # crashing with an overflow error if the noise is really strong
            max_sampling_overhead = sys.float_info.max / (
                num_randomizations * shots_per_randomization
            )

        # noise_gain - the user facing parameter reflecting "how much noise remains after removal".
        # noise_scale - samplomatic parameter reflecting "how much noise is injected". The noise
        # is injected as quasi-probability and should be negative for removing noise (-1 is full
        # removal of the noise and 0 is no rescaling of the noise).
        # noise_factor - factor for scaled gamma calculation, reflecting the factor by which the
        # noise should be multiplied.

        # add samplex_arguments related to noise injection
        if isinstance(noise_gain, str):
            if noise_gain == "slc_local_scales":
                gain = 0.0
            else:  # noise_gain == "auto"
                # calculate the gamma factor without scaling it by noise_factor
                gamma = self.calculate_gamma(boxed_circuit, noise_maps, 1)
                # calculate the noise factor based on gamma and max_sampling_overhead, setting it
                # to ``1`` if ``gamma`` is ``1``--i.e., if there is no noise to mitigate.
                gain = (
                    1.0
                    if gamma == 1
                    else float(1 - np.log(max_sampling_overhead) / np.log(gamma**2))
                )
                # Truncate to [0, 1]
                gain = min(1.0, max(0.0, gain))
        else:
            gain = float(noise_gain)

        # Adjusting noise_scale to [-1, 0] range from the [0, 1] range of noise_gain
        noise_scale = gain - 1
        # The sampling scaling is proportional to 1 - noise_gain,
        # as 0 gain is full PEC (noise_factor=1) and 1 gain is no PEC (noise_factor=0)
        noise_factor = 1 - gain

        # Create a noise model map containing only the layers relevant for the given circuit
        specs = samplex.inputs().get_specs("pauli_lindblad_maps")
        noise_scales_refs = {
            spec.name.split(".")[-1] for spec in samplex.inputs().get_specs("noise_scales")
        }
        circuit_noise_model = {}
        for spec in specs:
            ref = spec.name.split(".")[-1]
            try:
                circuit_noise_model[ref] = noise_maps[ref]
            except KeyError as ex:
                raise ValueError(
                    f"Noise model is missing for layer with reference {ref}. The layers must be "
                    "learned with the same circuit and custom boxing options, and with "
                    "``observables`` passed to the layer finder if and only if "
                    "``trim_measurements=True`` is passed to ``prepare``."
                ) from ex
            # The samplex requests ``noise_scales`` for these refs only if its boxes were
            # annotated with a uniform noise modification.
            if ref in noise_scales_refs:
                samplex_arguments[f"noise_scales.{ref}"] = noise_scale
        samplex_arguments["pauli_lindblad_maps"] = circuit_noise_model

        if noise_gain == "slc_local_scales":
            modifiers = [
                spec.name.split(".")[-1] for spec in samplex.inputs().get_specs("noise_scales")
            ]
            if missing := set(modifiers) - set(self._slc_local_scales or {}):
                raise ValueError(f"Missing local scale for boxes {sorted(missing)}.")
            for modifier in modifiers:
                samplex_arguments[f"noise_scales.{modifier}"] = noise_scale
            samplex_arguments["local_scales"] = self._slc_local_scales

        self.gamma = (
            self._slc_reduced_gamma
            if noise_gain == "slc_local_scales"
            else self.calculate_gamma(boxed_circuit, circuit_noise_model, noise_factor)
        )
        # Scale the baseline randomization count by gamma**2 for this pub independently.
        if scale_randomizations_by_gamma:
            sampling_overhead = self.gamma**2
            num_randomizations = int(
                np.ceil(
                    min(
                        num_randomizations * max_sampling_overhead,
                        num_randomizations * sampling_overhead,
                    )
                )
            )
            shape = (num_randomizations, *shape[1:])

        # Create SamplexItem
        if quantum_program is not None:
            self._program_item_index = len(quantum_program.items)
            quantum_program.append_samplex_item(
                circuit=template,
                samplex=samplex,
                samplex_arguments=samplex_arguments,
                shape=shape,
            )
        else:
            # Create QuantumProgram
            self._program_item_index = 0
            quantum_program = QuantumProgram(
                shots=shots_per_randomization,
                items=[
                    SamplexItem(
                        circuit=template,
                        samplex=samplex,
                        samplex_arguments=samplex_arguments,
                        shape=shape,
                    )
                ],
            )

        # Store data in passthrough_data
        meas_bases_str = (
            [pauli.to_label() for pauli in self.meas_bases] if self.meas_bases is not None else []
        )
        data_for_passthrough = {
            "version": self.VERSION,
            "mitigation": "pec",
            "circuit_metadata": circuit.metadata,
            "observables": self.observables.tolist(),
            "param_basis_pairs": self.param_basis_pairs,
            "param_shape": self.param_shape,
            "broadcast_obs_and_params": self.broadcast_obs_and_params,
            "meas_bases": meas_bases_str,
            "meas_qubits": self.meas_qubits,
            "circuit_num_qubits": self.circuit_num_qubits,
            "program_item_index": self._program_item_index,
            "trex_calibration": self.trex.has_calibration_result()
            if self.trex is not None
            else None,
            "pec_gamma": self.gamma,
            "pec_slc_bias": self._slc_bias,
        }

        self._add_data_to_passthrough_data(data_for_passthrough, quantum_program)
        # Register with TREX only once nothing can fail anymore, so that a failed ``prepare``
        # does not leave this task behind in the TREX calibration.
        if trex is not None:
            trex.tasks.append(self)
        return quantum_program

    def postprocess(
        self,
        results: QuantumProgramItemResult | QuantumProgramResult,
        measure_noise_data: PauliLindbladMap | np.ndarray | None = None,
        postselect_mask_function: Callable[[QuantumProgramItemResult], np.ndarray] | None = None,
    ) -> PubResult:
        """Process expectation values for a single pec mitigated item result.

        Args:
            results: The execution results. Can be either the entire results object or the pec mitigated item result of this task.
                If TREX calibration task is added to the quantum program, its results will be used to compute the measure noise data if the entire results object is provided.
            measure_noise_data: The learned measurement noise data to use for TREX mitigation.
                If `None` and a calibration task is present the quantum program, the measure noise will be computed from the calibration task results if the entire results object is provided.
            postselect_mask_function: A function that computes a postselection mask from the item result,
                used to filter shots from the result. For example, :meth:`.PostSelector.compute_mask`.

        Returns:
            A PubResult which contains ``evs`` and ``std`` as fields in its data, where ``evs`` are expectation values,
            and ``std`` are the standard deviation of the expectation values.
            If ``broadcast_obs_and_params`` is set to True, the data will contain also a ``twirl_stds`` field which is
            the standard error estimated from the spread between different randomizations.

        Raises:
            ValueError: If the task's item result has no ``'_meas'`` key.
            ValueError: If the item result's ``'_meas'`` data has an invalid number of axes.
            ValueError: If ``param_shape`` and ``observables.shape`` cannot be broadcasted against
                each other, while ``broadcast_obs_and_params`` was set to ``True`` in the task
                preparation.
        """
        item_result, measure_noise_data = self._extract_item_data(results, measure_noise_data)

        if self.VERSION not in VERSION_TO_POSTPROCESSOR:
            raise ValueError("Unsupported PEC task version.")
        postprocessor = VERSION_TO_POSTPROCESSOR[self.VERSION]

        return postprocessor(
            item_result,
            observables=self.observables,
            param_shape=self.param_shape,
            gamma=self.gamma,
            param_basis_pairs=self.param_basis_pairs,
            meas_bases=self.meas_bases,
            broadcast_obs_and_params=self.broadcast_obs_and_params,
            measure_noise_data=measure_noise_data,
            meas_qubits=self.meas_qubits,
            circuit_num_qubits=self.circuit_num_qubits,
            postselect_mask_function=postselect_mask_function,
        )

    def _validate_slc_settings(
        self,
        noise_gain: float | Literal["auto", "slc_local_scales"],
        custom_boxing_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None,
    ) -> dict | Callable[[QuantumCircuit], QuantumCircuit] | None:
        """Validates SLC settings for a pec mitigation task.

        Args:
            noise_gain: The fraction of noise to keep after the mitigation. A value of ``slc_local_scales`` determines that SLC is used.
            custom_boxing_options: The custom boxing options that will be used by :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` function.
                A callable cannot be checked for the SLC settings, so it is
                only allowed when ``noise_gain`` is not ``slc_local_scales``.

        Returns:
            Edited boxing options dictionary with the required SLC settings, or the given custom boxing function.

        Raises:
            ValueError: If ``noise_gain`` is ``slc_local_scales`` and ``custom_boxing_options`` is a
                callable.
        """
        if custom_boxing_options is not None and not isinstance(custom_boxing_options, dict):
            if noise_gain == "slc_local_scales":
                raise ValueError(
                    "custom_boxing_options cannot be a callable if noise_gain is set to 'slc_local_scales', "
                    "since the SLC inject_noise_strategy must be set in the boxing options."
                )
            return custom_boxing_options
        strategy = (custom_boxing_options or {}).get("inject_noise_strategy", None)
        if strategy == "individual_modification" and noise_gain != "slc_local_scales":
            raise ValueError(
                'noise_gain must be set to ``slc_local_scales`` if custom_boxing_options["inject_noise_strategy"] is set to ``individual_modification``.'
            )
        if noise_gain != "slc_local_scales":
            return custom_boxing_options
        if self._slc_local_scales is None or self._slc_reduced_gamma is None:
            raise ValueError(
                "noise_gain is set to 'slc_local_scales' but no slc_local_scales were computed or slc_reduced_gamma is None. "
                "Use ``set_slc_local_scales`` to set the local scales and reduced gamma first."
            )
        edited_custom_boxing_options = (
            {} if custom_boxing_options is None else copy.deepcopy(custom_boxing_options)
        )
        if strategy is None:
            edited_custom_boxing_options["inject_noise_strategy"] = "individual_modification"
        elif strategy != "individual_modification":
            raise ValueError(
                'custom_boxing_options["inject_noise_strategy"] must be ``individual_modification`` if ``noise_gain`` is set to "slc_local_scales".'
            )
        return edited_custom_boxing_options

    @property
    def slc_local_scales(self) -> dict[str, np.ndarray] | None:
        """The SLC local scales set via :meth:`set_slc_local_scales`.

        A dict mapping each box ref to an array of per-term local scales, indicating which
        individual Pauli error terms are mitigated.
        ``None`` if :meth:`set_slc_local_scales` has not been called yet.
        """
        return self._slc_local_scales

    @property
    def slc_reduced_gamma(self) -> float | None:
        """The SLC reduced gamma set via :meth:`set_slc_local_scales`.

        The square root of the sampling cost overhead (gamma) associated with the stored
        :attr:`slc_local_scales`.
        ``None`` if :meth:`set_slc_local_scales` has not been called yet.
        """
        return self._slc_reduced_gamma

    @property
    def slc_bias(self) -> float | None:
        """The SLC remaining bias set via :meth:`set_slc_local_scales`.

        The remaining bias on expectation values for the stored :attr:`slc_local_scales`.
        ``None`` if :meth:`set_slc_local_scales` has not been called yet or if no bias was provided.
        """
        return self._slc_bias

    def generate_slc_bounds_computation_input(
        self,
        circuit: QuantumCircuit,
        coupling_map: CouplingMap | None = None,
        custom_boxing_options: dict | None = None,
        observables: ObservablesArray | Sequence[SparsePauliOp] | None = None,
    ) -> tuple[QuantumCircuit, dict[str, QubitSparsePauliList]]:
        """Prepare the inputs required for computing the shaded light-cone (SLC) bounds of a circuit.

        The circuit is boxed, and the Pauli error terms of each noisy layer are generated using
        :func:`qiskit_mitigation.slc.utils.generate_noise_model_paulis`.
        The circuit, boxed circuit and the boxing options are saved in the class instance.
        If the instance already holds a boxed circuit of the given ``circuit`` (for example, from a previous call to this function or
        to ``prepare``), ``custom_boxing_options`` is ``None`` or equal to the saved boxing options, and the saved boxed circuit
        measures the qubits that are requested by ``observables``, the saved boxed circuit is reused instead of
        boxing the circuit again.

        .. important::
            The bounds are keyed by the ``modifier_ref`` of each noisy box, so
            ``custom_boxing_options["inject_noise_strategy"]`` must be ``"individual_modification"``
            (see :func:`qiskit_mitigation.slc.bounds.compute_forward_bounds`).
            If it is not specified, it is set to ``"individual_modification"``. If ``custom_boxing_options`` is ``None``
            and the saved boxing options are used, the same rule applies to them.

        Args:
            circuit: The target circuit to compute bounds for.
            coupling_map: The coupling map of the backend on which the instructions have been laid out. Used to generate all the relevant Pauli error terms.
                If ``None``, a 1d line of qubits is assumed.
            custom_boxing_options: The custom boxing options that will be used by :meth:`~samplomatic.transpiler.generate_boxing_pass_manager` function.
                If ``None`` and ``circuit`` is the same object as the circuit saved in the class instance (e.g. from a previous call to ``prepare``),
                the ``custom_boxing_options`` saved in the instance are used.
            observables: If given, the measurements of the circuit are trimmed to the qubits that are
                active in the circuit or in the support of the observables, exactly as when ``prepare`` is called
                with ``trim_measurements=True`` and the same observables. If ``None`` (default), all the qubits
                are measured.

                .. warning::
                    Pass ``observables`` if and only if ``trim_measurements=True`` is passed to
                    ``prepare``, together with the same observables. The measured qubits change
                    the boxing, so the refs of the noise models of the returned boxed circuit differ from those of
                    a circuit boxed with a different choice. The bounds then do not match the learned noise
                    that ``prepare`` looks for.

        Returns:
            * The boxed circuit.
            * A dict mapping the ref of each noise model to the Pauli error terms to consider.
              Can be given as the ``noise_model_paulis`` input of the SLC bounds functions.

        Raises:
            ValueError: If the circuit has unbounded parameters.
            ValueError: If ``custom_boxing_options["inject_noise_strategy"]`` is specified and is not ``"individual_modification"``.
            ValueError: If ``custom_boxing_options`` is a callable, since the
                SLC bounds require the ``inject_noise_strategy`` boxing option.
            ValueError: If ``observables`` is given and no qubit is active or observed.
        """
        if circuit.parameters:
            raise ValueError("Can't compute bounds on a circuit with unbounded parameters.")

        resolved_options: dict | Callable[[QuantumCircuit], QuantumCircuit] | None = (
            custom_boxing_options
        )
        if resolved_options is None and circuit is self.circuit:
            resolved_options = self.custom_boxing_options
        if resolved_options is not None and not isinstance(resolved_options, dict):
            raise ValueError(
                "custom_boxing_options cannot be a callable when computing SLC bounds, "
                "since the SLC bounds require the ``inject_noise_strategy`` boxing option."
            )
        custom_boxing_options = {} if resolved_options is None else copy.deepcopy(resolved_options)
        if custom_boxing_options.get("inject_noise_strategy", None) is None:
            custom_boxing_options["inject_noise_strategy"] = "individual_modification"
        elif custom_boxing_options["inject_noise_strategy"] != "individual_modification":
            raise ValueError(
                'custom_boxing_options["inject_noise_strategy"] must be ``individual_modification`` in order to compute slc bounds.'
            )

        boxed_circuit = self._get_saved_boxed_circuit(circuit, custom_boxing_options, observables)
        if boxed_circuit is None:
            prepared_circuit = circuit.remove_final_measurements(inplace=False)
            meas_qubits = (
                None
                if observables is None
                else derive_meas_qubits(prepared_circuit, observables, custom_boxing_options)
            )
            boxed_circuit = self._box_circuit(prepared_circuit, custom_boxing_options, meas_qubits)
            self.circuit = circuit
            self.meas_qubits = meas_qubits
            self.custom_boxing_options = custom_boxing_options
            self.boxed_circuit = boxed_circuit
        pec_layers = [
            layer
            for layer in self.find_unique_layers(
                circuit, custom_boxing_options, observables=observables
            )
            if get_annotation(layer.operation, InjectNoise)
        ]

        noise_model_paulis = generate_noise_model_paulis(pec_layers, coupling_map, circuit)
        return boxed_circuit, noise_model_paulis

    def set_slc_local_scales(
        self,
        local_scales: dict[str, np.ndarray],
        reduced_gamma: float,
        reduced_bias: float | None = None,
    ) -> None:
        """Set the shaded light-cone (SLC) local scales and reduced gamma on the instance.

        These values determine which individual Pauli error terms are mitigated and at what cost
        when ``noise_gain="slc_local_scales"`` is passed to :meth:`prepare`.

        The parameters ``local_scales``, ``reduced_gamma``, and ``reduced_bias`` can be computed using the
        :mod:`qiskit_mitigation.slc` module. See the package guides for more information.
        A summary of the computation flow is shown below.

        1. Call :meth:`generate_slc_bounds_computation_input` with the target circuit to obtain
           the boxed circuit and ``noise_model_paulis``.
        2. Compute the bounds to pass to :func:`qiskit_mitigation.slc.bounds.compute_local_scales`.
           At least one direction is required. Examples:

           - **Forward only** (optionally tightened)::

               bounds = compute_forward_bounds(boxed_circuit, noise_model_paulis, observable)
               bounds = tighten_with_speed_limit(bounds, boxed_circuit, noise_model_paulis, observable)  # optional

           - **Backward only**::

               bounds = compute_backward_bounds(boxed_circuit, noise_model_paulis)

           - **Both directions merged** (use :func:`qiskit_mitigation.slc.bounds.merge_bounds`)::

               bounds = merge_bounds(
                   boxed_circuit,
                   tighten_with_speed_limit(
                       compute_forward_bounds(boxed_circuit, noise_model_paulis, observable),
                       boxed_circuit, noise_model_paulis, observable,
                   ),
                   compute_backward_bounds(boxed_circuit, noise_model_paulis),
                   noise_maps,
               )

        3. Call :func:`qiskit_mitigation.slc.bounds.compute_local_scales` with either a
           ``sampling_cost_budget`` (upper bound on gamma^2) or a ``bias_tolerance`` (upper bound
           on the remaining bias) to obtain ``local_scales``, ``sampling_cost``, and
           ``reduced_bias``. Pass ``sqrt(sampling_cost)`` as ``reduced_gamma``::

               local_scales, sampling_cost, reduced_bias = compute_local_scales(
                   boxed_circuit, bounds, noise_maps, sampling_cost_budget=<budget>
               )
               pec.set_slc_local_scales(local_scales, float(np.sqrt(sampling_cost)), reduced_bias)

        Args:
            local_scales: Dict mapping each box ref to an array of per-term local scales,
                indicating which individual error terms to mitigate.
            reduced_gamma: The square root of the sampling cost overhead (gamma) associated with
                the given ``local_scales``.
            reduced_bias: The remaining bias on expectation values for the given ``local_scales``.
                If ``None``, no bias value is stored.
        """
        self._slc_local_scales = local_scales
        self._slc_reduced_gamma = reduced_gamma
        self._slc_bias = reduced_bias

    @staticmethod
    def calculate_gamma(
        boxed_circuit: QuantumCircuit,
        noise_maps: dict[str, PauliLindbladMap],
        noise_factor: float,
    ) -> float:
        """Calculate the PEC gamma factor of a circuit based on a noise model.

        The returned gamma is that associated with the inverse noise maps needed
        to cancel the noise in the circuit.

        Args:
            boxed_circuit: The annotated circuit to calculate the PEC gamma for.
            noise_maps: Mapping between layer ref to a noise model
            noise_factor: The noise factor of the noise amplification.

        Returns:
            The PEC gamma factor.
        """
        gamma = 1.0
        for instr in boxed_circuit:
            if annot := get_annotation(instr.operation, InjectNoise):
                ref = annot.ref
                try:
                    noise_model = noise_maps[ref]
                except KeyError as ex:
                    raise ValueError(
                        f"Noise model is missing for layer with reference {ref}"
                    ) from ex
                # scale the noise by noise_factor
                noise_model = noise_model.scale_rates(noise_factor)
                gamma *= noise_model.inverse().gamma()
        return gamma

    @staticmethod
    def _process_broadcasted_expectation_values_pec(
        data: np.ndarray,
        observables: ObservablesArray,
        param_shape: tuple[int, ...],
        param_basis_pairs: list[tuple[tuple[int, ...], str]],
        pec_gamma: float,
        pec_signs: np.ndarray,
        trex_scale_factors: dict[str, float] | None = None,
        postselect_mask: np.ndarray | None = None,
    ) -> tuple[
        np.typing.NDArray[np.float64], np.typing.NDArray[np.float64], np.typing.NDArray[np.float64]
    ]:
        """Process expectation values for a single pec mitigated item result.

        Calculate the expectation values for an item in which the observables and parameters
        were broadcasted.

        Args:
            data: The pec mitigated result data to process.
            observables: The observables to calculate expectation values for.
            param_shape: The shape of the parameter values in the original PUB.
            param_basis_pairs: The map between params ndindexes to basis.
            pec_gamma: Gamma factor for PEC mitigation.
            pec_signs: A boolean array indicating for each randomization, for each noise term whether
                it was injected in this randomizationsigns for PEC mitigation.
            trex_scale_factors: A dictionary mapping each observable term to its scale factor for TREX mitigation.
            postselect_mask: A boolean mask indicating which shots to keep or discard.

        Returns:
            A tuple ``(exp_vals, stds, ensemble_stds)``, where ``exp_vals`` are expectation values,
            ``stds`` are standard errors estimated from the spread between different
            randomizations, and ``ensemble_stds`` are standard errors estimated from the shots of
            all the randomizations combined.

        Raises:
            ValueError: If ``param_shape`` and ``observables.shape`` cannot be broadcasted against
                each other.
        """
        # Get number of randomizations and shots per randomization
        num_randomizations = data.shape[0]
        shots_per_randomization = data.shape[-2]

        # Build efficient lookup: param_ndindex -> list of (measurement_basis, config_idx)
        # This allows us to find all available measurement bases for a given parameter
        config_lookup: dict[tuple, list] = {}
        for config_idx, (param_ndindex, basis_label) in enumerate(param_basis_pairs):
            config_lookup.setdefault(tuple(param_ndindex), []).append(
                (Pauli(basis_label), config_idx)
            )

        try:
            output_shape = np.broadcast_shapes(param_shape, observables.shape)
        except ValueError as ex:
            raise ValueError(
                f"Cannot broadcast ``param_shape`` {param_shape} and ``observables`` shape "
                f"{observables.shape}"
            ) from ex

        # Compute expectation values for all observables
        exp_vals = np.empty(output_shape, dtype=float)
        stds = np.empty(output_shape, dtype=float)
        ensemble_stds = np.empty(output_shape, dtype=float)

        # Loop over the broadcast output shape
        for bcast_index in np.ndindex(output_shape):
            # Unbroadcast to get the actual parameter and observable indices
            param_index = PEC._unbroadcast_index(bcast_index, param_shape)
            obs_index = PEC._unbroadcast_index(bcast_index, observables.shape)

            # Get the observable for this index
            observable = observables[obs_index]

            # Get the available (measurement_basis, config_idx) pairs for this parameter index
            try:
                param_basis_list = config_lookup[param_index]  # type: ignore[index]
            except KeyError as ex:
                raise ValueError(
                    f"No measurement basis configurations found for parameter index {param_index}"
                ) from ex

            exp_val = 0.0
            ensemble_variance = 0.0
            twirl_variance = 0.0
            for observable_term, coeff in observable.items():
                # Find which basis can measure this term
                pauli_basis = Pauli(_convert_pauli_basis(observable_term))

                # Use _identify_measure_basis to find the configuration index directly
                config_idx = _identify_measure_basis(pauli_basis, param_basis_list)

                # get the signs for this configuration
                pec_signs_datum = pec_signs[:, config_idx, :]

                # Get measurement data for this configuration
                # Shape: (num_randomizations, shots, num_qubits)
                datum = data[:, config_idx, :, :]
                mask = postselect_mask[:, config_idx, :] if postselect_mask is not None else None
                term_exp_val, term_ensemble_variance, term_twirl_variance = (
                    _compute_single_term_exp_val_with_twirl_variance(
                        observable_term, datum, pec_signs_datum, postselect_mask=mask
                    )
                )

                # Calculate scale factor in case TREX mitigation is used
                term_scale_factor = (
                    trex_scale_factors[observable_term] if trex_scale_factors is not None else 1
                )

                # Variances of the term's expectation value. When there is a single
                # randomization the two are equal.
                term_ensemble_var, term_twirl_var = _compute_single_term_variances_of_mean(
                    term_ensemble_variance,
                    term_twirl_variance,
                    num_randomizations,
                    shots_per_randomization,
                    postselect_mask=mask,
                )

                # Accumulate with coefficient
                exp_val += coeff * term_exp_val * term_scale_factor
                ensemble_variance += (
                    (coeff**2) * term_ensemble_var * pec_gamma**2 * (term_scale_factor**2)
                )
                twirl_variance += (
                    (coeff**2) * term_twirl_var * pec_gamma**2 * (term_scale_factor**2)
                )

            exp_vals[bcast_index] = exp_val * pec_gamma
            ensemble_stds[bcast_index] = np.sqrt(ensemble_variance)
            stds[bcast_index] = np.sqrt(twirl_variance)

        return exp_vals, stds, ensemble_stds

    @staticmethod
    def create_instance_from_passthrough_data(
        passthrough: dict[str, Any], trex: TREX | None = None
    ) -> PEC:
        """Create a PEC instance from a passthrough dictionary loaded from a quantum program execution result.

        Args:
            passthrough: Passthrough_data dictionary loaded from a quantum program execution result.
            trex: A TREX instance containing a calibration circuit results executed in the same quantum program.
                Should remain ``None`` in case TREX mitigation was not used or a TREX calibration was not executed as
                part of the same quantum program.

        Returns:
            A PEC instance.
        """
        if (mitigation_type := passthrough.get("mitigation")) is None or mitigation_type != "pec":
            raise ValueError("'mitigation' field of the passthrough_data must be 'pec'")
        if (version := passthrough.get("version")) is None:
            raise ValueError("Missing 'version' in passthrough data.")
        if (observables := passthrough.get("observables")) is None:
            raise ValueError("Missing 'observables' in passthrough data.")
        param_basis_pairs = passthrough.get("param_basis_pairs")
        param_shape = passthrough.get("param_shape")
        if (broadcast_obs_and_params := passthrough.get("broadcast_obs_and_params")) is None:
            raise ValueError("Missing 'broadcast_obs_and_params' in passthrough data.")
        meas_bases = passthrough.get("meas_bases")
        if (program_item_index := passthrough.get("program_item_index")) is None:
            raise ValueError("Missing 'program_item_index' in passthrough data.")
        if (passthrough.get("trex_calibration", False)) and trex is None:
            raise ValueError(
                "TREX calibration was added to the quantum program at preparation but not supplied."
            )
        if (gamma := passthrough.get("pec_gamma")) is None:
            raise ValueError("Missing 'pec_gamma' in passthrough data.")

        slc_reduced_bias = passthrough.get("pec_slc_bias")

        pec = PEC()
        pec.VERSION = version
        pec.observables = ObservablesArray.coerce(observables)
        pec.param_basis_pairs = param_basis_pairs
        pec.param_shape = param_shape
        pec.broadcast_obs_and_params = broadcast_obs_and_params
        pec.meas_bases = meas_bases
        pec.meas_qubits = passthrough.get("meas_qubits")
        pec.circuit_num_qubits = passthrough.get("circuit_num_qubits")
        pec._program_item_index = program_item_index
        pec.gamma = gamma
        pec.trex = trex
        pec._slc_bias = slc_reduced_bias

        return pec

    @staticmethod
    def compute_expectation_value_pec(
        item_result: QuantumProgramItemResult,
        observables: ObservablesArray | Sequence[SparsePauliOp],
        gamma: float,
        param_shape: tuple[int, ...] | None = None,
        param_basis_pairs: list[tuple[tuple[int, ...], str]] | None = None,
        meas_bases: Sequence[Pauli] | Sequence[str] | PauliList | None = None,
        broadcast_obs_and_params: bool = False,
        measure_noise_data: PauliLindbladMap | np.ndarray | None = None,
        meas_qubits: list[int] | None = None,
        circuit_num_qubits: int | None = None,
        postselect_mask_function: Callable[[QuantumProgramItemResult], np.ndarray] | None = None,
    ) -> PubResult:
        """Process expectation values for a single pec mitigated item result.

        This function can be used to calculate expectation values for a single pec mitigated item result without instantiating a new class instance.

        Args:
            item_result: The item result.
            observables: The observables to calculate expectation values for.
            gamma: The gamma factor of the learned noise model for the executed circuit.
            param_shape: The shape of the parameter values.
            param_basis_pairs: The map between params ndindexes to measure basis.
            meas_bases: A list of the measured Pauli bases. The ``i`` th item is a measurement basis assumed to
                correspond to the ``i`` th slice of the data in ``item_result``.
            broadcast_obs_and_params: Whether to broadcast observables and parameter values.
            measure_noise_data: Measurement noise calibration data for TREX mitigation.
            meas_qubits: Sorted list of the circuit qubit indices that were measured, if the task was
                prepared with ``trim_measurements=True`` (available as ``task.meas_qubits``). Must be
                given together with ``circuit_num_qubits``. If ``None``, all the qubits are assumed to
                be measured, which gives wrong results for trimmed data.
            circuit_num_qubits: The total number of qubits in the circuit. Used together with
                ``meas_qubits`` to expand the data back to the full width. Must be given together
                with ``meas_qubits``.
            postselect_mask_function: A function that computes a postselection mask from the item result,
                used to filter shots from the result. For example, :meth:`.PostSelector.compute_mask`.

        Returns:
            A PubResult which contains ``evs`` and ``std`` as fields in its data, where ``evs`` are expectation values,
            and ``std`` are the standard deviation of the expectation values.
            If ``broadcast_obs_and_params`` is set to True, the data will contain also a ``twirl_stds`` field which is
            the standard error estimated from the spread between different randomizations.

        Raises:
            ValueError: If ``item_result`` has no ``'_meas'`` key.
            ValueError: If ``item_result['_meas']`` has invalid number of axes.
            ValueError: If ``item_result`` has no ``'pauli_signs'`` key and ``gamma`` is not ``1``.
            ValueError: If ``param_shape`` and ``observables.shape`` cannot be broadcasted against
                each other.
            ValueError: If only one of ``meas_qubits`` and ``circuit_num_qubits`` is given.
        """
        try:
            data = item_result["_meas"].copy()
        except KeyError as ex:
            raise ValueError("Dedicated creg ``'_meas'`` is missing from the results.") from ex

        # Apply the measurement flips and expand the compressed measurement data back to
        # full-circuit width, so that all downstream postprocessing can use the observable qubit
        # indices without any remapping.
        data = _expand_meas_data_and_apply_flips(
            data, item_result.get("measurement_flips._meas", None), meas_qubits, circuit_num_qubits
        )

        postselect_mask = (
            postselect_mask_function(item_result) if postselect_mask_function is not None else None
        )

        # extract pec_old signs if present
        pec_signs = item_result.get("pauli_signs", None)
        if pec_signs is None:
            if gamma != 1:
                raise ValueError(
                    "Results must contain ``'pauli_signs'`` in the data if PEC is used."
                )
            # A circuit without noisy layers (e.g. no entanglers) has no injected noise, so the
            # samplex emits no signs. An empty noise-terms axis gives every randomization sign +1.
            pec_signs = np.zeros((*data.shape[:-2], 0), dtype=bool)

        trex_scale_factors = (
            TREX.trex_factors_each_term(measure_noise_data, observables)
            if measure_noise_data is not None
            else None
        )

        if broadcast_obs_and_params:
            if param_basis_pairs is None or param_shape is None:
                raise ValueError(
                    "``param_basis_pairs`` or ``param_shape`` is None while broadcasting of observables and parameters is True."
                )
            if data.ndim != 4:
                # Shape: (num_randomizations, num_configs, shots, num_bits)
                # where num_configs is the total number of (param_index, basis) pairs
                raise ValueError(
                    f"``item_result['_meas']`` has ``{data.ndim}`` axes, expected ``4``."
                )

            if isinstance(observables, SparsePauliOp):
                observables = ObservablesArray.coerce(observables)

            exp_vals, twirl_stds, ensemble_stds = PEC._process_broadcasted_expectation_values_pec(
                data,
                observables,
                param_shape,
                param_basis_pairs,
                gamma,
                pec_signs,
                trex_scale_factors,
                postselect_mask=postselect_mask,
            )
            data_bin = DataBin(
                evs=exp_vals, stds=ensemble_stds, twirl_stds=twirl_stds, shape=exp_vals.shape
            )
            return PubResult(data=data_bin)

        if meas_bases is None:
            raise ValueError(
                "meas_bases is None while broadcasting of observables and parameters is False."
            )
        if data.ndim < 4 or data.ndim > 5:
            # Shape: (num_randomizations, num_bases, num_parameters, shots, num_bits)
            # if there are no parameters the shape is (num_randomizations, num_bases, shots, num_bits)
            raise ValueError(
                f"``item_result['_meas']`` has ``{data.ndim}`` axes, expected ``4`` or ``5``."
            )

        if isinstance(observables, ObservablesArray):
            observables = [
                SparsePauliOp.from_sparse_observable(sparse_obs)
                for sparse_obs in observables.ravel().sparse_observables_array()
            ]

        exp_val_and_std = executor_expectation_values(
            data,
            (observables, meas_bases),
            meas_basis_axis=1,
            avg_axis=0,
            pauli_signs=pec_signs,
            gamma_factor=gamma,
            rescale_factors=trex_scale_factors,
            postselect_mask=postselect_mask,
        )

        exp_vals, ensemble_variances = (np.array(x) for x in zip(*exp_val_and_std, strict=True))
        ensemble_stds = np.sqrt(ensemble_variances)
        data_bin = DataBin(evs=exp_vals, stds=ensemble_stds, shape=exp_vals.shape)
        return PubResult(data=data_bin)


# Both versions share the same postprocessor. Version 0.2 exists because older releases
# do not support it.
VERSION_TO_POSTPROCESSOR = {
    "0.1": PEC.compute_expectation_value_pec,
    "0.2": PEC.compute_expectation_value_pec,
}
