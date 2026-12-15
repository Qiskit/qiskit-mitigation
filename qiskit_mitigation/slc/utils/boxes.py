# This code is a Qiskit project.
#
# (C) Copyright IBM 2025.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

# Warning: this module is not documented and it does not have an RST file.
# If we ever publicly expose interfaces users can import from this module,
# we should set up its RST file.

"""Utilities to simplify working with BoxOp instructions.

In the long run these features are likely to be merged into the Qiskit SDK.
"""

from __future__ import annotations

from qiskit.circuit import BoxOp, CircuitInstruction, Qubit
from samplomatic.annotations import DressingMode, InjectionSite, InjectNoise, Twirl
from samplomatic.utils import get_annotation


def box_op_inverse(box_op: BoxOp, annotated: bool = False) -> BoxOp:
    """Inverts a BoxOp.

    .. caution::
       This function is not considered part of the stable API! It will get removed without warning
       or deprecation once the :class:`.BoxOp` implements the :meth:`.Instruction.inverse` method
       natively. See `this issue <https://github.com/Qiskit/qiskit/issues/14473>`_ for more details.

    Args:
        box_op: the instance to invert.
        annotated: whether this instruction is annotated. ``True`` is not supported.

    Returns:
        The inverted box.

    Raises:
        NotImplementedError: if ``annotated=True``.
    """
    if annotated:
        raise NotImplementedError("Cannot invert a BoxOp with annotated=True.")

    inv_box_op = box_op.replace_blocks([box_op.blocks[0].inverse(annotated=False)])

    if box_op.name.endswith("_dg"):
        inv_box_op.name = box_op.name[:-3]
    else:
        inv_box_op.name = box_op.name + "_dg"

    return inv_box_op


def split_box_at_noise(
    box_op: BoxOp, *, inverted: bool = False
) -> tuple[list[CircuitInstruction], list[CircuitInstruction]]:
    """Splits the body of a noisy box at the point where its noise acts.

    :attr:`.InjectNoise.site` is relative to the *hard* content of the box. The single-qubit gates
    which a left-dressed box absorbs into its dressing are not part of that, so the noise of such a
    box acts in between them and the hard content when ``site="before"``.

    .. caution::
       This function is not considered part of the stable API! It may get changed or removed without
       warning or deprecation.

    Args:
        box_op: the box to split. It must have an :class:`.InjectNoise` annotation.
        inverted: whether ``box_op`` is the inverse of the box that its annotations describe. This is
            the case for the boxes of an inverted circuit, since inverting a box does not change its
            annotations.

    Returns:
        The instructions before and after the noise, both in the order in which ``box_op`` applies
        them.
    """
    # NOTE: the annotations describe the original box, so we restore its order of instructions
    body = list(box_op.body)[:: -1 if inverted else 1]

    before: list[CircuitInstruction] = []
    after: list[CircuitInstruction] = []

    if get_annotation(box_op, InjectNoise).site == InjectionSite.AFTER:
        # NOTE: this includes the gates absorbed into a right dressing, even though samplomatic injects
        # the noise before those
        before = body
    elif (twirl := get_annotation(box_op, Twirl)) and twirl.dressing == DressingMode.LEFT:
        # NOTE: this matches how samplomatic identifies the gates to absorb into a left dressing
        hard_qubits: set[Qubit] = set()
        for inst in body:
            if (
                inst.is_standard_gate()
                and len(inst.qubits) == 1
                and hard_qubits.isdisjoint(inst.qubits)
            ):
                before.append(inst)
            else:
                after.append(inst)
                hard_qubits.update(inst.qubits)
    else:
        after = body

    if inverted:
        return after[::-1], before[::-1]
    return before, after
