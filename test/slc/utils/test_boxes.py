# This code is a Qiskit project.
#
# (C) Copyright IBM 2025, 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for BoxOp instruction utilities."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.circuit import BoxOp, QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit_mitigation.slc.utils.boxes import box_op_inverse, split_box_at_noise
from samplomatic import InjectNoise, Twirl


def test_box_op_inverse(subtests) -> None:
    """Test inverting a BoxOp inside a QuantumCircuit.

    Note: the box_op_inverse monkeypatch of BoxOp.inverse is done as part of qiskit_mitigation.slc's
    package-level initialization, so we must ensure that package gets imported!

    Args:
        subtests: the pytest-subtests fixture.
    """
    circ = QuantumCircuit(4)
    with circ.box():
        circ.s(0)
        circ.rx(0.1, 1)
        circ.rzz(0.1, 2, 3)

    box_op = circ.data[0].operation

    expected_inverted_box = QuantumCircuit(4)
    expected_inverted_box.sdg(0)
    expected_inverted_box.rx(-0.1, 1)
    expected_inverted_box.rzz(-0.1, 2, 3)

    with subtests.test("direct"):
        box_op_inv = box_op_inverse(box_op, annotated=False)
        assert np.allclose(Operator(box_op_inv.body).data, Operator(expected_inverted_box).data)

    with subtests.test("annotated=True") and pytest.raises(NotImplementedError):
        box_op_inverse(box_op, annotated=True)

    circ_inv = circ.inverse()

    with subtests.test("in-situ"):
        actual_inverted_box = circ_inv.data[0].operation
        assert isinstance(actual_inverted_box, BoxOp)

        assert np.allclose(
            Operator(actual_inverted_box.body).data, Operator(expected_inverted_box).data
        )

        assert circ_inv.inverse() == circ


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize(
    ("site", "dressing", "expected_before"),
    [
        ("after", None, ["h", "cx", "s", "t", "barrier", "x"]),
        ("after", "left", ["h", "cx", "s", "t", "barrier", "x"]),
        ("after", "right", ["h", "cx", "s", "t", "barrier", "x"]),
        ("before", None, []),
        ("before", "right", []),
        # NOTE: the T gate belongs to the dressing even though it gets added after the CX gate,
        # while the X gate does not because of the barrier
        ("before", "left", ["h", "t"]),
    ],
)
def test_split_box_at_noise(
    site: str, dressing: str | None, expected_before: list[str], inverted: bool
) -> None:
    """Test splitting a box at the location of its noise."""
    body = QuantumCircuit(4)
    body.h(0)
    body.cx(0, 1)
    body.s(0)
    body.t(2)
    body.barrier(3)
    body.x(3)

    annotations = [InjectNoise("noise", "box", site)]
    if dressing is not None:
        annotations.append(Twirl(dressing=dressing))
    box_op = BoxOp(body, annotations=annotations)

    expected = (
        [inst for inst in body if inst.name in expected_before],
        [inst for inst in body if inst.name not in expected_before],
    )
    if inverted:
        box_op = box_op_inverse(box_op)
        # the noise splits the inverted box into the inverses of the two parts in reverse order
        expected = tuple(
            [inst.replace(operation=inst.operation.inverse()) for inst in part[::-1]]
            for part in expected[::-1]
        )

    assert split_box_at_noise(box_op, inverted=inverted) == expected
