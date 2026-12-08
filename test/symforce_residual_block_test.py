# ----------------------------------------------------------------------------
# SymForce - Copyright 2022, Skydio, Inc.
# This source code is under the Apache 2.0 license found in the LICENSE file.
# ----------------------------------------------------------------------------

from __future__ import annotations

from unittest import mock

import symforce

symforce.set_epsilon_to_symbol()

import symforce.symbolic as sf
from symforce import jacobian_helpers
from symforce import typing as T
from symforce.opt.residual_block import ResidualBlock
from symforce.opt.residual_block import ResidualBlockWithCustomJacobian
from symforce.test_util import TestCase

POSE = sf.Pose3.symbolic("pose")
ROT = sf.Rot3.symbolic("rot")
VECTOR = sf.V3.symbolic("vector")
X = sf.Symbol("x")
Y = sf.Symbol("y")
INPUTS = [POSE, ROT, VECTOR, X]


class SymforceResidualBlockTest(TestCase):
    """
    Test ResidualBlock.compute_jacobians and ResidualBlockWithCustomJacobian.compute_jacobians
    """

    def assert_jacobians_equal(
        self, actual: T.Sequence[sf.Matrix], expected: T.Sequence[sf.Matrix]
    ) -> None:
        self.assertEqual(len(actual), len(expected))
        for actual_jacobian, expected_jacobian in zip(actual, expected, strict=True):
            self.assertEqual(actual_jacobian.shape, expected_jacobian.shape)
            self.assertEqual(actual_jacobian.to_flat_list(), expected_jacobian.to_flat_list())

    def assert_skipping_matches_differentiating_all(self, block: ResidualBlock) -> None:
        expected = jacobian_helpers.tangent_jacobians(block.residual, INPUTS)
        if isinstance(block, ResidualBlockWithCustomJacobian):
            expected = [
                block.custom_jacobians.get(input_element, jacobian)
                for input_element, jacobian in zip(INPUTS, expected, strict=True)
            ]
        self.assert_jacobians_equal(block.compute_jacobians(INPUTS), expected)

    def test_skipping_matches_differentiating_all_for_block_using_some_inputs(self) -> None:
        self.assert_skipping_matches_differentiating_all(
            ResidualBlock(residual=sf.V3(POSE.inverse() * VECTOR) * X)
        )

    def test_skipping_matches_differentiating_all_for_block_using_no_inputs(self) -> None:
        self.assert_skipping_matches_differentiating_all(ResidualBlock(residual=sf.V2(Y, Y**2)))

    def test_skipping_matches_differentiating_all_for_block_using_all_inputs(self) -> None:
        self.assert_skipping_matches_differentiating_all(
            ResidualBlock(residual=sf.V3((POSE.R * ROT) * VECTOR) * X + sf.V3(POSE.t) * Y)
        )

    def test_skipping_matches_differentiating_all_for_custom_jacobian_block(self) -> None:
        self.assert_skipping_matches_differentiating_all(
            ResidualBlockWithCustomJacobian(
                residual=sf.V2(Y * X, X),
                custom_jacobians={
                    VECTOR: sf.M23.symbolic("custom"),
                    X: sf.V2(Y, 1),
                },
            )
        )

    def test_custom_jacobian_is_returned_for_input_absent_from_residual(self) -> None:
        vector_jacobian = sf.M23.symbolic("custom")
        block = ResidualBlockWithCustomJacobian(
            residual=sf.V2(Y * X, X),
            custom_jacobians={VECTOR: vector_jacobian, X: sf.V2(Y, 1)},
        )

        jacobians = block.compute_jacobians(INPUTS)

        self.assert_jacobians_equal(jacobians[2:3], [vector_jacobian])

    def test_missing_custom_jacobian_for_input_in_residual_raises(self) -> None:
        block = ResidualBlockWithCustomJacobian(
            residual=sf.V2(Y * X, X), custom_jacobians={VECTOR: sf.M23()}
        )

        with self.assertRaises(ValueError):
            block.compute_jacobians(INPUTS)

    def test_independent_inputs_are_not_differentiated(self) -> None:
        block = ResidualBlock(residual=sf.V3(VECTOR) * X)

        with mock.patch.object(
            jacobian_helpers, "tangent_jacobians", wraps=jacobian_helpers.tangent_jacobians
        ) as tangent_jacobians:
            block.compute_jacobians(INPUTS)

        self.assertEqual(tangent_jacobians.call_count, 1)
        self.assertEqual(tangent_jacobians.call_args.args[1], [VECTOR, X])


if __name__ == "__main__":
    TestCase.main()
