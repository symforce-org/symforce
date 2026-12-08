# ----------------------------------------------------------------------------
# SymForce - Copyright 2022, Skydio, Inc.
# This source code is under the Apache 2.0 license found in the LICENSE file.
# ----------------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field

import symforce.symbolic as sf
from symforce import jacobian_helpers
from symforce import typing as T
from symforce.ops import LieGroupOps
from symforce.ops import StorageOps


def _independent_inputs(residual: sf.Matrix, inputs: T.Sequence[T.Element]) -> T.List[bool]:
    """
    For each input, returns true if none of the input's symbols appear in the residual
    """
    residual_symbols = sf.S(residual.mat).free_symbols
    return [
        all(
            sf.S(element).free_symbols.isdisjoint(residual_symbols)
            for element in StorageOps.to_storage(input_element)
        )
        for input_element in inputs
    ]


def _zero_jacobian(residual: sf.Matrix, input_element: T.Element) -> sf.Matrix:
    return sf.M.zeros(LieGroupOps.tangent_dim(residual), LieGroupOps.tangent_dim(input_element))


@dataclass
class ResidualBlock:
    """
    A single residual vector, with associated extra values.  The extra values are not used in the
    optimization, but are intended to be additional outputs used for debugging or other purposes.
    """

    residual: sf.Matrix
    extra_values: T.Optional[T.Dataclass] = None
    metadata: T.Optional[T.Dict[str, T.Any]] = None
    # When creating an `OptimizationProblem`, all residual blocks with the same factor_name will
    # be split out into a separate factor from the main optimization problem factor.
    factor_name: T.Optional[str] = None

    def compute_jacobians(
        self,
        inputs: T.Sequence[T.Element],
        residual_name: T.Optional[str] = None,
        key_names: T.Optional[T.Sequence[str]] = None,
        epsilon: T.Scalar = sf.epsilon(),
    ) -> T.Sequence[sf.Matrix]:
        """
        Compute the jacobians of this residual block with respect to a sequence of inputs

        Args:
            inputs: Sequence of inputs to differentiate with respect to
            residual_name: Optional human-readable name of the residual to be used for debug
                           messages
            key_names: Optional sequence of human-readable names for the inputs to be used for debug
                       messages
            epsilon: Scalar argument that will be used if tangent_D_storage or
                     storage_D_tangent require epsilon arguements.

        Returns:
            Sequence of jacobians of the residual with respect to each entry in inputs, zero without
            differentiating for each input whose storage shares no free symbols with the residual
        """
        independent = _independent_inputs(self.residual, inputs)
        dependent_inputs = [
            input_element for input_element, skip in zip(inputs, independent) if not skip
        ]
        dependent_jacobians = iter(
            jacobian_helpers.tangent_jacobians(self.residual, dependent_inputs, epsilon=epsilon)
        )
        return [
            _zero_jacobian(self.residual, input_element) if skip else next(dependent_jacobians)
            for input_element, skip in zip(inputs, independent)
        ]

    def set_metadata(self, key: str, value: T.Any) -> ResidualBlock:
        """
        Sets a metadata field of the residual block and returns the residual block.
        """
        if self.metadata is None:
            self.metadata = {key: value}
        else:
            self.metadata[key] = value
        return self

    def set_factor_name(self, name: T.Optional[str]) -> ResidualBlock:
        """
        Sets the factor name of the residual block and returns the residual block.
        """
        self.factor_name = name
        return self


@dataclass
class ResidualBlockWithCustomJacobian(ResidualBlock):
    """
    A residual block, with a custom jacobian for the residual

    This should generally only be used if you want to override the jacobian computed by SymForce,
    e.g. to stop derivatives with respect to certain variables or directions, or because the
    jacobian can be analytically simplified in a way that SymForce won't do automatically.  The
    ``custom_jacobians`` field should then be filled out with a mapping from all inputs to the
    residual which may be differentiated with respect to, to the desired jacobian of the residual
    with respect to each of those inputs.
    """

    custom_jacobians: T.Dict[T.Element, sf.Matrix] = field(default_factory=dict)

    def compute_jacobians(
        self,
        inputs: T.Sequence[T.Element],
        residual_name: T.Optional[str] = None,
        key_names: T.Optional[T.Sequence[str]] = None,
        epsilon: T.Scalar = sf.epsilon(),
    ) -> T.Sequence[sf.Matrix]:
        """
        Compute the jacobians of this residual block with respect to a sequence of inputs

        Args:
            inputs: Sequence of inputs to differentiate with respect to
            residual_name: Optional human-readable name of the residual to be used for debug
                           messages
            key_names: Optional sequence of human-readable names for the inputs to be used for debug
                       messages
            epsilon: Scalar argument that will be used if tangent_D_storage or
                     storage_D_tangent require epsilon arguements.

        Returns:
            Sequence of jacobians of the residual with respect to each entry in inputs, zero without
            differentiating for each input whose storage shares no free symbols with the residual
        """
        independent = _independent_inputs(self.residual, inputs)
        residual_jacobians = []
        for i, input_element in enumerate(inputs):
            if input_element in self.custom_jacobians:
                # The user provided a derivative with respect to this input
                residual_jacobians.append(self.custom_jacobians[input_element])
            elif independent[i]:
                residual_jacobians.append(_zero_jacobian(self.residual, input_element))
            else:
                # The user did not provide a derivative with respect to this input.  So,
                # compute it.  If it's nonzero, raise an error, since the user probably
                # wants to provide custom jacobians for all the variables if they
                # provided one
                residual_input_jacobian = self.residual.jacobian(input_element, epsilon=epsilon)
                if (
                    residual_input_jacobian
                    != sf.matrix_type_from_shape(residual_input_jacobian.shape).zero()
                ):
                    residual_name = residual_name or str(self)

                    if key_names is not None:
                        key_name = key_names[i]
                    else:
                        key_name = str(input_element)

                    raise ValueError(
                        f"The residual `{residual_name}` has a nonzero jacobian with respect to "
                        f"input `{key_name}`.  Custom jacobians were provided for this residual, "
                        "but not for this input variable.  If you wish to use the automatically "
                        "computed jacobian for this input, please compute it using "
                        "`jacobian_helpers.tangent_jacobians(residual, [input])[0]` and add it to "
                        "the custom_jacobians dictionary"
                    )
                residual_jacobians.append(residual_input_jacobian)
        return residual_jacobians
