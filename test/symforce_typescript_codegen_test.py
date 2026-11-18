# ----------------------------------------------------------------------------
# SymForce - Copyright 2022, Skydio, Inc.
# This source code is under the Apache 2.0 license found in the LICENSE file.
# ----------------------------------------------------------------------------

import symforce

symforce.set_epsilon_to_symbol()

import functools

import symforce.symbolic as sf
from symforce import path_util
from symforce.codegen import Codegen
from symforce.codegen import CodeGenerationException
from symforce.codegen.backends.typescript.typescript_config import TypeScriptConfig
from symforce.test_util import TestCase
from symforce.test_util.backend_coverage_expressions import backend_test_function
from symforce.values import Values

TEST_DATA_DIR = (
    path_util.symforce_data_root(__file__)
    / "test"
    / "symforce_function_codegen_test_data"
    / symforce.get_symbolic_api()
    / "symforce_typescript_codegen_test"
)


class SymforceTypeScriptCodegenTest(TestCase):
    """
    Tests code generation with the TypeScript backend
    """

    def test_codegen(self) -> None:
        def vector_multiply(mat33: sf.M33, vec3: sf.V3) -> sf.V3:
            return sf.V3(mat33 * vec3)

        def matrix_multiply(lhs: sf.M33, rhs: sf.M33) -> sf.M33:
            return sf.M33(lhs * rhs)

        output_dir = self.make_output_dir("symforce_typescript_codegen_test_")

        # Generate the vector/matrix function
        Codegen.function(
            vector_multiply,
            config=TypeScriptConfig(),
        ).generate_function(output_dir, skip_directory_nesting=True)

        # Generate the matrix multiplication function
        Codegen.function(
            matrix_multiply,
            config=TypeScriptConfig(),
        ).generate_function(output_dir, skip_directory_nesting=True)

        # Generate the backend test function
        Codegen.function(
            functools.partial(backend_test_function, []),
            config=TypeScriptConfig(),
            name="backend_test_function",
        ).generate_function(output_dir, skip_directory_nesting=True)

        # Generate a function with struct inputs and a struct output
        scale = sf.Symbol("scale")
        offset = sf.V3.symbolic("offset")
        rotation = sf.Rot3.symbolic("R")
        points = [sf.V3.symbolic(f"point{i}") for i in range(2)]
        params = Values(scale=scale, offset=offset, rotation=rotation, points=points)
        transformed = [rotation * point * scale + offset for point in points]
        Codegen(
            inputs=Values(params=params),
            outputs=Values(
                result=Values(
                    points=[
                        Values(point=point, squared_norm=point.squared_norm())
                        for point in transformed
                    ],
                    outer=transformed[0] * transformed[1].T,
                    mean_squared_norm=sum(point.squared_norm() for point in transformed) / 2,
                ),
            ),
            config=TypeScriptConfig(use_eigen_types=True),
            name="struct_function",
        ).generate_function(
            output_dir,
            shared_types=dict(params="external.params_t", result="external.result_t"),
            skip_directory_nesting=True,
        )

        # Generate a function with a struct input whose vectors are plain arrays, and with lists
        # that can't be written as FixedArray
        differing = [Values(first=sf.Symbol("first")), Values(second=sf.Symbol("second"))]
        Codegen(
            inputs=Values(params=Values(scale=scale, points=points, empty=[], differing=differing)),
            outputs=Values(scaled_sum=scale * (points[0] + points[1])),
            config=TypeScriptConfig(),
            name="plain_struct_function",
        ).generate_function(
            output_dir,
            shared_types=dict(params="external.plain_params_t"),
            skip_directory_nesting=True,
        )

        # Functions whose TypeScript types wouldn't compile should fail to generate
        long_list = [sf.Symbol(f"long{i}") for i in range(1000)]
        for name, inputs, outputs, message in (
            # Struct argument names that map to the same type alias
            (
                "colliding_struct_function",
                Values(State=Values(scale=scale)),
                Values(state=Values(doubled=2 * scale)),
                "the same as struct argument State",
            ),
            # A struct argument whose type alias is the FixedArray helper's name
            ("fixed", Values(array=Values(scale=scale)), Values(doubled=2 * scale), "helper"),
            # An array too long for FixedArray
            (
                "long_array_function",
                Values(params=Values(values=long_list)),
                Values(first=long_list[0]),
                "up to 999",
            ),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(CodeGenerationException, message):
                Codegen(
                    inputs=inputs, outputs=outputs, config=TypeScriptConfig(), name=name
                ).generate_function(
                    self.make_output_dir(f"symforce_typescript_codegen_test_{name}_"),
                    skip_directory_nesting=True,
                )

        # Generate a function whose sole output is a top-level list (not wrapped in Values)
        a = sf.V3.symbolic("a")
        b = sf.V3.symbolic("b")
        Codegen(
            inputs=Values(a=a, b=b),
            outputs=Values(points=[a + b, a - b]),
            config=TypeScriptConfig(),
            name="list_output_function",
        ).generate_function(output_dir, skip_directory_nesting=True)

        self.compare_or_update_directory(output_dir, TEST_DATA_DIR)


if __name__ == "__main__":
    SymforceTypeScriptCodegenTest.main()
