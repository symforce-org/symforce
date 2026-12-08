# ----------------------------------------------------------------------------
# SymForce - Copyright 2022, Skydio, Inc.
# This source code is under the Apache 2.0 license found in the LICENSE file.
# ----------------------------------------------------------------------------

import symforce

symforce.set_epsilon_to_symbol()

import functools

import symforce.symbolic as sf
from symforce import path_util
from symforce import typing as T
from symforce.codegen import Codegen
from symforce.codegen import CodeGenerationException
from symforce.codegen.backends.slang import SlangConfig
from symforce.test_util import TestCase
from symforce.test_util.backend_coverage_expressions import backend_test_function

TEST_DATA_DIR = (
    path_util.symforce_data_root(__file__)
    / "test"
    / "symforce_function_codegen_test_data"
    / symforce.get_symbolic_api()
    / "symforce_slang_codegen_test"
)


class SymforceSlangCodegenTest(TestCase):
    """
    Tests code generation with the Slang backend
    """

    def test_codegen(self) -> None:
        output_dir = self.make_output_dir("symforce_slang_codegen_test_")

        def slang_func(
            a: sf.Scalar, b: sf.V3, c: sf.M22, d: sf.V5, g: sf.DataBuffer
        ) -> T.Tuple[sf.Scalar, sf.V3, sf.M22, sf.V5]:
            return a + g[0], b, c, d

        output_names = ("a_out", "b_out", "c_out", "d_out")

        Codegen.function(
            slang_func,
            config=SlangConfig(builtin_vector_variables={"b", "c", "b_out", "c_out"}),
            name="slang_func",
            output_names=output_names,
        ).generate_function(output_dir, skip_directory_nesting=True)

        # Returning a builtin vector variable works
        Codegen.function(
            slang_func,
            config=SlangConfig(builtin_vector_variables={"b_out", "c_out"}),
            name="slang_func_return_vec",
            output_names=output_names,
            return_key="b_out",
        ).generate_function(output_dir, skip_directory_nesting=True)

        # Using Slang vectors for arguments > 4 elements should fail
        with self.assertRaises(CodeGenerationException):
            Codegen.function(
                slang_func,
                config=SlangConfig(builtin_vector_variables={"d"}),
                output_names=output_names,
            ).generate_function(output_dir, skip_directory_nesting=True)

        Codegen.function(
            functools.partial(backend_test_function, []),
            config=SlangConfig(),
            name="backend_test_function",
        ).generate_function(output_dir, skip_directory_nesting=True)

        self.compare_or_update_directory(output_dir, TEST_DATA_DIR)


if __name__ == "__main__":
    SymforceSlangCodegenTest.main()
