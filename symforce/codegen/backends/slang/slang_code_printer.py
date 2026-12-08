# ----------------------------------------------------------------------------
# SymForce - Copyright 2022, Skydio, Inc.
# This source code is under the Apache 2.0 license found in the LICENSE file.
# ----------------------------------------------------------------------------

import sympy
from sympy.codegen.ast import float32
from sympy.codegen.ast import real
from sympy.printing.c import C11CodePrinter

import symforce.internal.symbolic as sf
from symforce import typing as T


class SlangCodePrinter(C11CodePrinter):
    """
    SymForce code printer for Slang. Based on the SymPy C printer with Slang/HLSL math intrinsics.

    Only float is supported: Slang reads unsuffixed literals as float, so double code would lose
    precision in its constants.
    """

    def __init__(
        self,
        settings: T.Optional[T.Dict[str, T.Any]] = None,
        override_methods: T.Optional[T.Dict[sympy.Function, str]] = None,
    ) -> None:
        # Slang has no M_PI style macros. Pi prints as float.getPi(), and other constants as
        # literals.
        super().__init__(dict(settings or {}, type_aliases={real: float32}, math_macros={}))

        self.override_methods = override_methods or {}
        for expr, name in self.override_methods.items():
            self._set_override_methods(expr, name)

    @staticmethod
    def _get_func_suffix(type_: T.Any) -> str:
        # Slang overloads math intrinsics (sin, cos, sqrt, pow, floor, max, min, atan2, abs)
        # without C float suffixes like sinf/cosf/powf.
        return ""

    def _set_override_methods(self, expr: sympy.Function, name: str) -> None:
        method_name = f"_print_{str(expr)}"

        def _print_expr(expr: sympy.Expr) -> str:
            expr_string = ", ".join(map(self._print, expr.args))
            return f"{name}({expr_string})"

        setattr(self, method_name, _print_expr)

    @staticmethod
    def _print_Pi(expr: sympy.core.numbers.Pi) -> str:
        return "float.getPi()"

    def _print_NumberSymbol(self, expr: sympy.NumberSymbol) -> str:
        return self._print_Float(sympy.Float(expr.evalf(17)))

    def _print_ImaginaryUnit(self, expr: sympy.Expr) -> str:
        raise NotImplementedError(
            "You tried to print an expression that contains the imaginary unit `i`. SymForce does "
            "not support complex numbers in Slang"
        )

    def _print_Heaviside(self, expr: sympy.Heaviside) -> str:  # type: ignore[override]
        return "{0}*(((({1}) >= 0) ? 1 : 0) - ((({1}) < 0) ? 1 : 0) + 1)".format(
            self._print_Float(sympy.S(0.5)), self._print(expr.args[0])
        )

    def _print_Max(self, expr: sympy.Max) -> str:
        if len(expr.args) == 1:
            return self._print(expr.args[0])
        return f"max({self._print(expr.args[0])}, {self._print(sympy.Max(*expr.args[1:]))})"

    def _print_Min(self, expr: sympy.Min) -> str:
        if len(expr.args) == 1:
            return self._print(expr.args[0])
        return f"min({self._print(expr.args[0])}, {self._print(sympy.Min(*expr.args[1:]))})"

    def _print_Abs(self, expr: sympy.Abs) -> str:
        return f"abs({self._print(expr.args[0])})"

    def _print_Pow(self, expr: sympy.Pow, rational: bool = False) -> str:
        base, exp = expr.args
        if base.is_Integer:
            # Slang math intrinsics such as sqrt and pow take only floating-point arguments.
            base = sympy.Float(base)
        one = self._print_Float(sympy.S(1.0))
        if exp == 2:
            b = self._print(base)
            return f"(({b}) * ({b}))"
        if exp == -1:
            return f"({one} / ({self._print(base)}))"
        if exp == -2:
            b = self._print(base)
            return f"({one} / (({b}) * ({b})))"
        if isinstance(exp, sympy.Integer) and abs(int(exp)) <= 6:
            n = int(exp)
            b = self._print(base)
            prod = " * ".join([f"({b})"] * abs(n))
            return f"({prod})" if n > 0 else f"({one} / ({prod}))"
        if exp == sympy.Rational(1, 2):
            return f"sqrt({self._print(base)})"
        if exp == sympy.Rational(-1, 2):
            return f"rsqrt({self._print(base)})"
        if exp == sympy.Rational(3, 2):
            b = self._print(base)
            return f"(({b}) * sqrt({b}))"
        if exp == sympy.Rational(-3, 2):
            b = self._print(base)
            return f"({one} / (({b}) * sqrt({b})))"
        return f"pow({self._print(base)}, {self._print(exp)})"

    def _print_MatrixElement(self, expr: sympy.matrices.expressions.matexpr.MatrixElement) -> str:
        return "{}[int({})]".format(
            expr.parent, self._print(expr.j + expr.i * expr.parent.shape[1])
        )

    def _print_SignNoZero(self, expr: sf.SymPySignNoZero) -> str:
        one = self._print_Float(sympy.S(1.0))
        return f"copysign({one}, {self._print(expr.args[0])})"

    def _print_CopysignNoZero(self, expr: sf.SymPyCopysignNoZero) -> str:
        return f"copysign({self._print(expr.args[0])}, {self._print(expr.args[1])})"
