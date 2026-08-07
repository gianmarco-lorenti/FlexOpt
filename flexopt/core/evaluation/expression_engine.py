"""Expression evaluation backends for FlexOpt runtime."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

import numexpr as ne

from flexopt.core.expressions import Expression


class ExpressionBackend(ABC):
    """Base class for expression evaluation backends."""

    @abstractmethod
    def referenced_symbols(self, expression: Expression) -> set[str]:
        """Return symbol names referenced by an expression."""

    @abstractmethod
    def validate(
        self,
        expression: Expression,
        allowed_symbols: set[str] | None = None,
    ) -> None:
        """Validate the expression syntax and optional symbol set."""

    @abstractmethod
    def evaluate(
        self,
        expression: Expression,
        *,
        local_dict: Mapping[str, object] | None = None,
    ):
        """Evaluate the expression against a context."""


class NumExprBackend(ExpressionBackend):
    """Expression backend implemented with numexpr."""

    def referenced_symbols(self, expression: Expression) -> set[str]:
        return set(ne.NumExpr(expression.expr).input_names)

    def validate(
        self,
        expression: Expression,
        allowed_symbols: set[str] | None = None,
    ) -> None:
        try:
            ne.validate(expression.expr)
        except Exception as exc:
            raise ValueError(
                f"Invalid expression '{expression.name}': {expression.expr}"
            ) from exc

        if allowed_symbols is None:
            return

        unknown = sorted(self.referenced_symbols(expression) - allowed_symbols)
        if unknown:
            raise ValueError(
                f"Expression '{expression.name}' references unknown symbols: "
                f"{', '.join(unknown)}"
            )

    def evaluate(
        self,
        expression: Expression,
        *,
        local_dict: Mapping[str, object] | None = None,
    ):
        try:
            value = ne.evaluate(
                expression.expr,
                local_dict=local_dict,
            )
        except Exception as exc:
            raise ValueError(
                f"Could not evaluate expression '{expression.name}': {expression.expr}"
            ) from exc
        return value


EXPRESSION_BACKENDS: dict[str, type[ExpressionBackend]] = {
    "numexpr": NumExprBackend,
}


def _normalize_backend(
    backend: str | ExpressionBackend | None,
) -> ExpressionBackend:
    if backend is None:
        backend = "numexpr"
    if isinstance(backend, str):
        try:
            backend_cls = EXPRESSION_BACKENDS[backend]
        except KeyError as exc:
            available = ", ".join(sorted(EXPRESSION_BACKENDS))
            raise ValueError(
                f"Unsupported expression backend '{backend}'. "
                f"Available backends: {available}."
            ) from exc
        return backend_cls()
    if not isinstance(backend, ExpressionBackend):
        raise TypeError(
            "Expression backend must inherit from ExpressionBackend."
        )
    return backend


class ExpressionEngine:
    """Facade for validating and evaluating expressions."""

    def __init__(self, backend: str | ExpressionBackend | None = "numexpr") -> None:
        self._backend = _normalize_backend(backend)

    def referenced_symbols(self, expression: Expression) -> set[str]:
        return self._backend.referenced_symbols(expression)

    def validate(
        self,
        expression: Expression,
        allowed_symbols: set[str] | None = None,
    ) -> None:
        self._backend.validate(expression, allowed_symbols=allowed_symbols)

    def evaluate(
        self,
        expression: Expression,
        *,
        local_dict: Mapping[str, object] | None = None,
    ):
        return self._backend.evaluate(
            expression,
            local_dict=local_dict,
        )
