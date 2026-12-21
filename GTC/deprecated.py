"""Indicate that a function, class or method is deprecated."""

from __future__ import annotations

import functools
import os
import re
import textwrap
import warnings
from typing import TYPE_CHECKING, NamedTuple

from GTC import version

if TYPE_CHECKING:
    from typing import Literal, TypeAlias, TypeVar

    ActionKind: TypeAlias = Literal["default", "error", "ignore", "always", "once"]
    _T = TypeVar("_T")


__all__: list[str] = ["GTCDeprecationWarning", "deprecated"]

# This environment variable is defined in conftest.py when pytest runs the tests
_running_tests: bool = os.getenv("GTC_RUNNING_TESTS", "false") == "true"

# Strip Sphinx cross-reference syntax (like ":class:" and ":py:func:") from
# warning messages that are passed to warnings.warn(). The format of the syntax
# are ":role:`foo`" and ":domain:role:`foo`", where ``role`` and ``domain``
# match "[a-zA-Z]+"
_regex_remove_role: re.Pattern[str] = re.compile(
    r"(?: : [a-zA-Z]+ )? : [a-zA-Z]+ : (`[^`]*`)", flags=re.VERBOSE
)


class GTCDeprecationWarning(UserWarning):
    """
    By default, Python will not show a DeprecationWarning because it
    is ignored by the default warning-filter settings. Inheriting from
    UserWarning, instead of DeprecationWarning, allows for the warning
    to be displayed more reliably.

    DeprecationWarning is meant for internal use by the Python developers.
    From the Python documentation:

        Base category for warnings about deprecated features when those
        warnings are intended for other Python developers (ignored by
        default, unless triggered by code in __main__).

    See https://docs.python.org/3/library/warnings.html#default-warning-filter
    """


class deprecated:
    """Use as a decorator to indicate that a function, class or method is deprecated.

    A Sphinx `"warning::"` directive may also be added to the documented object.

    Args:
        action: The type of filter to use when the warning is issued.
            One of "always", "default", "error", "ignore" or "once".
            If `None`, the global warning-filter setting is used.
            See https://docs.python.org/3/library/warnings.html#the-warnings-filter
        category: The type of Warning class to use.
        deprecated_in: The version that the object became deprecated in.
        docstring_line_width: The maximum line width of the deprecation message
            that gets appended to the docstring of the wrapped object. In order
            for the message to be appended to the docstring, `update_docstring`
            must be `True`.
        kind: The kind of object that is wrapped (e.g., "function", "class").
        prefix: The text to insert before the generic deprecation message.
            For example, you may want to insert the newline character so that
            when warnings.warn() is called, the deprecation message appears
            on a new line.
        remove_in: The version that the wrapped object is planned to be removed in.
            If the tests are running (i.e., a GTC_RUNNING_TESTS environment
            variable is set to be "true") and the version of GTC is greater
            than or equal to the `remove_in` value, an exception is raised
            when @deprecated` is called (not when the wrapped object is
            called), which occurs when the module that contains the deprecated
            object gets imported.
        stacklevel: Number of frames up the stack that issued the warning.
        suffix: The text to insert after the generic deprecation message.
        update_docstring: Whether to append the deprecation message (as a
            Sphinx "warning::" directive) to the docstring of the wrapped object.

    Examples,
    ```python
    @deprecated(deprecated_in="1.5", remove_in="2.0")
    def foo():

    @deprecated(suffix="Use :func:`bar` instead")
    def foo():
    ```
    """

    def __init__(
        self,
        *,
        action: ActionKind | None = None,
        category: type[Warning] = GTCDeprecationWarning,
        deprecated_in: str = "",
        docstring_line_width: int = 79,
        kind: str = "",
        prefix: str = "",
        remove_in: str = "",
        stacklevel: int = 3,
        suffix: str = "",
        update_docstring: bool = True,
    ) -> None:
        self.action: ActionKind | None = action
        self.category: type[Warning] = category
        self.deprecated_in: str = deprecated_in
        self.docstring_line_width: int = docstring_line_width
        self.kind: str = kind
        self.prefix: str = prefix
        self.remove_in: str = remove_in
        self.stacklevel: int = stacklevel
        self.suffix: str = suffix
        self.update_docstring: bool = update_docstring

    def __call__(self, arg: _T, /) -> _T:
        message, warn_args = _prepare_warning(
            arg,
            action=self.action,
            category=self.category,
            deprecated_in=self.deprecated_in,
            docstring_line_width=self.docstring_line_width,
            kind=self.kind,
            prefix=self.prefix,
            remove_in=self.remove_in,
            stacklevel=self.stacklevel,
            suffix=self.suffix,
            update_docstring=self.update_docstring,
        )

        message = _regex_remove_role.sub(r"\1", message)

        if isinstance(arg, type):  # deprecated Class
            original_new = arg.__new__

            @functools.wraps(original_new)
            def __new__(cls: type, /, *args: object, **kwargs: object) -> object:
                _warn(message, *warn_args)
                return original_new(cls, *args, **kwargs)

            arg.__new__ = staticmethod(__new__)  # ty: ignore[invalid-assignment]
            arg.__deprecated__ = __new__.__deprecated__ = message  # ty: ignore[missing-attribute, invalid-assignment]
            return arg

        if callable(arg):

            @functools.wraps(arg)
            def wrapper(*args: object, **kwargs: object) -> object:
                _warn(message, *warn_args)
                return arg(*args, **kwargs)

            arg.__deprecated__ = wrapper.__deprecated__ = message  # ty: ignore[missing-attribute, invalid-assignment]
            return wrapper  # ty: ignore[invalid-explicit-return]

        raise TypeError(
            f"@deprecated decorator must be applied to a class or callable, not {arg!r}"
        )


class _WarnArgs(NamedTuple):
    action: ActionKind | None
    category: type[Warning]
    stacklevel: int


def _prepare_warning(
    wrapped: object,
    *,
    action: ActionKind | None,
    category: type[Warning],
    deprecated_in: str,
    docstring_line_width: int,
    kind: str,
    prefix: str,
    remove_in: str,
    stacklevel: int,
    suffix: str,
    update_docstring: bool,
) -> tuple[str, _WarnArgs]:
    """Prepare the deprecation warning."""
    if not kind:
        kind = "class" if isinstance(wrapped, type) else "function"

    msg: list[str] = []
    if prefix:
        msg.append(prefix)
    msg.append(f"The {kind} `{wrapped.__name__}` is deprecated")  # ty: ignore[missing-attribute]
    if deprecated_in:
        msg.append(f" since version {deprecated_in}")
    if remove_in:
        msg.append(f" and is planned for removal in version {remove_in}")
    msg.append(". ")
    if suffix:
        msg.append(suffix)

    message = "".join(msg).rstrip()

    if update_docstring:
        wrapped.__doc__ = _append_sphinx_directive(
            wrapped.__doc__,
            message,
            docstring_line_width=docstring_line_width,
        )
    else:
        import inspect

        wrapped.__doc__ = inspect.cleandoc(wrapped.__doc__ or "")

    if _running_tests and (
        remove_in
        and tuple(map(int, version.split(".")[:3]))
        >= tuple(map(int, remove_in.split(".")))
    ):
        raise RuntimeError(
            f"Dear GTC developer, you are still using a {kind} that should be removed:\n{message}"
        )

    if action == "module":
        raise ValueError('Using action="module" is not supported')

    return message, _WarnArgs(action=action, category=category, stacklevel=stacklevel)


def _append_sphinx_directive(
    docstring: str | None,
    message: str,
    docstring_line_width: int = 79,
) -> str:
    """Append the `"warning::"` Sphinx directive to a docstring.

    Args:
        docstring: The original docstring.
        message: The warning message to append to `docstring`.
        docstring_line_width: The maximum line width of the docstring.
    """
    # A docstring can be None
    docstring = docstring or ""

    # The docstring may either start on the same line as the triple
    # quotes or on the next line. Ensure that the dedent() function
    # handles either case correctly.
    lines = docstring.rstrip().splitlines(True) or [""]
    docstring = lines[0] + textwrap.dedent("".join(lines[1:]))

    indent = "   "
    width = max(1, docstring_line_width - len(indent))

    # there must be at least one empty line before the Sphinx directive
    directive = ["\n\n.. warning::"]
    for line in message.splitlines():
        if line:
            directive.append(
                textwrap.fill(
                    line,
                    width=width,
                    initial_indent=indent,
                    subsequent_indent=indent,
                )
            )
        else:
            directive.append("")

    # an empty line should follow the Sphinx directive
    directive.append("")

    return docstring + "\n".join(directive)


def _warn(
    message: str,
    action: ActionKind | None,
    category: type[Warning],
    stacklevel: int,
) -> None:
    """Issue a warning, or maybe ignore it or raise an exception.

    Args:
        message: The warning message.
        action: The type of filter to use when the warning is issued.
        category: The type of Warning class to use.
        stacklevel: Number of frames up the stack that issued the warning.
    """
    # When specifying the action, the catch_warnings() context manager allows
    # the warning behaviour to be modified when entering the context and is
    # restored when exiting. Using the context manager is required so that the
    # application's global context is not modified. In the case of "once", this
    # has the effect of restoring the internal call counter, so a warning message
    # is issued every time the line issuing the warning is called. Therefore,
    # for action="once" (and "default") we treat it equivalent to not specifying
    # the action.
    if action and action not in ("once", "default"):
        with warnings.catch_warnings():
            warnings.simplefilter(action, category)
            warnings.warn(message, category=category, stacklevel=stacklevel)
    else:
        warnings.warn(message, category=category, stacklevel=stacklevel)
