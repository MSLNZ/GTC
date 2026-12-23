from __future__ import annotations

import inspect
import unittest
import warnings

from GTC.deprecated import GTCDeprecationWarning, _append_sphinx_directive, deprecated


class TestDeprecated(unittest.TestCase):
    def test_function_no_args_no_kwargs(self) -> None:

        @deprecated()
        def foo() -> str:
            """Docstring for foo"""
            return "Called foo"

        self.assertEqual(foo.__name__, "foo")
        self.assertEqual(
            foo.__doc__,
            "Docstring for foo\n\n.. warning::\n   The function `foo` is deprecated.\n",
        )

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(foo(), "Called foo")
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(str(warn[0].message), "The function `foo` is deprecated.")
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 8,  # where foo() is actually called
            )

    def test_nested_function(self) -> None:
        @deprecated()
        def foo() -> str:
            """Docstring for foo"""
            return "Called foo"

        def bar() -> str:
            return foo()

        def baz() -> str:
            return bar()

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(baz(), "Called foo")
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(str(warn[0].message), "The function `foo` is deprecated.")
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 14,  # where foo() is called in bar()
            )

    def test_class_no_args_no_kwargs(self) -> None:

        @deprecated()
        class Foo:
            """Docstring for class foo"""

            def __init__(self) -> None:
                pass

            def bar(self) -> None:
                pass

        self.assertEqual(Foo.__name__, "Foo")
        self.assertEqual(
            Foo.__doc__,
            "Docstring for class foo\n\n.. warning::\n   The class `Foo` is deprecated.\n",
        )

        with warnings.catch_warnings(record=True) as warn:
            f = Foo()
            f.bar()
            self.assertEqual(len(warn), 1)  # f.bar() does not issue a warning
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(str(warn[0].message), "The class `Foo` is deprecated.")
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 9,  # where Foo() is actually instantiated
            )

            _ = Foo()
            self.assertEqual(len(warn), 2)

    def test_method_no_args_no_kwargs(self) -> None:

        class Foo:
            """Docstring for class foo"""

            def __init__(self) -> None:
                pass

            @deprecated(kind="method")
            def bar(self) -> None:
                """Docstring for method bar"""

        self.assertEqual(Foo.bar.__name__, "bar")
        self.assertEqual(
            Foo.bar.__doc__,
            "Docstring for method bar\n\n.. warning::\n   The method `bar` is deprecated.\n",
        )

        with warnings.catch_warnings(record=True) as warn:
            f = Foo()
            self.assertEqual(len(warn), 0)

            f.bar()
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(str(warn[0].message), "The method `bar` is deprecated.")
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 8,  # where f.bar() is actually called
            )

            _ = Foo()
            self.assertEqual(len(warn), 1)

    def test_reason_as_arg(self) -> None:
        @deprecated(suffix="Do not use anymore")
        def function(x: int = 0) -> int:
            return x

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(function(), 0)
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(
                str(warn[0].message),
                "The function `function` is deprecated. Do not use anymore",
            )
            self.assertEqual(function(1), 1)
            self.assertEqual(len(warn), 2)
            self.assertEqual(function(x=21), 21)
            self.assertEqual(len(warn), 3)

    def test_suffix(self) -> None:
        @deprecated(suffix="Do not use anymore")
        def function(x: int = 0) -> int:
            return x

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(function(), 0)
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(
                str(warn[0].message),
                "The function `function` is deprecated. Do not use anymore",
            )
            self.assertEqual(function(1), 1)
            self.assertEqual(len(warn), 2)
            self.assertEqual(function(x=21), 21)
            self.assertEqual(len(warn), 3)

    def test_deprecated_in(self) -> None:
        @deprecated(suffix="\nMessage\t\n", deprecated_in="1.2")
        def function(x: float, y: float = 0) -> float:
            return x + y

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(function(0), 0)
            self.assertEqual(len(warn), 1)
            self.assertEqual(function(1, y=5), 6)
            self.assertEqual(len(warn), 2)
            self.assertEqual(function(x=21, y=-21), 0)
            self.assertEqual(len(warn), 3)
            for i in range(3):
                self.assertTrue(issubclass(warn[i].category, GTCDeprecationWarning))
                self.assertEqual(
                    str(warn[1].message),
                    "The function `function` is deprecated since version 1.2. \nMessage",
                )

    def test_deprecated_in_remove_in(self) -> None:
        @deprecated(
            suffix="Message to\nshow", deprecated_in="1.2", remove_in="9999.9999"
        )
        def function() -> None:
            return

        expected = (
            "The function `function` is deprecated since version 1.2 and is "
            "planned for removal in version 9999.9999. Message to\nshow"
        )

        with warnings.catch_warnings(record=True) as warn:
            self.assertIsNone(function())
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(str(warn[0].message), expected)

    def test_action_once(self) -> None:
        @deprecated(action="once")
        def function() -> None:
            return

        with warnings.catch_warnings(record=True) as warn:
            for _ in range(10):
                function()
            self.assertEqual(
                str(warn[0].message), "The function `function` is deprecated."
            )
            # the warning is issued on the same line in the same module,
            # so it is only issued once, so action="once" is equivalent to
            # action="default" (or not specifying the action parameter at all)
            self.assertEqual(len(warn), 1)

            # these will issue 3 more warnings, since they occur on different lines
            function()
            function()
            function()
            self.assertEqual(len(warn), 4)

    def test_action_ignore(self) -> None:
        @deprecated(action="ignore")
        def function() -> None:
            return

        with warnings.catch_warnings(record=True) as warn:
            for _ in range(10):
                function()
            self.assertEqual(len(warn), 0)

    def test_action_error(self) -> None:
        @deprecated(action="error")
        def stop_using() -> None:
            return

        with self.assertRaises(GTCDeprecationWarning) as err:
            stop_using()

        self.assertEqual(str(err.exception), "The function `stop_using` is deprecated.")

    def test_action_always(self) -> None:
        @deprecated(action="always")
        def foo() -> None:
            return

        def bar() -> None:
            return

        with warnings.catch_warnings(record=True) as warn:
            for _ in range(10):
                foo()
                bar()
            self.assertEqual(len(warn), 10)
            foo()
            bar()
            bar()
            foo()
            foo()
            bar()
            self.assertEqual(len(warn), 13)
            for w in warn:
                self.assertEqual(str(w.message), "The function `foo` is deprecated.")

    def test_action_default(self) -> None:
        # default: first occurrence of matching warnings for each location
        # (module + line number) where the warning is issued
        @deprecated(action="default")
        def foo() -> None:
            return

        def bar() -> None:
            return foo()

        with warnings.catch_warnings(record=True) as warn:
            for _ in range(10):
                foo()
            self.assertEqual(len(warn), 1)

            for _ in range(10):
                foo()
                bar()
            self.assertEqual(len(warn), 3)

            for w in warn:
                self.assertEqual(str(w.message), "The function `foo` is deprecated.")

    def test_action_module(self) -> None:
        with self.assertRaises(ValueError):

            @deprecated(action="module")  # ty: ignore[invalid-argument-type]
            def foo() -> None:
                return

    def test_category(self) -> None:
        @deprecated(category=RuntimeWarning)
        def fcn() -> None:
            return

        with warnings.catch_warnings(record=True) as warn:
            self.assertIsNone(fcn())
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, RuntimeWarning))
            self.assertEqual(str(warn[0].message), "The function `fcn` is deprecated.")

    def test_stacklevel(self) -> None:
        @deprecated(stacklevel=2)
        def fcn() -> None:
            return

        with warnings.catch_warnings(record=True) as warn:
            fcn()
            # Not sure what lineno will be, but it won't be where fcn() is called
            frame = inspect.currentframe()
            assert frame is not None
            self.assertNotEqual(warn[0].lineno, frame.f_lineno - 1)

    def test_docstring_line_width(self) -> None:
        @deprecated(deprecated_in="1.5", docstring_line_width=20)
        def fcn() -> None:
            """
            Docstring.
            """
            return

        expected = (
            "\nDocstring.\n\n.. warning::\n   The function\n   `fcn` is"
            "\n   deprecated\n   since version\n   1.5.\n"
        )
        self.assertEqual(fcn.__doc__, expected)

    def test_remove_in_raises(self) -> None:
        # This must raise an exception because GTC version > remove_in value.
        # The `stop_using` function does not even need to be called, simply
        # decorating it is sufficient for the RuntimeError to be raised. This
        # does require that GTC.deprecated._running_tests = True, which occurs
        # when the tests are run with pytest.
        with self.assertRaises(RuntimeError) as err:

            @deprecated(remove_in="0.1")
            def stop_using() -> None:
                return

        self.assertTrue(str(err.exception).startswith("Dear GTC developer"))

    def test_static_method(self) -> None:
        class Foo:
            def __init__(self) -> None:
                pass

            @staticmethod
            @deprecated(kind="staticmethod")
            def bar(x: int = 0) -> int:
                """Docstring."""
                return x

        self.assertEqual(Foo.bar.__name__, "bar")
        self.assertEqual(
            Foo.bar.__doc__,
            "Docstring.\n\n.. warning::\n   The staticmethod `bar` is deprecated.\n",
        )

        with warnings.catch_warnings(record=True) as warn:
            f = Foo()
            self.assertEqual(len(warn), 0)
            self.assertEqual(f.bar(8), 8)
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(
                str(warn[0].message),
                "The staticmethod `bar` is deprecated.",
            )
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 11,  # where f.bar() is actually called
            )

    def test_class_method(self) -> None:
        class Foo:
            def __init__(self, x: float = 0) -> None:
                self.x: float = x

            @classmethod
            @deprecated(kind="classmethod")
            def bar(cls, x: float) -> Foo:
                """Docstring.

                :param x: The x value.
                :type x: int
                """
                return Foo(x=x)

        expected = (
            "Docstring.\n\n"
            ":param x: The x value.\n"
            ":type x: int\n\n"
            ".. warning::\n"
            "   The classmethod `bar` is deprecated.\n"
        )
        self.assertEqual(Foo.bar.__name__, "bar")
        self.assertEqual(Foo.bar.__doc__, expected)

        with warnings.catch_warnings(record=True) as warn:
            f = Foo()
            self.assertEqual(len(warn), 0)
            f2 = f.bar(8)
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(
                str(warn[0].message), "The classmethod `bar` is deprecated."
            )
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 10,  # where f.bar() is actually called
            )
            self.assertEqual(f2.x, 8)

    def test_update_docstring(self) -> None:

        @deprecated(update_docstring=False)
        class Foo:
            """
            Docstring for class foo
            """

            def __init__(self) -> None:
                pass

            def bar(self) -> None:
                pass

        self.assertEqual(Foo.__name__, "Foo")
        self.assertEqual(Foo.__doc__, "Docstring for class foo")

        with warnings.catch_warnings(record=True) as warn:
            f = Foo()
            f.bar()
            f.bar()
            f.bar()
            self.assertEqual(len(warn), 1)  # f.bar() does not issue a warning
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(str(warn[0].message), "The class `Foo` is deprecated.")
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 11,  # where Foo() is actually instantiated
            )

    def test_multiple(self) -> None:
        @deprecated()
        def foo() -> str:
            """foo"""
            return "foo"

        @deprecated(suffix="Bar", deprecated_in="1.1")
        def bar() -> str:
            """bar"""
            return "bar"

        @deprecated(suffix="Baz", deprecated_in="0.8", remove_in="9999.9999")
        def baz() -> str:
            """baz"""
            return "baz"

        def hello() -> str:
            return "world"

        self.assertEqual(foo.__name__, "foo")
        self.assertEqual(
            foo.__doc__, "foo\n\n.. warning::\n   The function `foo` is deprecated.\n"
        )

        expected = (
            "bar\n\n.. warning::\n   The function `bar` is deprecated "
            "since version 1.1. Bar\n"
        )
        self.assertEqual(bar.__name__, "bar")
        self.assertEqual(bar.__doc__, expected)

        expected = (
            "baz\n\n.. warning::\n   The function `baz` is deprecated since "
            "version 0.8 and is planned for\n   removal in version 9999.9999. Baz\n"
        )
        self.assertEqual(baz.__name__, "baz")
        self.assertEqual(baz.__doc__, expected)

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(foo(), "foo")
            self.assertEqual(hello(), "world")
            self.assertEqual(foo(), "foo")
            self.assertEqual(bar(), "bar")
            self.assertEqual(foo(), "foo")
            self.assertEqual(baz(), "baz")
            self.assertEqual(baz(), "baz")
            self.assertEqual(hello(), "world")

            self.assertEqual(len(warn), 6)
            self.assertEqual(str(warn[0].message), "The function `foo` is deprecated.")
            self.assertEqual(str(warn[1].message), "The function `foo` is deprecated.")
            self.assertEqual(
                str(warn[2].message),
                "The function `bar` is deprecated since version 1.1. Bar",
            )
            self.assertEqual(str(warn[3].message), "The function `foo` is deprecated.")

            expected = (
                "The function `baz` is deprecated since version 0.8 and "
                "is planned for removal in version 9999.9999. Baz"
            )
            self.assertEqual(str(warn[4].message), expected)

            expected = (
                "The function `baz` is deprecated since version 0.8 and "
                "is planned for removal in version 9999.9999. Baz"
            )
            self.assertEqual(str(warn[5].message), expected)

    def test_suffix_with_indents(self) -> None:

        class Foo:
            def __init__(self) -> None:
                pass

            @deprecated(
                kind="method",
                suffix="""Do not use this anymore.

        Paragraph 1
            Indent 1

        Paragraph 2

            Indent 1
            Same indent
                Indent 2
            """,
            )
            def bar(self) -> str:
                """
                Docstring for bar.
                """
                return "bar"

        self.assertEqual(Foo.bar.__name__, "bar")

        expected = (
            "\nDocstring for bar.\n\n"
            ".. warning::\n"
            "   The method `bar` is deprecated. Do not use this anymore.\n\n"
            "           Paragraph 1\n"
            "               Indent 1\n\n"
            "           Paragraph 2\n\n"
            "               Indent 1\n"
            "               Same indent\n"
            "                   Indent 2\n"
        )
        self.assertEqual(Foo.bar.__doc__, expected)

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(Foo().bar(), "bar")
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))

            expected = (
                "The method `bar` is deprecated. Do not use this anymore.\n\n"
                "        Paragraph 1\n"
                "            Indent 1\n\n"
                "        Paragraph 2\n\n"
                "            Indent 1\n"
                "            Same indent\n"
                "                Indent 2"
            )
            self.assertEqual(str(warn[0].message), expected)
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 18,  # where Foo().bar() is actually called
            )

    def test_remove_sphinx_role(self) -> None:

        suffix = (
            "Do not use anymore, use :func:`.dump_xml`, "
            ":py:func:`~GTC.persistence.dump_json` or "
            ":meth:`Archive.dump` instead"
        )

        @deprecated(suffix=suffix)
        class Foo:
            """Docstring for class foo."""

            def __init__(self) -> None:
                pass

            def bar(self) -> None:
                pass

        self.assertEqual(Foo.__name__, "Foo")

        expected = (
            "Docstring for class foo.\n\n"
            ".. warning::\n"
            "   The class `Foo` is deprecated. Do not use anymore, use :func:`.dump_xml`,\n"
            "   :py:func:`~GTC.persistence.dump_json` or :meth:`Archive.dump` instead\n"
        )
        self.assertEqual(Foo.__doc__, expected)

        with warnings.catch_warnings(record=True) as warn:
            f = Foo()
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertTrue(isinstance(f, Foo))

            expected = (
                "The class `Foo` is deprecated. Do not use anymore, use `.dump_xml`, "
                "`~GTC.persistence.dump_json` or `Archive.dump` instead"
            )
            self.assertEqual(str(warn[0].message), expected)
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 14,  # where Foo() is actually instantiated
            )

    def test_prefix(self) -> None:

        @deprecated(prefix="My message. ")
        def foo(*args: int, **kwargs: str) -> tuple[tuple[int, ...], dict[str, str]]:
            """Docstring for function foo."""
            return args, kwargs

        self.assertEqual(foo.__name__, "foo")

        expected = (
            "Docstring for function foo.\n\n"
            ".. warning::\n"
            "   My message. The function `foo` is deprecated.\n"
        )
        self.assertEqual(foo.__doc__, expected)

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(foo(-1, 0, 1, a="a"), ((-1, 0, 1), {"a": "a"}))
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(
                str(warn[0].message), "My message. The function `foo` is deprecated."
            )
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 10,  # where foo() is actually called
            )

    def test_prefix_newline(self) -> None:

        @deprecated(prefix="\n")
        def foo(*args: int, **kwargs: str) -> tuple[tuple[int, ...], dict[str, str]]:
            """Docstring for function foo."""
            return args, kwargs

        expected = (
            "Docstring for function foo.\n\n"
            ".. warning::\n"
            "\n"
            "   The function `foo` is deprecated.\n"
        )
        self.assertEqual(foo.__name__, "foo")
        self.assertEqual(foo.__doc__, expected)

        with warnings.catch_warnings(record=True) as warn:
            self.assertEqual(foo(-1, 0, 1, a="a"), ((-1, 0, 1), {"a": "a"}))
            self.assertEqual(len(warn), 1)
            self.assertTrue(issubclass(warn[0].category, GTCDeprecationWarning))
            self.assertEqual(
                str(warn[0].message), "\nThe function `foo` is deprecated."
            )
            frame = inspect.currentframe()
            assert frame is not None
            self.assertEqual(
                warn[0].lineno,
                frame.f_lineno - 10,  # where foo() is actually called
            )

    def test_docstring_1(self) -> None:
        s = _append_sphinx_directive(None, "Message")
        self.assertEqual(s, "\n\n.. warning::\n   Message\n")

    def test_docstring_2(self) -> None:
        s = _append_sphinx_directive(None, "Message", docstring_line_width=4)
        self.assertEqual(
            s, "\n\n.. warning::\n   M\n   e\n   s\n   s\n   a\n   g\n   e\n"
        )

    def test_docstring_3(self) -> None:
        s = _append_sphinx_directive(" \n\n \n \t", "This is now deprecated")
        self.assertEqual(s, "\n\n.. warning::\n   This is now deprecated\n")

    def test_docstring_4(self) -> None:
        s = _append_sphinx_directive("Hello", "This is now deprecated")
        self.assertEqual(s, "Hello\n\n.. warning::\n   This is now deprecated\n")

    def test_docstring_5(self) -> None:
        docstring = """
            Hello world
            """

        s = _append_sphinx_directive(docstring, "This is now deprecated")
        self.assertEqual(
            s, "\nHello world\n\n.. warning::\n   This is now deprecated\n"
        )

    def test_docstring_6(self) -> None:
        docstring = """Hello world

                    A big indentation.
                    Is occurring.

                    :param x: The x value.
                        Must be > 0.


                    """

        s = _append_sphinx_directive(
            docstring, "This is now deprecated", docstring_line_width=13
        )

        expected = (
            "Hello world\n\nA big indentation.\nIs occurring.\n\n"
            ":param x: The x value.\n    Must be > 0.\n\n.. warning::"
            "\n   This is\n   now dep\n   recated\n"
        )
        self.assertEqual(s, expected)

    def test_docstring_7(self) -> None:
        docstring = """
                    Hello world

                    A big indentation.
                    Is occurring.

                    :param x: The x value.
                        Must be > 0.
                    """

        s = _append_sphinx_directive(
            docstring, "This is now deprecated", docstring_line_width=13
        )

        expected = (
            "\nHello world\n\nA big indentation.\nIs occurring.\n\n"
            ":param x: The x value.\n    Must be > 0.\n\n.. warning::"
            "\n   This is\n   now dep\n   recated\n"
        )
        self.assertEqual(s, expected)

    def test_docstring_8(self) -> None:
        docstring = """
\tHello world
\t
\tThis docstring uses tabs.
"""

        s = _append_sphinx_directive(docstring, "This is now deprecated")

        expected = (
            "\nHello world\n\nThis docstring uses tabs."
            "\n\n.. warning::\n   This is now deprecated\n"
        )
        self.assertEqual(s, expected)

    def test_docstring_9(self) -> None:
        docstring = """Hello world
\t
\tThis docstring uses tabs.
"""

        s = _append_sphinx_directive(docstring, "This is now deprecated")

        expected = (
            "Hello world\n\nThis docstring uses tabs."
            "\n\n.. warning::\n   This is now deprecated\n"
        )
        self.assertEqual(s, expected)


if __name__ == "__main__":
    _ = unittest.main()
