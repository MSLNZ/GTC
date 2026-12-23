"""
Copyright (c) 2026, Measurement Standards Laboratory of New Zealand.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    from GTC._typing import ElementaryUid, IntermediateUid


__all__: list[str] = [
    "Leaf",
    "Node",
]


# ----------------------------------------------------------------------------
class Node:
    """
    A `Node` holds information about an intermediate uncertain real number
    """

    __slots__: list[str] = ["__weakref__", "complex", "df", "label", "u", "uid"]

    # TODO Since a constant uncertain real number sets `uid=None` having `None`
    #  as a possible value for `uid` will cause type checkers to complain when
    #  more of the code has type annotations. The code assumes that uid is a
    #  tuple when comparing uid values. We might want to create a new class,
    #  like ConstantNode, to remove the possibility that the `uid` value for
    #  `Node` or `Leaf` could be `None`. We can also silence the error from
    #  a type checker and leave the code as is, but I think the type checker
    #  is doing its job and illustrating a way to improve maintainability
    #  of the code.
    def __init__(
        self,
        uid: ElementaryUid | IntermediateUid | None,
        label: str | None,
        u: float,
        df: float,
    ) -> None:
        self.uid: ElementaryUid | IntermediateUid | None = uid
        self.label: str | None = label
        self.u: float = u
        self.df: float = df


# ----------------------------------------------------------------------------
class Leaf(Node):
    """
    A `Leaf` holds information about an elementary uncertain real number
    """

    __slots__: list[str] = ["correlation", "ensemble", "independent"]

    def __init__(
        self,
        uid: ElementaryUid | IntermediateUid | None,
        label: str | None,
        u: float,
        df: float,
        independent: bool = True,
    ) -> None:
        Node.__init__(self, uid, label, u, df)

        self.independent: bool = independent
        if not independent:
            # Provide objects for these attributes.
            # The objects may be filled independently, 
            # or may remain in this default state.

            # The UIDs used as keys in `correlation` and
            # members in `ensemble` must always be elementary UIDs.
            self.correlation: dict[ElementaryUid, float] = {uid: 1.0}  # ty: ignore[invalid-assignment]

            # Since `ensemble` is a `frozenset` when loading an Archive and
            # a `set` otherwise, we annotate it as an AbstractSet
            self.ensemble: AbstractSet[ElementaryUid] = set()
