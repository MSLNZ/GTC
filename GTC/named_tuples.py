from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from GTC._typing import ElementaryUid, IntermediateUid
    from GTC.lib import UncertainReal


class VarianceAndDof(NamedTuple):
    """Values of the variance and degrees of freedom."""

    cv: float
    """Variance."""

    df: float
    """Degrees of freedom."""


class VarianceCovarianceAndDof(NamedTuple):
    """Values of the variance-covariance and degrees of freedom."""

    cv: VarianceCovariance
    """Variance-covariance for a complex quantity."""

    df: float
    """Degrees of freedom."""


class VarianceCovariance(NamedTuple):
    """Values of variance-covariance for a complex quantity."""

    rr: float
    """Variance in the real component."""

    ri: float
    """Covariance between the real and imaginary components."""

    ir: float
    """Covariance between the imaginary and real components."""

    ii: float
    """Variance in the imaginary component."""


class StandardUncertainty(NamedTuple):
    """Standard uncertainty values of a complex quantity."""

    real: float
    """Standard uncertainty in the real component."""

    imag: float
    """Standard uncertainty in the imaginary component."""


class StandardDeviation(NamedTuple):
    """Standard deviation values of a complex quantity."""

    real: float
    """Standard deviation in the real component."""

    imag: float
    """Standard deviation in the imaginary component."""


class ComponentOfUncertainty(NamedTuple):
    """Component of uncertainty values for a complex quantity."""

    rr: float
    """Real component with respect to real component."""

    ri: float
    """Real component with respect to imaginary component."""

    ir: float
    """Imaginary component with respect to real component."""

    ii: float
    """Imaginary component with respect to imaginary component."""


class JacobianMatrix(NamedTuple):
    """Partial derivatives of one complex with respect to another."""

    rr: float
    """Real component with respect to real component."""

    ri: float
    """Real component with respect to imaginary component."""

    ir: float
    """Imaginary component with respect to real component."""

    ii: float
    """Imaginary component with respect to imaginary component."""


class Influence(NamedTuple):
    """Label, value and identifier of a component of uncertainty."""

    label: str
    """Influence quantity label."""

    u: float
    """Component of uncertainty."""

    uid: (
        ElementaryUid
        | IntermediateUid
        | tuple[ElementaryUid, ElementaryUid]
        | tuple[IntermediateUid, IntermediateUid]
    )
    """Unique identifier of the uncertain number.

    ..  versionadded:: 1.3.7
        The attribute `uid` has been added
    """


class Component(NamedTuple):
    """Unique identifier and value of a component of uncertainty."""

    uid: (
        ElementaryUid
        | IntermediateUid
        | tuple[ElementaryUid, ElementaryUid]
        | tuple[IntermediateUid, IntermediateUid]
    )
    """Unique identifier of the uncertain number."""

    u: float
    """Component of uncertainty."""


class CorrelationMatrix(NamedTuple):
    """Correlation coefficients for a pair of quantities ``x`` and ``y``."""

    rr: float
    """Correlation between ``x.real`` and ``y.real``."""

    ri: float
    """Correlation between ``x.real`` and ``y.imag``."""

    ir: float
    """Correlation between ``x.imag`` and ``y.real``."""

    ii: float
    """Correlation between ``x.imag`` and ``y.imag``."""


class CovarianceMatrix(NamedTuple):
    """Values of covariance for a pair of quantities ``x`` and ``y``."""

    rr: float
    """Covariance between ``x.real`` and ``y.real``."""

    ri: float
    """Covariance between ``x.real`` and ``y.imag``."""

    ir: float
    """Covariance between ``x.imag`` and ``y.real``."""

    ii: float
    """Covariance between ``x.imag`` and ``y.imag``."""


class InterceptSlope(NamedTuple):
    """Values for intercept ``a`` and slope ``b``."""

    a: UncertainReal
    """Intercept."""

    b: UncertainReal
    """Slope."""


# TODO should the r attribute be added for symmetry with the complex case?
class FormattedUncertainReal(NamedTuple):
    """The formatted representation of an :class:`~GTC.lib.UncertainReal` number.

    .. versionadded:: 1.4.0
    """

    x: float
    """Value."""

    u: float
    """Standard uncertainty."""

    df: float
    """Degrees of freedom."""

    label: str | None
    """The label of the :class:`~GTC.lib.UncertainReal` number."""


class FormattedUncertainComplex(NamedTuple):
    """The formatted representation of an :class:`~GTC.lib.UncertainComplex` number.

    .. versionadded:: 1.4.0
    """

    x: complex
    """Value."""

    u: StandardUncertainty
    """Standard uncertainty."""

    r: float
    """Correlation coefficient between real and imaginary components."""

    df: float
    """Degrees of freedom."""

    label: str | None
    """The label of the :class:`~GTC.lib.UncertainComplex` number."""
