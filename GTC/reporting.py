"""
This module provides functions to facilitate reporting information
about uncertainty calculations.

The abbreviation ``rp`` is defined as an alias for :mod:`reporting`,
to resolve the names of objects defined in this module.

Reporting functions
-------------------

    *   The function :func:`budget` produces an uncertainty budget.
    *   The function :func:`k_factor` returns the coverage factor 
        used for real-valued problems (based on the Student-t distribution). 
    *   The function :func:`k_to_dof` returns the degrees of freedom 
        corresponding to a given coverage factor and coverage probability.
    *   The function :func:`k2_factor_sq` returns   
        coverage factor squared for the complex-valued problem. 
    *   The function :func:`k2_to_dof` returns the degrees of freedom 
        corresponding to a given coverage factor and coverage probability
        in complex-valued problems.
    *   Functions :func:`u_bar` and :func:`v_bar` return summary values 
        for matrix results associated with 2-D uncertainty.
            
Uncertainty functions
---------------------

    *   The function :func:`u_component` returns the signed 
        component of uncertainty in one uncertain number 
        due to uncertainty in another.
        
    *   The function :func:`sensitivity` returns the partial 
        derivative of one uncertain number with respect to another.
        This is often called a sensitivity coefficient.

Type functions
--------------

    *   The function :func:`is_ureal` can be used to
        identify uncertain real numbers. 
    *   The function :func:`is_ucomplex` can be used to
        identify uncertain complex numbers. 

Module contents
---------------

"""
from __future__ import annotations

import math
import numbers
from functools import reduce
from operator import attrgetter as getter
from typing import TYPE_CHECKING, overload

from scipy import optimize, special

from GTC import inf, inf_dof
from GTC.misc import is_sequence
from GTC.named_tuples import Component, Influence, JacobianMatrix
from GTC.vector import extend_vector

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Literal

    from typing_extensions import TypeIs

    from GTC._typing import ElementaryUid, IntermediateUid
    from GTC.lib import UncertainComplex, UncertainReal
    from GTC.named_tuples import ComponentOfUncertainty, VarianceCovariance
    from GTC.uncertain_array import UncertainArray


__all__: list[str] = [
    'budget',
    'components',
    'is_ucomplex',
    'is_ureal',
    'k2_factor_sq',
    'k2_to_dof',
    'k_factor',
    'k_to_dof',
    'sensitivity',
    'u_bar',
    'u_component',
    'v_bar',
]

#--------------------------------------------------------------------------
def uid_str(id: tuple[int, ...]) -> str:
    return f"{id[0]:d}_{id[1]:d}"

#--------------------------------------------------------------------------
def is_ureal(x: object) -> TypeIs[UncertainReal]:
    """Return ``True`` if ``x`` is an uncertain real number
    
    **Example**::

        >>> x = ureal(1,1)
        >>> reporting.is_ureal(x)
        True
        
    """
    try:
        return x.is_ureal  # ty: ignore[missing-attribute]
    except AttributeError:
        return False
    
#--------------------------------------------------------------------------
def is_ucomplex(z: object) -> TypeIs[UncertainComplex]:
    """Return ``True`` if ``z`` is an uncertain complex number
    
    **Example**::

        >>> z = ucomplex(1+2j,(0.1,0.2))
        >>> reporting.is_ucomplex(z)
        True

    """
    try:
        return z.is_ucomplex  # ty: ignore[missing-attribute]
    except AttributeError:
        return False
        
#------------------------------------------------------------
def _df_k2(k2: float, p: float, nu1: float, TOL: float) -> float:
    """
    Return `nu2` such that the integral of 
    F(nu1,nu2) from -infty to `x` is `p`
    
    `x` is k2**2 * nu2/ ( nu1*(nu2+1) )
    
    """
    # We have `k2` the integral limit, so `pf` gives us `p`
    # we must vary the `nu2` argument until the
    # returned value equals `p`.
    # `fdtr` returns the integral of F probability density from -infty to `x`
    def fn(nu2: float) -> float:
        x = k2**2 * nu2/ ( nu1*(nu2+1) )  
        # return pf(x,nu1,nu2) - p 
        return special.fdtr(nu1,nu2,x) - p 
    
    # dof here is nu2-1 and cannot be less than 2
    # This setting of `lo` is not a strict bound, because
    # the calculation will succeed, we just don't want to 
    # go there.
    
    lo = 1 - 1E-3   
    fn_lo = fn(lo)
    if fn_lo > 0.0:
        raise RuntimeError(
            "dof < 2 cannot be calculated"
        )
        
    upper_limit = (20,50,1E2,1E3,inf_dof)
    for hi in upper_limit:
        if fn(hi) > 0.0: 
            return optimize.ridder(fn,lo,hi)
        else:    
            lo = hi
        
    return inf       
#----------------------------------------------------------------------------
def k2_to_dof(k2: float, p: float= 95) -> float:
    """Return the dof corresponding to a bivariate coverage factor `k2`  
    
    :arg k2: coverage factor (>0)
    :arg p: coverage probability (%)
    :type k2: float
    :type p: int or float

    Evaluates a number of degrees-of-freedom given a coverage 
    factor for an elliptical uncertainty region with coverage 
    probability ``p`` based on the F-distribution.
    
    **Example**::

        >>> reporting.k2_to_dof(2.6,95)
        34.3578842438992...
        
    """
    if k2 <= 0:
        raise RuntimeError( f"invalid k: {k2}" )
    if p <= 0 or p >= 100:
        raise RuntimeError( f"invalid p: {p}" )
    else:
        p = p / 100.0     

    return _df_k2(k2,p,2,1E-7) + 1

#----------------------------------------------------------------------------
def k2_factor_sq(df: float= inf, p: float = 95) -> float:
    """Return a squared coverage factor for an elliptical uncertainty region

    :arg df: the degrees-of-freedom (>=2)
    :arg p: the coverage probability (%)
    :type df: float
    :type p: int or float

    Evaluates the square of the coverage factor for an elliptical uncertainty 
    region with coverage probability ``p``  and ``df`` degrees of freedom
    based on the F-distribution.
    
    **Example**::

        >>> reporting.k2_factor_sq(3)
            56.99999999999994
    
    """
    p = p / 100.0
    
    if df > inf_dof:
        return -2.0 * math.log(1-p)
        
    elif(df>1):   
        # norm = l * (n-1) / (n - l) in the general
        # 'l'-dimensional case for 'n' observations
        # here l = 2, df = n-1
        norm = 2*df / (df-1)
        
        # `fdtri` is the inverse of the cumulative F distribution
        # returning `x` such that `fdtr(dfn, dfd, x) = p`
        return float(norm*special.fdtri(2.0,df-1.0,p))
        
    else:
        raise RuntimeError(f"invalid df={df!r}")
 
#----------------------------------------------------------------------------
def k_factor(df: float = inf, p: float = 95) -> float:
    """Return the coverage factor for an uncertainty interval

    :arg df: the degrees-of-freedom (>1)
    :arg p: the coverage probability (%)
    :type df: float
    :type p: int or float

    Evaluates the coverage factor for an uncertainty interval
    with coverage probability ``p`` and degrees-of-freedom ``df``
    based on the Student t-distribution. 
    
    **Example**::
    
        >>> reporting.k_factor(3)
        3.18244630528...

    """
    if p <= 0.0 or p >= 100.0:
        raise RuntimeError( f"invalid p: {p}" )
    
    p = (1.0 + p/100.0)/2.0
    
    if df > inf_dof:
        # inverse cumulative Gaussian distribution
        return float(special.ndtri(p))
    elif df >= 1:
        # inverse cumulative Student-t distribution
        return float(special.stdtrit(df,p))
    else:
        raise RuntimeError( f"invalid df: {df}" )
   
#----------------------------------------------------------------------------
def k_to_dof(k: float, p: float= 95) -> float:
    """Return the dof corresponding to a univariate coverage factor `k` 
    
    :arg k: coverage factor (>0)
    :arg p: coverage probability (%)
    :type k: float
    :type p: int or float

    Evaluates the degrees-of-freedom given a coverage factor for 
    an uncertainty interval with coverage probability ``p``
    based on the Student t-distribution.
    
    **Example**::

        >>> reporting.k_to_dof(2.0,95)
        60.4375644...
        
    """
    if k <= 0:
        raise RuntimeError( f"invalid k: {k}" )
    if p <= 0 or p >= 100:
        raise RuntimeError( f"invalid p: {p}" )
    else:
        p = (1.0 + p/100.0)/2.0         
        df = special.stdtridf(p,k) 
        
        return float(df) if df < inf_dof else inf

#----------------------------------------------------------------------------
@overload
def sensitivity(y: UncertainReal, x: UncertainReal) -> float: ...

@overload
def sensitivity(y: UncertainArray, x: UncertainArray) -> UncertainArray: ...

@overload
def sensitivity(y: UncertainComplex, x: UncertainReal | UncertainComplex) -> JacobianMatrix: ...

@overload
def sensitivity(y: UncertainReal | UncertainComplex, x: UncertainComplex) -> JacobianMatrix: ...

def sensitivity(
    y: UncertainReal | UncertainComplex | UncertainArray,
    x: UncertainReal | UncertainComplex | UncertainArray
) -> float | JacobianMatrix | UncertainArray:
    """Return the first partial derivative of ``y`` with respect to ``x``

    :arg y: :class:`~lib.UncertainReal` or :class:`~lib.UncertainComplex` or :class:`.UncertainArray` 
    :arg x: :class:`~lib.UncertainReal` or :class:`~lib.UncertainComplex` or :class:`.UncertainArray` 
    
    If ``x`` and ``y`` are uncertain real numbers, return a float. 

    If ``y`` or ``x`` is an uncertain complex number, return 
    a 4-element sequence of float, representing the Jacobian matrix.

    When ``x`` and ``y`` are arrays, an :class:`.UncertainArray` 
    is returned containing the results of applying this function 
    to the array elements.

    Otherwise, return 0.
    
    .. versionadded:: 1.1

    **Example**::

        >>> x = ureal(3,1)
        >>> y = 3 * x
        >>> reporting.sensitivity(y,x)
        3.0

        >>> q = ucomplex(2,1)
        >>> z = magnitude(q)    # uncertain real numbers
        >>> reporting.sensitivity(z,q)
        JacobianMatrix(rr=1.0, ri=0.0, ir=0.0, ii=0.0)
        
        >>> r = ucomplex(3,1)
        >>> z = q * r
        >>> reporting.sensitivity(z,q)
        JacobianMatrix(rr=3.0, ri=-0.0, ir=0.0, ii=3.0)
        
    .. note::
    
        This function evaluates the sensitivity (partial derivative) of one 
        uncertain number with respect to another term ``x``.

        However, if the standard uncertainty of ``x`` is zero, the term is treated 
        as being absent from the analytical model, so a sensitivity of 0 is reported. 

        For example ::
        
            >>> z1 = ucomplex(1+2j,[0,1])
            >>> z2 = ucomplex(-1.2-0.9j,[1,0])
            >>> z = z1*z2
            >>> rp.sensitivity(z,z1.real)
            JacobianMatrix(rr=0.0, ri=0.0, ir=0.0, ii=0.0)
            >>> rp.sensitivity(z,z1.imag)
            JacobianMatrix(rr=0.9, ri=0.0, ir=-1.2, ii=0.0)
            >>> rp.sensitivity(z,z2.real)
            JacobianMatrix(rr=1.0, ri=0.0, ir=2.0, ii=0.0)
            >>> rp.sensitivity(z,z2.imag)
            JacobianMatrix(rr=0.0, ri=0.0, ir=0.0, ii=0.0)
        
        If all the partial derivatives of a measurement model are required, 
        regardless of the associated standard uncertainties, the preferred method is 
        to assign all standard uncertainty values to unity.
        
        Using the same example as above ::
        
            >>> z1 = ucomplex(1+2j,1)
            >>> z2 = ucomplex(-1.2-0.9j,1)
            >>> z = z1*z2
            >>> rp.sensitivity(z,z1.real)
            JacobianMatrix(rr=-1.2, ri=0.0, ir=-0.9, ii=0.0)
            >>> rp.sensitivity(z,z1.imag)
            JacobianMatrix(rr=0.9, ri=0.0, ir=-1.2, ii=0.0)
            >>> rp.sensitivity(z,z2.real)
            JacobianMatrix(rr=1.0, ri=0.0, ir=2.0, ii=0.0)
            >>> rp.sensitivity(z,z2.imag)
            JacobianMatrix(rr=-2.0, ri=0.0, ir=1.0, ii=0.0)

    """
    # There are three types that define a `sensitivity` method: 
    # ~uncertain_array.UncertainArray, UncertainReal and UncertainComplex. 
    # These are all potential types for `y`. 
    # The types for `x` include these three as well as numbers.
    # 
    if hasattr(y,'sensitivity'):
        return y.sensitivity(x)
    else:
        raise RuntimeError(
            f"An uncertain number is expected: {y!r}"
        ) 
        
#----------------------------------------------------------------------------
@overload
def u_component(y: UncertainReal, x: UncertainReal) -> float: ...

@overload
def u_component(y: UncertainArray, x: UncertainArray) -> UncertainArray: ...

@overload
def u_component(y: UncertainComplex, x: UncertainReal | UncertainComplex) -> ComponentOfUncertainty: ...

@overload
def u_component(y: UncertainReal | UncertainComplex, x: UncertainComplex) -> ComponentOfUncertainty: ...

def u_component(
    y: UncertainReal | UncertainComplex | UncertainArray,
    x: UncertainReal | UncertainComplex | UncertainArray
) -> float | ComponentOfUncertainty | UncertainArray:
    """Return the component of uncertainty in ``y`` due to ``x``
    
    :arg y: :class:`~lib.UncertainReal` or :class:`~lib.UncertainComplex` or :class:`.UncertainArray` 
    :arg x: :class:`~lib.UncertainReal` or :class:`~lib.UncertainComplex` or :class:`.UncertainArray` 
    
    If ``x`` and ``y`` are uncertain real numbers, return a float. 

    If ``y`` or ``x`` is an uncertain complex number, return 
    a 4-element sequence of float, containing the
    components of uncertainty.

    When ``x`` and ``y`` are arrays, an :class:`uncertain_array.UncertainArray` 
    is returned containing the results of applying this function 
    to the array elements.

    Otherwise, return 0.

    **Example**::

        >>> x = ureal(3,1)
        >>> y = 3 * x
        >>> reporting.u_component(y,x)
        3.0

        >>> q = ucomplex(2,1)
        >>> z = magnitude(q)    # uncertain real numbers
        >>> reporting.u_component(z,q)
        ComponentOfUncertainty(rr=1.0, ri=0.0, ir=0.0, ii=0.0)
        
        >>> r = ucomplex(3,1)
        >>> z = q * r
        >>> reporting.u_component(z,q)
        ComponentOfUncertainty(rr=3.0, ri=-0.0, ir=0.0, ii=3.0)
        
    """
    if hasattr(y,'u_component'):
        return y.u_component(x)
    else:
        raise RuntimeError(
            f"An uncertain number is expected: {y!r}"
        )

#----------------------------------------------------------------------------
def u_bar(ucpt: float | Sequence[float] | ComponentOfUncertainty) -> float:
    """Return the magnitude of a component of uncertainty
    
    :arg ucpt: a component of uncertainty
    :type ucpt: float or 4-element sequence of float

    If ``ucpt`` is a sequence, return the root-sum-square 
    of the elements divided by :math:`\\sqrt{2}`

    If ``ucpt`` is a number, return the absolute value.

    **Example**::

        >>> x1 = 1-.5j
        >>> x2 = .2+7.1j
        >>> z1 = ucomplex(x1,1)
        >>> z2 = ucomplex(x2,1)
        >>> y = z1 * z2
        >>> dy_dz1 = reporting.u_component(y,z1)
        >>> dy_dz1
        ComponentOfUncertainty(rr=0.2, ri=-7.1, ir=7.1, ii=0.2)
        >>> reporting.u_bar(dy_dz1)
        7.102816342831905
    
    """
    if is_sequence(ucpt):
        if len(ucpt) != 4:
            raise RuntimeError(
                f"need a 4-element sequence, got: {ucpt!r}"
            )
           
        return math.sqrt( reduce(lambda y,x: y + x*x,ucpt,0) / 2 )
        
    elif isinstance(ucpt,numbers.Real):
        return abs(ucpt)
        
    else:
        raise RuntimeError(
            f"need a 4-element sequence or float, got: {ucpt!r}"
        )
        
#----------------------------------------------------------------------------
def v_bar(cv: Sequence[float] | VarianceCovariance) -> float:
    """Return the trace of ``cv`` divided by 2

    :arg cv: a variance-covariance matrix
    :type cv: 4-element sequence of float
    
    :returns: float

    **Example**::
    
        >>> x1 = 1-.5j
        >>> x2 = .2+7.1j
        >>> z1 = ucomplex(x1,(1,.2))
        >>> z2 = ucomplex(x2,(.2,1))
        >>> y = z1 * z2
        >>> y.v
        VarianceCovariance(rr=2.3464, ri=1.8432, ir=1.8432, ii=51.4216)
        >>> reporting.v_bar(y.v)
        26.884

    """
    assert len(cv) == 4,\
        f"'{type(cv)}' a 4-element sequence is needed"

    return (cv[0] + cv[3]) / 2.0

#----------------------------------------------------------------------------
def components(
    y: UncertainReal | UncertainComplex,
    *,
    influences: Sequence[UncertainReal | UncertainComplex] | None = None,
    trim: float = 0.01,
    max_number: int | None = None,
    intermediate: bool = False,
) -> list[Component]:
    r"""Return a sequence of uid-component of uncertainty pairs

    :param y: an uncertain number
    :param influences: a sequence of uncertain numbers
    :param trim: control of the smallest included magnitude for ``u``
    :param max_number: return no more than ``max_number`` components
    :param intermediate: report all intermediate components

    :returns: A sequence of :obj:`~named_tuples.Component` namedtuples is
        returned, each with the attributes ``uid`` and ``u`` for a
        component of uncertainty (see :func:`u_component`). The sequence is
        sorted in descending order of magnitude for ``u``.

    The keyword argument ``influences`` can be used to report on  
    specific influences.
    
    The keyword argument ``trim`` can be used to set a minimum relative 
    magnitude of ``u`` for the components returned. Components of uncertainty 
    with a magnitude greater than ``trim`` times the largest value of ``u`` 
    will be reported. Set ``trim=0`` for a complete list.

    The keyword argument ``max_number`` can be used to set an upper 
    limit on the number of components returned.  
    
    Setting keyword argument ``intermediate=True`` causes all the components 
    of uncertainty with respect to intermediate results to be reported.
    When ``intermediate`` is ``True``, ``influences`` cannot be specified. 
    
    .. versionadded 1.3.7::

"""
    uids: list[ElementaryUid | IntermediateUid | tuple[ElementaryUid, ElementaryUid] | tuple[IntermediateUid, IntermediateUid]]
    values: list[float]
    this_budget: list[Component]

    # Some combinations are incompatible
    if intermediate and influences is not None:
        raise RuntimeError(
            "'influences' cannot be specified when 'intermediate' is True"
        )
    
    if is_ureal(y):
        if influences is None and not intermediate:
            nodes = y._u_components.keys()
            
            uids = [ n_i.uid for n_i in nodes ]
            values = [ math.fabs( u ) for u in y._u_components.itervalues() ]
            
            nodes = y._d_components.keys()
            uids += [ n_i.uid for n_i in nodes ]
            values += [ math.fabs( u ) for u in y._d_components.itervalues() ]
            
        elif intermediate:
            # The argument 'y' could be in the list 
            n_y_uid = y._node.uid if y.is_intermediate else 0  # ty: ignore[missing-union-attribute]
            
            uids = []
            values = []
            for n_i,u_i in y._i_components.iteritems():
                if n_i.uid == n_y_uid: continue    # Do not include 'y' itself
                    
                uids.append( n_i.uid ) 
                values.append( math.fabs( u_i ) )
            
        elif influences is not None:
            uids = []
            values = []
            for i in influences:
                if is_ureal(i):
                    uids.append( i.uid )
                    values.append( math.fabs(u_component(y,i)) ) 
                    
                elif is_ucomplex(i):
                    uids.append( i.real.uid )
                    values.append( math.fabs(u_component(y,i.real)) ) 
                    uids.append( i.imag.uid )
                    values.append( math.fabs(u_component(y,i.imag)) ) 
                else:
                    raise RuntimeError(
                        f"unexpected type: '{i!r}'"
                    )
        else:
            assert False,"should never occur"
            
        if len(values):
            cut_off = max(values) * float(trim)
            this_budget = [ Component( uid=n, u=u )
                            for (u,n) in zip(values,uids) if u >= cut_off ]
        else:
            this_budget = [ ]
        
    elif is_ucomplex(y):        
        if influences is None and not intermediate:
            
            # Ensure that the influence vectors have the same keys
            re = extend_vector(y.real._u_components, y.real._d_components)
            re = extend_vector(re,y.imag._u_components)
            re = extend_vector(re,y.imag._d_components)
    
            im = extend_vector(y.imag._u_components, y.imag._d_components)
            im = extend_vector(im,y.real._u_components)
            im = extend_vector(im,y.real._d_components)

            try:
                uids = []
                values = []
                it_re = re.iteritems()
                it_im = im.iteritems()
                
                while True:
                    ir_0,ur_0 = next(it_re)
                    ii_0,ui_0 = next(it_im)

                    if hasattr(ir_0,'complex'):
                        
                        # The next item is always the imaginary component
                        ir_1,ur_1 = next(it_re)
                        ii_1,ui_1 = next(it_im)
                        
                        # Reduce the 4 components of uncertainty 
                        # to a summary value
                        u=u_bar([ur_0,ur_1,ui_0,ui_1])
                                                    
                        uids.append(ir_0.complex)  # ty: ignore[invalid-argument-type]
                        values.append(u)

                    else:
                        # Report the component wrt a real influence
                        # this is still a matrix, which is then reduced 
                        # to a summary value
                        u=u_bar([ur_0,0,ui_0,0])
                        
                        uids.append(ir_0.uid)
                        values.append(u)
                        
            except StopIteration:
                pass
                
        elif intermediate:
            # The argument 'y' could be in the list 
            if y.is_intermediate:
                n_yr_uid = y.real._node.uid
                n_yi_uid = y.imag._node.uid
            else:
                n_yr_uid = 0
                n_yi_uid = 0
                
            # Ensure that the influence vectors have the same keys
            re = extend_vector(y.real._i_components,y.imag._i_components)    
            im = extend_vector(y.imag._i_components,y.real._i_components)

            try:
                uids = []
                values = []
                it_re = re.iteritems()
                it_im = im.iteritems()
                
                while True:
                    ir_0,ur_0 = next(it_re)
                    ii_0,ui_0 = next(it_im)

                    if hasattr(ir_0,'complex'):
                        
                        # The next item is always the imaginary component
                        ir_1,ur_1 = next(it_re)
                        ii_1,ui_1 = next(it_im)
                        
                        # Skip these real and imaginary components of 'y'
                        if ir_0.uid == n_yr_uid or ii_0.uid == n_yi_uid:
                            continue                        
                        
                        # Reduce the 4 components of uncertainty 
                        # to a summary value
                        u=u_bar([ur_0,ur_1,ui_0,ui_1])
                                                    
                        uids.append(ir_0.complex)  # ty: ignore[invalid-argument-type]
                        values.append(u)

                    else:
                        # Report the component wrt a real influence
                        # this is still a matrix, which is then reduced 
                        # to a summary value
                        u=u_bar([ur_0,0,ui_0,0])

                        # TODO: In the "else" case ir_0 cannot have a "complex" attribute.
                        #  This may need to be replaced with uids.append(ir_0.uid)
                        uids.append(ir_0.complex)  # ty: ignore[missing-attribute]
                        values.append(u)
                        
            except StopIteration:
                pass
                
        elif influences is not None:
            uids = [ i.uid for i in influences ]
            values = [ u_bar( u_component(y,i) ) for i in influences ]

        else:
            assert False,"should never occur"

        if len(values):
            cut_off = max(values) * float(trim)
            this_budget = [ 
                Component( uid=n, u=u ) 
                    for (u,n) in zip(values,uids)
                        if u >= cut_off  
            ]
            
        else:   
            this_budget = []
    else:
        this_budget = []

    # Sort by magnitude of uncertainty with largest first
    this_budget.sort( key=getter('u'),reverse=True )
        
    if max_number is not None and len(this_budget) > max_number:
        this_budget = this_budget[:max_number]
        
    return this_budget
    
#----------------------------------------------------------------------------
def budget(
    y: UncertainReal | UncertainComplex,
    *,
    influences: Sequence[UncertainReal | UncertainComplex] | None = None,
    key: Literal["u", "label"] | None = "u",
    reverse: bool = True,
    trim: float = 0.01,
    max_number: int | None = None,
    intermediate: bool = False,
) -> list[Influence]:
    r"""Return a sequence of `Influence` objects

    :param y: an uncertain number
    :param influences: a sequence of uncertain numbers
    :param key: a sorting key (``'u'`` or ``'label'``), if `None` do not sort
    :param reverse: the sorting order (forward or reverse)
    :param trim: to control the smallest reported magnitudes
    :param max_number: to return no more than `max_number` components
    :param intermediate: to report all intermediate components

    :returns: A sequence of :obj:`~named_tuples.Influence` namedtuples.

    Each :obj:`~named_tuples.Influence` has three attributes: ``label``, ``u``, ``uid``.
    
        * ``label`` is the label assigned to the uncertain number.
        * ``u`` is the value of the component of uncertainty (see :func:`~core.component`);
        * ``uid`` is the unique identifier for the uncertain number. 

    The keyword argument ``influences`` can be used to report 
    specific influences.

    The keyword argument ``key`` sets the sequence ordering to use 
    the component of uncertainty or the label, respectively, ``u`` or ``label``.

    The keyword argument ``reverse`` controls the sense of ordering.
    
    The keyword argument ``trim`` can be used to set the minimum relative 
    magnitude of components returned. Components of uncertainty greater 
    than ``trim`` times the largest component returned will be reported. 
    Set ``trim=0`` for a complete list.

    The keyword argument ``max_number`` can be used to restrict the 
    number of components returned.  
    
    The keyword argument ``intermediate`` will cause all components 
    of uncertainty with respect to all intermediate results to be reported.
    When ``intermediate`` is ``True``, ``influences`` cannot be specified. 

    **Examples**::

        >>> x1 = ureal(1,1,label='x1')
        >>> x2 = ureal(2,0.5,label='x2')
        >>> x3 = ureal(3,0.1,label='x3')
        >>> y = (x1 - x2) / x3
        >>> for i in reporting.budget(y):
        ...     print(f"{i.label}: {i.u:G}")
        ... 	
        x1: 0.333333
        x2: 0.166667
        x3: 0.0111111
        
        >>> for i in reporting.budget(y,reverse=False):
        ... 	print(f"{i.label}: {i.u:G}")
        ... 	
        x3: 0.0111111
        x2: 0.166667
        x1: 0.333333
 
        >>> y1 = result(x1 + x2,label='y1')
        >>> y2 = result(x2 + x3,label='y2')
        >>> for i in reporting.budget(y1 + y2,intermediate=True):
        ... 	print(f"{i.label}: {i.u:G}")
        ... 
        y1: 1.11803
        y2: 0.509902
      
    ..  versionchanged:: 1.3.7
        The `Influence` namedtuple has a third attribute `uid`
        
    ..  versionchanged:: 1.3.4
        Added the `intermediate` keyword argument. 
        
    """  
    uids: list[ElementaryUid | IntermediateUid | tuple[ElementaryUid, ElementaryUid] | tuple[IntermediateUid, IntermediateUid]]
    labels: list[str]
    values: list[float]
    this_budget: list[Influence]

    # Some combinations are incompatible
    if intermediate and influences is not None:
        raise RuntimeError(
            "'influences' cannot be specified when 'intermediate' is True"
        )
    
    if is_ureal(y):
        if influences is None and not intermediate:
            nodes = y._u_components.keys()
            uids = [ n_i.uid for n_i in nodes ]
            labels = [ n_i.label 
                        if n_i.label is not None 
                            else f"{n_i.uid}" 
                                for n_i in nodes ]
            values = [ math.fabs( u ) for u in y._u_components.itervalues() ]
            
            nodes = y._d_components.keys()
            uids += [ n_i.uid for n_i in nodes ]
            labels += [ n_i.label 
                        if n_i.label is not None 
                            else f"{n_i.uid}" 
                                for n_i in nodes ]
            values += [ math.fabs( u ) for u in y._d_components.itervalues() ]
            
        elif intermediate:
            # The argument 'y' could be in the list 
            n_y_uid = y._node.uid if y.is_intermediate else 0  # ty: ignore[missing-union-attribute]
            
            uids = []
            labels = []
            values = []
            for n_i,u_i in y._i_components.iteritems():
                if n_i.uid == n_y_uid: continue    # Do not include 'y' itself
                    
                uids.append( n_i.uid ) 
                labels.append( 
                    n_i.label if n_i.label is not None else f"{n_i.uid}" 
                )
                values.append( math.fabs( u_i ) )
            
        elif influences is not None:
            uids = []
            labels = []
            values = []
            for i in influences:
                if is_ureal(i):
                    uids.append( i.uid ) 
                    labels.append( i.label )
                    values.append( math.fabs(u_component(y,i)) ) 
                    
                elif is_ucomplex(i):
                    uids.append( i.real.uid ) 
                    labels.append( i.real.label )
                    values.append( math.fabs(u_component(y,i.real)) ) 
                    uids.append( i.imag.uid ) 
                    labels.append( i.imag.label )
                    values.append( math.fabs(u_component(y,i.imag)) ) 
                else:
                    raise RuntimeError(
                        f"unexpected type: '{i!r}'"
                    )
        else:
            assert False,"should never occur"
            
        if len(values):
            cut_off = max(values) * float(trim)
            this_budget = [ Influence( label=n, u=u, uid=uid )
                            for (u,n,uid) in zip(values,labels,uids) if u >= cut_off ]
        else:
            this_budget = [ ]
        
    elif is_ucomplex(y):        
        if influences is None and not intermediate:
            
            # Ensure that the influence vectors have the same keys
            re = extend_vector(y.real._u_components, y.real._d_components)
            re = extend_vector(re,y.imag._u_components)
            re = extend_vector(re,y.imag._d_components)
    
            im = extend_vector(y.imag._u_components, y.imag._d_components)
            im = extend_vector(im,y.real._u_components)
            im = extend_vector(im,y.real._d_components)

            try:
                uids = []
                labels = []
                values = []
                it_re = re.iteritems()
                it_im = im.iteritems()
                
                while True:
                    ir_0,ur_0 = next(it_re)
                    ii_0,ui_0 = next(it_im)

                    if hasattr(ir_0,'complex'):
                        
                        # The next item is always the imaginary component
                        ir_1,ur_1 = next(it_re)
                        ii_1,ui_1 = next(it_im)
                        
                        # Reduce the 4 components of uncertainty 
                        # to a summary value
                        u=u_bar([ur_0,ur_1,ui_0,ui_1])
                        
                        if ir_0.label is None:
                            # No label assigned, report uids
                            label = f"uid({uid_str(ir_0.uid)},{uid_str(ii_0.uid)})"
                        else:
                            # take the trailing _re off the real label
                            # to label the complex influence
                            label = ir_0.label[:-3]
                            
                        uids.append( ir_0.complex )  # ty: ignore[invalid-argument-type]
                        labels.append(label)
                        values.append(u)

                    else:
                        # Report the component wrt a real influence
                        # this is still a matrix, which is then reduced 
                        # to a summary value
                        u=u_bar([ur_0,0,ui_0,0])
                        
                        if ir_0.label is None:
                            label = f"uid({uid_str(ir_0.uid)})"
                        else:
                            label = ir_0.label 
                            
                        uids.append( ir_0.uid )                        
                        labels.append(label)
                        values.append(u)
                        
            except StopIteration:
                pass
                
        elif intermediate:
            # The argument 'y' could be in the list 
            if y.is_intermediate:
                n_yr_uid = y.real._node.uid
                n_yi_uid = y.imag._node.uid
            else:
                n_yr_uid = 0
                n_yi_uid = 0
                
            # Ensure that the influence vectors have the same keys
            re = extend_vector(y.real._i_components,y.imag._i_components)    
            im = extend_vector(y.imag._i_components,y.real._i_components)

            try:
                uids = []
                labels = []
                values = []
                it_re = re.iteritems()
                it_im = im.iteritems()
                
                while True:
                    ir_0,ur_0 = next(it_re)
                    ii_0,ui_0 = next(it_im)

                    if hasattr(ir_0,'complex'):
                        
                        # The next item is always the imaginary component
                        ir_1,ur_1 = next(it_re)
                        ii_1,ui_1 = next(it_im)
                        
                        # Skip these real and imaginary components of 'y'
                        if ir_0.uid == n_yr_uid or ii_0.uid == n_yi_uid:
                            continue                        
                        
                        # Reduce the 4 components of uncertainty 
                        # to a summary value
                        u=u_bar([ur_0,ur_1,ui_0,ui_1])
                        
                        if ir_0.label is None:
                            # No label assigned, report uids
                            label = f"uid({uid_str(ir_0.uid)},{uid_str(ii_0.uid)})"
                        else:
                            # take the trailing _re off the real label
                            # to label the complex influence
                            label = ir_0.label[:-3]
                            
                        uids.append( ir_0.complex )  # ty: ignore[invalid-argument-type]
                        labels.append(label)
                        values.append(u)

                    else:
                        # Report the component wrt a real influence
                        # this is still a matrix, which is then reduced 
                        # to a summary value
                        u=u_bar([ur_0,0,ui_0,0])
                        
                        if ir_0.label is None:
                            label = f"uid({uid_str(ir_0.uid)})"
                        else:
                            label = ir_0.label 
                            
                        uids.append( ir_0.uid )                        
                        labels.append(label)
                        values.append(u)
                        
            except StopIteration:
                pass
                
        elif influences is not None:
            uids = [ i.uid for i in influences ]
            labels = [ i.label for i in influences ]
            values = [ u_bar( u_component(y,i) ) for i in influences ]

        else:
            assert False,"should never occur"

        if len(values):
            cut_off = max(values) * float(trim)
            this_budget = [ 
                Influence( label=n, u=u, uid=uid ) 
                    for (u,n,uid) in zip(values,labels,uids)
                        if u >= cut_off  
            ]
            
        else:   
            this_budget = []
    else:
        this_budget = []

    if key is not None:
        this_budget.sort( key=getter(key),reverse=reverse )
    
    if max_number is not None and len(this_budget) > max_number:
        this_budget = this_budget[:max_number]
        
    return this_budget
        
#============================================================================
if __name__ == "__main__":
    import doctest
    from GTC import *
    doctest.testmod(  optionflags=doctest.NORMALIZE_WHITESPACE )