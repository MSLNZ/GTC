"""
The Vector class is used in the propagation of uncertainty in uncertain numbers 
by forward automatic differentiation. A Vector holds a sequence of components 
of uncertainty
 
The class is like a mapping of key-value pairs. The key is associated with 
the identity of the uncertainty component and the value is the component of
uncertainty.

Propagation of uncertainty is a time-critical process, so elements are 
ordered to help with optimisation. Ordering uses the built-in ``cmp`` 
function applied to the `uid` attribute of a key. 

The function ``is_ordered()`` checks that all reference-value pairs 
in a vector are in order. When ``__debug__`` is ``True``, the order 
of elements is checked when appending (but not during construction).

Copyright (c) 2026, Measurement Standards Laboratory of New Zealand.

"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Protocol, TypeAlias

    from GTC._typing import ElementaryUid, IntermediateUid

    # 2-tuple elementary UID, 3-tuple intermediate UID or (inf, inf)
    UID: TypeAlias = ElementaryUid | IntermediateUid

    class HasUid(Protocol):
        """Any object that has a `uid` attribute as a tuple[float, ...].

        The Vector.index value is actually a list[Node | INF_UID]
        or a list[Leaf | INF_UID]. The INF_UID class gets appended
        to signify when a merge has ended and gets removed later.

        A Vector only uses the `uid` attribute of Node or Leaf or
        INF_UID for sorting purposes when merging Vectors.

        Annotating Vector.index as being list[HasUid] achieves
        the desired type-checking behaviour of how a Vector
        operates at runtime.
        """
        @property
        def uid(self) -> UID: ...
        @property
        def label(self) -> str | None: ...  # required for reporting.budget()


__all__: list[str] = [
    'Vector',
    'extend_vector',
    'merge_vectors',
    'merge_weighted_vectors',
    'merge_weighted_vectors_twice',
    'scale_vector',
    'scale_vector_twice'
]


def cmp(a: UID, b: UID) -> int:
    return (a > b) - (a < b)

# The `cmp` function works as follows.
# Tuples and lists are compared lexicographically by comparing 
# corresponding elements. This means that for sequences to compare equal, 
# each element must compare equal, the sequences must be of the same  
# type and have the same length.  
#
# If not equal, the sequences are ordered by comparing the first differing 
# elements. For example, cmp([1,2,x], [1,2,y]) returns the same as cmp(x,y). 
# If the corresponding element does not exist, the shorter sequence is ordered 
# first (for example, [1,2] < [1,2,3]).  
#

# The value of `uid` is used for ordering.
# The end point can be marked by a pair of objects that are 
# greater than any other of the same type,
# so any other pair compares less than this marker.
# The `INF` object is used in iteration control structures to
# mark an end point. 

# INF = ( '\U0010FFFF', float('inf') )
INF = ( float('inf'), float('inf') )
class INF_UID: uid = INF
        
#--------------------------------------------------------------
# TODO:
# Look at the initialisation overhead. It might be better to
# call Vector.copy instead of Vector(copy=v)
#
# Look at using the bisect module to improve performance
#
class Vector:
    
    """
    A Vector is a collection of ordered index-value pairs.
    
    """

    def __init__(
        self,
        *,
        copy: Vector | None = None,
        index: list[HasUid] | None = None,
        value: list[float] | None = None
    ) -> None:
        """
        Vector()                # construct an empty vector
        Vector(copy=v)          # construct a copy of vector 'v'
        Vector(index=i,value=v) # construct a vector with 
                                  values 'v' indexed by 'i'
        
        Index order is preserved when a Vector is constructed,
        but not checked.
        
        """
        self._index: list[HasUid]
        self._value: list[float]

        if copy is not None:
            self._index = list(copy._index)
            self._value = list(copy._value)
        elif (index is None) and (value is None):
            self._index = []
            self._value = []
        else:
            # References to the index and value sequences are stored,
            # instead of making copies. Because of this we need to ensure
            # the mutability of input sequences
            if index is None or getattr(index,'append',None) is None:
                raise RuntimeError(
                    f"mutable sequence required, got {type(index)!r}"
                )
                
            if value is None or getattr(value,'append',None) is None:
                raise RuntimeError(
                    f"mutable sequence required, got {type(value)!r}"
                )

            self._index = index
            self._value = value

### There appears to be a large overhead associated with this            
##        if __debug__: 
##            # Vector is ordered initially   
##            assert is_ordered(self), self._index
                
    def __len__(self) -> int:
        return len(self._index)

    def __iter__(self) -> Iterator[HasUid]:
        return iter(self._index)

    def __str__(self) -> str:
        return str( dict( zip(self._index,self._value) ) )

    def __contains__(self, i: HasUid) -> bool:
        return i in self._index

    def __getitem__(self, i: HasUid) -> float:
        return self._value[ self._index.index(i) ]

    def get(self, i: HasUid, default: float | None = None) -> float | None:
        # TODO: use bisect to speed this up, because
        # it impacts on the calculation of covariances
        try:
            return self._value[ self._index.index(i) ]
        except ValueError:
            return default

    def items(self) -> Iterator[tuple[HasUid, float]]:
        return zip(self._index,self._value)
    
    # NB: `keys` and `values` are exposing the 
    # internal structures, which would allow a 
    # client to change, for e.g., an element of 
    # the sequence returned by `keys` and thereby
    # change the underlying Vector. 
    # It would be better to return a copy of the index 
    # and value sequences. 
    # TODO: look at whether there is a significant 
    # time penalty associated with this change.
    def keys(self) -> list[HasUid]:
        return self._index

    def values(self) -> list[float]:
        return self._value

    def iteritems(self) -> Iterator[tuple[HasUid, float]]:
        return zip(self._index,self._value)

    def iterkeys(self) -> Iterator[HasUid]:
        return iter(self._index)

    def itervalues(self) -> Iterator[float]:
        return iter(self._value)

    def insert(self, k: HasUid, v: float) -> None:
        """
        Insert `v` at the correct position for `k` 
        
        """
        assert False, "Not implemented"
        
        # TODO: use bisect to locate the insertion point `i`
        
        self._index.insert(i,k)
        self._value.insert(i,v)

    def extend(self, it: Iterator[tuple[HasUid, float]]) -> None:
        """
        Append the elements in the iterator `it`
        
        """
        for i,v in it:
            self.append(i,v)

    def append(self, i: HasUid, v: float) -> None:
        """
        Append one (i,v) pair to the vector.

        Note that ordering is not checked unless `__debug__` 
        is `True` (when the -O optimisation flag is not used). 
        It is then the responsibility of the client to 
        append elements in the correct order. 
        
        """
        if len(self._index):   # Don't care about an empty list
            assert self._index[-1].uid < i.uid, (self._index[-1].uid, i.uid)
            
        self._index.append(i)
        self._value.append(v)
 
    def pop(self) -> tuple[HasUid, float]:
        """
        Remove and return the last item 
        
        """
        i = self._index.pop()
        v = self._value.pop()
                
        return i,v 
        
#--------------------------------------------------------------
def is_ordered(v: Vector) -> bool:
    """
    The invariant for all Vector operations.
    
    Returns `True` when the elements are correctly ordered.
    
    """
    try:
        it = v.iterkeys()
        x = next(it)
        while True:
            last, x = x, next(it)
            if x.uid < last.uid: return False
    except StopIteration:
        return True    
            
#--------------------------------------------------------------
def scale_vector(v: Vector, w: float) -> Vector:
    """
    Return a Vector containing the values in `v` multiplied by 'w'

    Parameters
    ----------
    v : Vector
    w : float

    Returns
    -------
    Vector
    
    """
    if w == 1:
        return Vector( copy=v )  
    elif len(v._index):
        return Vector(
            index = v._index,
            value = [ w*x for x in v._value ]
        )
    else:
        # `v` is empty
        return Vector()

#--------------------------------------------------------------
def merge_vectors(v1: Vector, v2: Vector) -> Vector:
    """
    Return a vector obtained by merging the vector arguments
    
    Parameters
    ----------
    v1, v2 : Vector

    Returns
    -------
    Vector
    
    """
    if (len(v1) == 0): return v2
    if (len(v2) == 0): return v1

    value: list[float] = []
    index: list[HasUid] = []

    if v1._index == v2._index:
        # No need to check indices => much faster
        value = [ x1 + x2 for (x1,x2) in zip(v1._value,v2._value) ]
        index = v1._index
    else:
        # A marker at the ends: must remove afterwards!
        v1.append(INF_UID,0)  # ty: ignore[invalid-argument-type]
        v2.append(INF_UID,0)  # ty: ignore[invalid-argument-type]
        # Merge vectors by iteration
        it1 = v1.iteritems()
        it2 = v2.iteritems()

        i1,x1 = next(it1)
        i2,x2 = next(it2)
            
        #------------------------------
        while True:
            
            if i1.uid==INF and i2.uid==INF: break

            case = cmp(i1.uid,i2.uid)
            
            if case == 0:
                # i1 == i2
                index.append(i1)
                value.append( x1+x2 )           
                i1,x1 = next(it1)
                i2,x2 = next(it2)
                    
            elif case < 0:
                # i1 < i2
                index.append(i1)
                value.append( x1 )           
                i1,x1 = next(it1)
            else:
                # i1 > i2
                index.append(i2)
                value.append( x2 )           
                i2,x2 = next(it2)
                
        #------------------------------
        v1.pop() 
        v2.pop()

    return Vector( index=index, value=value )

#--------------------------------------------------------------
def merge_weighted_vectors(v1: Vector, w1: float, v2: Vector, w2: float) -> Vector:
    """
    Return a Vector formed by merging and weighting `v1` and `v2`.

    Parameters
    ----------
    v1, v2 : Vector
    w1, w2 : float
    
    Returns
    -------
    Vector
    
    """
    # If w1==0 or w2==0 the other vector is scaled.
    if (len(v1) == 0) and len(v2):
        return scale_vector(v2,w2)
        
    if (len(v2) == 0) and len(v1):
        return scale_vector(v1,w1)
        
    if (w1 == 1.0) and (w2 == 1.0):
        return merge_vectors(v1,v2)

    value: list[float] = []
    index: list[HasUid] = []

    if v1._index == v2._index:
        # No need to check indices => much faster
        value = [ w1*x1 + w2*x2 for (x1,x2) in zip(v1._value,v2._value) ]
        index = v1._index
    else:
        # A marker at the ends: must remove afterwards!
        v1.append(INF_UID,0)  # ty: ignore[invalid-argument-type]
        v2.append(INF_UID,0)  # ty: ignore[invalid-argument-type]
        # Merge vectors by iteration
        it1 = v1.iteritems()
        it2 = v2.iteritems()

        i1,x1 = next(it1)
        i2,x2 = next(it2)
                    
        #------------------------------
        while True:
            
            if i1.uid==INF and i2.uid==INF: break

            case = cmp(i1.uid,i2.uid)
            
            if case == 0:
                # i1 == i2
                index.append(i1)
                value.append(w1*x1+w2*x2)
                i1,x1 = next(it1)
                i2,x2 = next(it2)
                    
            elif case < 0:
                # i1 < i2
                index.append(i1)
                value.append(w1*x1)
                i1,x1 = next(it1)
            else:
                # i1 > i2
                index.append(i2)
                value.append(w2*x2)
                i2,x2 = next(it2)

        #------------------------------
        v1.pop() 
        v2.pop()
        
    return Vector( value=value, index=index )

#--------------------------------------------------------------
def scale_vector_twice(v: Vector, w: tuple[float, float]) -> tuple[Vector, Vector]:
    """
    Return a pair of Vectors weighted by different amounts.
    
    'w' is a pair of weightings.

    Parameters
    ----------
    v : Vector
    w : a pair of weightings

    Returns
    -------
    (Vector,Vector)
    
    """
    w1,w2 = w
    if w1 == 1 and w2 == 1:
        return Vector( copy=v ), Vector( copy=v )
    else:
        return (
            Vector(
                index = v._index,
                value = [ w1*x for x in v._value ]
            ),
            Vector(
                index = v._index,
                value = [ w2*x for x in v._value ]
            )
        )

#--------------------------------------------------------------
def merge_weighted_vectors_twice(
    v1: Vector,
    w1: tuple[float, float],
    v2: Vector,
    w2: tuple[float, float]
) -> tuple[Vector, Vector]:
    """
    Return a pair of Vectors obtained by merging `v1` and `v2` 
    with different weightings

    'w1' and 'w2' are weighting pairs (ie, v1 and v2
    are merged two times using different weightings).
    
    Parameters
    ----------
    v1, v2 : Vector
    w1, w2 : weighting pairs

    Returns
    -------
    (Vector,Vector)
    
    """
    if (len(v1) == 0):
        return scale_vector_twice(v2,w2)
        
    if (len(v2) == 0):
        return scale_vector_twice(v1,w1)

    value1: list[float] = []
    value2: list[float] = []
    index: list[HasUid] = []

    w11,w21 = w1
    w12,w22 = w2
    if v1._index == v2._index:
        # No need to check indices => much faster
        value1 = [ w11*x1 + w12*x2 for (x1,x2) in zip(v1._value,v2._value) ]
        value2 = [ w21*x1 + w22*x2 for (x1,x2) in zip(v1._value,v2._value) ]
        index = v1._index
    else:
        # A marker at the ends: must remove afterwards!
        v1.append(INF_UID,0)  # ty: ignore[invalid-argument-type]
        v2.append(INF_UID,0)  # ty: ignore[invalid-argument-type]

        # Merge vectors by iteration
        it1 = v1.iteritems()
        it2 = v2.iteritems()

        i1,x1 = next(it1)
        i2,x2 = next(it2)
        
        #------------------------------
        while True:
            
            if i1.uid==INF and i2.uid==INF: break

            case = cmp(i1.uid,i2.uid)
            
            if case == 0:
                # i1 == i2
                index.append(i1)
                value1.append(w11*x1+w12*x2)
                value2.append(w21*x1+w22*x2)
                
                i1,x1 = next(it1)
                i2,x2 = next(it2)
                    
            elif case < 0:
                # i1 < i2
                index.append(i1)
                value1.append(w11*x1)
                value2.append(w21*x1)
                i1,x1 = next(it1)

            else:
                # i1 > i2
                index.append(i2)
                value1.append(w12*x2)
                value2.append(w22*x2)
                i2,x2 = next(it2)

        #------------------------------
        v1.pop() 
        v2.pop()

    return (
        Vector( value=value1, index=index )
    ,   Vector( value=value2, index=index )
    )

#--------------------------------------------------------------
def extend_vector(v1: Vector, v2: Vector) -> Vector:
    """
    Return a Vector containing all the indices in `v1` and `v2`
    
    The values from `v1` are retained, but those from `v2` are 
    not copied; instead those values are zero.

    Parameters
    ----------
    v1, v2 : Vector

    Returns
    -------
    Vector
    
    """
    return merge_weighted_vectors(v1,1.0,v2,0.0)            

    