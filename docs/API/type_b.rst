.. _type_b:

=============================
Evaluating type-B uncertainty
=============================

The shorter name ``tb`` has been defined as an alias for :mod:`~GTC.type_b`, to resolve the
names of objects in this module.

.. automodule:: GTC.type_b

.. autofunction:: GTC.type_b.mean

.. autofunction:: GTC.type_b.line_fit
.. autofunction:: GTC.type_b.line_fit_wls
.. autofunction:: GTC.type_b.line_fit_wtls

.. autoclass:: GTC.type_b.LineFitOLS
    :members: N, a_b, intercept, slope, ssr
    :inherited-members: x_from_y, y_from_x

.. autoclass:: GTC.type_b.LineFitWLS
    :members: N, a_b, intercept, slope, ssr
    :inherited-members: x_from_y,y_from_x

.. autoclass:: GTC.type_b.LineFitWTLS
    :members: N, a_b, intercept, slope, ssr
    :inherited-members: x_from_y,y_from_x

.. autofunction:: GTC.type_b.uniform
.. autofunction:: GTC.type_b.triangular
.. autofunction:: GTC.type_b.u_shaped
.. autofunction:: GTC.type_b.arcsine
.. autofunction:: GTC.type_b.uniform_ring
.. autofunction:: GTC.type_b.uniform_disk
.. autofunction:: GTC.type_b.unknown_phase_product
    
.. autodata:: GTC.type_b.distribution
    :annotation:
