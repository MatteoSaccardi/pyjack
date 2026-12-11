API reference
=============

These entries are generated from the current checkout and its docstrings.
The user guide describes the main workflows and current limitations.

Observables
-----------

.. autoclass:: pyjack.observable
   :members:
   :member-order: bysource

Fits
----

.. autoclass:: pyjack.jackfit
   :class-doc-from: class
   :members: fit, extrapolate, plot, chi2, chi2_residuals, compute_proj, compute_chi2exp, compute_cov_params, compute_pvalue
   :member-order: bysource

   :param expr_model: SymPy expression in ``x`` and parameter names such as ``params0``.
   :param W2: ``"diag"``, ``"full"``, or an explicit weight vector or matrix.
   :param initial_guess: Initial parameter vector, in lexicographic parameter-name order.

Arithmetic and array operations
-------------------------------

The following functions accept observables and propagate their uncertainty
through corresponding resampling replicas. Operation axes refer to the
components of the observable, not the replica axis.

.. autofunction:: pyjack.sum

.. autofunction:: pyjack.mean

.. autofunction:: pyjack.flip

.. autofunction:: pyjack.roll

.. autofunction:: pyjack.squeeze

.. autofunction:: pyjack.transpose

.. autofunction:: pyjack.concatenate

.. autofunction:: pyjack.dot

.. autofunction:: pyjack.increase_statistics

Elementary functions
--------------------

Each function returns a new observable. NumPy supplies the corresponding
elementary operation on each replica; its domain restrictions still apply.

.. autofunction:: pyjack.exp

.. autofunction:: pyjack.log

.. autofunction:: pyjack.log10

.. autofunction:: pyjack.sqrt

.. autofunction:: pyjack.sin

.. autofunction:: pyjack.cos

.. autofunction:: pyjack.tan

.. autofunction:: pyjack.arcsin

.. autofunction:: pyjack.arccos

.. autofunction:: pyjack.arctan

.. autofunction:: pyjack.sinh

.. autofunction:: pyjack.cosh

.. autofunction:: pyjack.tanh

.. autofunction:: pyjack.arcsinh

.. autofunction:: pyjack.arccosh

.. autofunction:: pyjack.arctanh

.. autofunction:: pyjack.abs

.. autofunction:: pyjack.fabs

.. autofunction:: pyjack.conj

.. autofunction:: pyjack.real

.. autofunction:: pyjack.imag

Saving, loading and plotting helpers
------------------------------------

.. autofunction:: pyjack.save

.. autofunction:: pyjack.load

.. autofunction:: pyjack.pretty_print

.. autofunction:: pyjack.plt_errorbar_fill_color

.. autofunction:: pyjack.plt_errorbar_fillx_color
