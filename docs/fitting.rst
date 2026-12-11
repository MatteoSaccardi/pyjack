Fitting
=======

Fit a model
-----------

Models are SymPy expressions in ``x`` and parameters named ``params0``,
``params1``, and so on. Parameter symbols are currently ordered
lexicographically by name; for models with ten or more parameters, check
that the order of the initial guesses matches this convention.

The fitting interface accepts real, one-dimensional measurements aligned
with ``x``. Select the components to fit before calling ``fit``.

.. testcode::

   import numpy as np
   import pyjack

   rng = np.random.default_rng(42)
   x = np.arange(8, dtype=float)
   data = 2.0 + 0.3 * x + rng.normal(scale=0.2, size=(100, 8))
   obs = pyjack.observable()
   obs.create(data)

   fit = pyjack.jackfit(
       "params0 + params1*x", W2="diag", initial_guess=[1.0, 0.0]
   )
   fit.fit(x, obs, num_samples=2000)

.. testoutput::
   :hide:
   :options: +ELLIPSIS

   [pyjack.jackfit.fit] Fit did converge: ...

.. testcode::
   :hide:

   assert fit.result.success
   design = np.column_stack((np.ones_like(x), x))
   weights = np.diag(1 / np.diag(obs.covariance_matrix()))
   expected = np.linalg.solve(design.T @ weights @ design, design.T @ weights @ obs.mean)
   assert np.allclose(fit.best_params, expected)

Access the fitted observable and evaluate the model at new points:

.. testcode::

   parameters = fit.params
   prediction = fit.extrapolate(np.linspace(0.0, 7.0, 15))

``fit.best_params`` and ``fit.cov_params`` expose the corresponding NumPy
values. ``fit.plot()`` draws the measurements and fitted curve.

Weights
-------

``W2`` is the matrix :math:`D` in the minimized statistic

.. math::

   \chi^2 = (y-f)^T D (y-f).

Use ``W2="diag"`` for the inverse diagonal of the measurement covariance,
``W2="full"`` for its full inverse, or pass an explicit weight vector or
matrix. A vector is interpreted as the diagonal of the weight matrix.
Automatic weights are recalculated from the supplied data on each fit.
The ``mean`` and ``cov`` arguments override the corresponding observable
values when supplied.

Convergence and warnings
------------------------

The minimizer is Levenberg–Marquardt with Jacobian-based parameter scaling.
``tol`` bounds the absolute cosines between the weighted residual and
weighted Jacobian columns. Residuals at estimated floating point precision
also count as convergence.

Inspect ``fit.result.success`` and ``fit.result.message``. Nonconvergence
prints a warning and retains the last iterate, including calculated
uncertainties and diagnostics. Those quantities are provisional when the
minimization has not converged.

Numerically singular inverses also print a warning and continue if a finite
inverse can be represented. A finite result does not establish that the
covariance is reliable. Redundant fitted parameters cannot be assigned
individual uncertainties by ordinary inversion. Nonfinite inverses raise
an error.

Parameter covariance and goodness of fit
----------------------------------------

Let :math:`C` be the measurement covariance, :math:`J` the Jacobian with
shape ``(n_parameters, n_measurements)``, and :math:`H=JDJ^T`.
The reported local parameter covariance is

.. math::

   C_{\mathrm{parameters}}
   = H^{-1} J D C D J^T H^{-1}.

With :math:`A=D-DJ^TH^{-1}JD`, the expected statistic is
:math:`\operatorname{tr}(CA)`. The Monte Carlo p-value uses the eigenvalues
of :math:`CA`; reconstructing :math:`C^{1/2}` is unnecessary. A diagonal
weight fit therefore does not generally use the usual chi-squared
distribution with ``n_measurements - n_parameters`` degrees of freedom.

``fit.pvalue`` contains the probability estimate and its Monte Carlo
sampling error. ``num_samples`` controls this integration and must be at
least two. ``fit.chi2exp`` contains the expected statistic and its existing
independent-bin error approximation, which may be unavailable when the bin
count is unknown.

The current parameter errors use the local covariance calculation;
``fit`` does not refit each jackknife or bootstrap replica. Correlations
between fitted parameters and the original measurements are not retained.
