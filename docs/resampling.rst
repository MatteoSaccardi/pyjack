Resampling and intervals
========================

Binning first
-------------

Both methods average consecutive groups of ``binsize`` configurations
before resampling. At least two complete bins are required. If the final
bin is incomplete, its configurations are excluded with a warning. The raw
measurements are retained so a later append can complete that bin.

.. list-table:: Counts available on an observable created from raw data
   :header-rows: 1
   :widths: 25 75

   * - Property
     - Meaning
   * - ``n_configs``
     - Configurations included in complete bins.
   * - ``n_bins``
     - Complete bins used for resampling.
   * - ``n_resamples``
     - Stored replicas: one per bin for jackknife, or ``n_resamples`` for bootstrap.

These properties may be ``None`` when the corresponding information is
unavailable, for example after initialization from a covariance matrix.

Autocorrelation diagnostics are available through ``obs.autocorr_time()``
and ``obs.plot_autocorrelation()`` when underlying data are available. For
binned input these describe the binned time series. The current resampling
errors do not apply a separate Gamma-method correction. Examine how the
error changes with bin size while retaining enough bins for the analysis.

Jackknife
---------

With :math:`B` bins, replica :math:`i` is the mean of the other
:math:`B-1` bins. For a derived quantity with replica values :math:`f_i`,
the variance estimate is

.. math::

   \operatorname{var}_{\mathrm{JK}}(f)
   = \frac{B-1}{B}\sum_{i=1}^{B}(f_i-\bar f)^2.

The observable's central value is the mean of its replica values. This
convention is also used after nonlinear operations.

Bootstrap
---------

Each replica draws :math:`B` bins with replacement and averages them.
``n_resamples`` controls the number of such replicas and must be at least
two. The error is their sample standard deviation, using ``ddof=1``.

``obs.mean`` is the average of the bootstrap replicas. It can differ from
the mean of the original binned data because the replica count is finite.
For an unchanged primary observable, the latter is available as
``obs.data.mean(axis=0)``.

Choosing an interval
--------------------

``confidence_interval(level=0.68, method=...)`` returns lower and upper
bounds for each component.

.. list-table:: Implemented interval constructions
   :header-rows: 1
   :widths: 20 80

   * - Method
     - Construction
   * - ``normal``
     - ``mean +/- z * err`` for the requested central coverage.
   * - ``percentile``
     - Quantiles of the stored bootstrap replicas.
   * - ``bca``
     - Bootstrap quantiles adjusted for bias and acceleration estimated from primary data.

For jackknife, requesting ``percentile`` or ``bca`` prints a warning and
falls back to ``normal``. For bootstrap observables without retained
primary data, BCa prints a warning and falls back to ``percentile``. In
particular, derived bootstrap observables generally do not retain the
primary data needed to calculate the BCa acceleration.

Quantile intervals are an additional summary of the replica distribution;
they do not change ``obs.err`` into an asymmetric error estimate.
