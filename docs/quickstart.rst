Quickstart
==========

Create an observable
--------------------

Put configurations on axis 0 and measured components on the remaining axes.
This example has 200 configurations and four components:

.. testcode::

   import numpy as np
   import pyjack

   rng = np.random.default_rng(42)
   data = rng.normal(loc=2.0, scale=0.3, size=(200, 4))

   obs = pyjack.observable(description="Four measured quantities")
   obs.create(data, binsize=5)

   central = obs.mean
   uncertainty = obs.error()
   covariance = obs.covariance_matrix()

There are now 40 bins. ``central`` and ``uncertainty`` have shape ``(4,)``;
``covariance`` has shape ``(4, 4)`` and describes uncertainty in the estimated
mean, rather than the spread of individual configurations.

.. testcode::
   :hide:

   assert obs.n_configs == 200
   assert obs.n_bins == obs.n_resamples == 40
   assert central.shape == uncertainty.shape == (4,)
   assert covariance.shape == (4, 4)

Calculate with observables
--------------------------

Indexing selects measured components. Arithmetic and the functions exported
by ``pyjack`` act on the corresponding replicas:

.. testcode::

   ratio = obs[1] / obs[0]
   transformed = pyjack.log(obs)
   total = pyjack.sum(obs, axis=0)

Use ``pyjack.log(obs)`` when propagating uncertainty. Applying
``np.log(obs.mean)`` gives a NumPy value with no propagated uncertainty.

.. testcode::
   :hide:

   assert ratio.mean.shape == total.mean.shape == ()
   assert transformed.mean.shape == (4,)
   assert np.all(np.isfinite(transformed.err))

Try bootstrap
-------------

Bootstrap resamples the same binned configurations with replacement:

.. testcode::

   boot = pyjack.observable(description="Bootstrap example")
   boot.create(
       data, method="bootstrap", binsize=5, n_resamples=2000, seed=42
   )
   low, high = boot.confidence_interval(level=0.68, method="percentile")

``boot.error()`` remains a standard deviation estimated from the replicas.
``low`` and ``high`` are interval endpoints; they can be asymmetric around
``boot.mean``. See :doc:`resampling` for interval choices and binning.

.. testcode::
   :hide:

   assert boot.n_configs == 200 and boot.n_bins == 40
   assert boot.n_resamples == 2000
   assert np.all(low <= high)
