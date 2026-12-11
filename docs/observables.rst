Working with observables
========================

Input layout and component axes
-------------------------------

The configuration axis is specified by ``create(..., axis=...)`` and moved
to the front internally. All subsequent indexing and operation axes refer
to the measured components, excluding the configuration or replica axis.

For an observable with mean shape ``(3, 4)``, ``obs[0]`` selects its first row
and ``pyjack.sum(obs, axis=1)`` sums its columns. ``obs.shape`` is ``(3, 4)``.

Use the functions exported by ``pyjack`` for reductions and transformations:

.. code-block:: python

   row_sums = pyjack.sum(obs, axis=1)
   transposed = pyjack.transpose(obs)
   flattened_sum = pyjack.sum(obs, axis=None)

For ``pyjack.concatenate``, specify ``axis`` explicitly; its existing default
is ``axis=1``. For example, concatenate vector observables along ``axis=0``.

Keeping correlations
---------------------

For quantities measured on the same configurations, put their components in
one input array and derive quantities by indexing that observable. This
keeps their replica ordering aligned:

.. testcode::

   import numpy as np
   import pyjack

   rng = np.random.default_rng(7)
   common = rng.normal(size=100)
   measurements = np.column_stack((2 + common, 3 + 0.5 * common))
   joint = pyjack.observable()
   joint.create(measurements)

   difference = joint[1] - joint[0]

Do not assume that equal replica counts make independently generated
bootstrap samples correspond to the same resampled configurations.

Starting from a covariance matrix
---------------------------------

An observable can also be initialized with a mean and its covariance:

.. testcode::

   parameters = pyjack.observable(description="External parameters")
   parameters.create_from_cov(
       np.array([2.0, 3.0]),
       np.array([[0.04, 0.01], [0.01, 0.09]]),
   )

   sampled = parameters.sample(N=2000, seed=42)
   ratio = sampled[1] / sampled[0]

For calculations involving several components, call ``sample()`` once and
index the returned observable. Components extracted directly from
``parameters`` also retain their connection to its joint covariance.
Separately initialized observables do not acquire a cross-covariance merely
because their means or covariances are equal.

.. testcode::
   :hide:

   assert np.isfinite(difference.err)
   assert sampled.n_resamples == 2000
   assert np.isfinite(ratio.mean) and np.isfinite(ratio.err)

Appending measurements
----------------------

The method updates an observable in place; the function returns a new one:

.. code-block:: python

   obs.increase_statistics(new_data)
   extended = pyjack.increase_statistics(obs, more_data)

Appending requires an unchanged primary observable created from raw data.
New measurements must have their configuration axis at position 0, even
when the original ``create`` call specified another axis. The original
bin size, resampling method, bootstrap replica count and seed are reused.
