pyjack
======

Resampling and error propagation in Python
-----------------------------------------------

``pyjack`` represents measured quantities as observables carrying a mean,
an uncertainty and a covariance matrix. Arithmetic and supported functions
operate on their resampling replicas, so correlations between components
can propagate through a calculation.

Jackknife is the default. Bootstrap, confidence intervals, autocorrelation
diagnostics and weighted fits are also available.

Start with :doc:`quickstart`, or look up a method in the :doc:`api`.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   observables
   resampling
   fitting
   persistence

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api

More examples
-------------

The repository includes `jackknife and bootstrap tutorials
<https://github.com/MatteoSaccardi/pyjack/tree/main/tutorials>`_.
Planned additions are recorded in `TODO.txt
<https://github.com/MatteoSaccardi/pyjack/blob/main/TODO.txt>`_.

``pyjack`` is distributed under the `GNU General Public License, version 2
<https://github.com/MatteoSaccardi/pyjack/blob/main/LICENSE>`_.

* :ref:`genindex`
* :ref:`search`
