Saving and loading
==================

Save an observable, or a collection of related observables, with ``save``:

.. code-block:: python

   pyjack.save("analysis.pkl", {"data": obs, "ratio": ratio})
   restored = pyjack.load("analysis.pkl")

A filename ending in ``.gz`` enables gzip compression. Loading detects
compression from the file header:

.. testcode::

   from pathlib import Path
   from tempfile import TemporaryDirectory
   import numpy as np
   import pyjack

   obs = pyjack.observable()
   obs.create(np.arange(24.0).reshape(12, 2))

   with TemporaryDirectory() as directory:
       filename = Path(directory) / "analysis.pkl.gz"
       pyjack.save(filename, {"data": obs, "first": obs[0]})
       restored = pyjack.load(filename)
       assert np.array_equal(restored["data"].jack_samples, obs.jack_samples)
       assert np.array_equal(restored["first"].mean, obs[0].mean)

.. testoutput::
   :hide:
   :options: +ELLIPSIS

   [pyjack.save] Saved data to ...
   [pyjack.load] Loaded data from ...

The observable methods ``obs.save(filename)`` and
``pyjack.observable.load(filename)`` provide the same functionality for a
single object. Saving related observables together also lets pickle retain
shared references within that saved collection.

Why files can be large
-----------------------

Saved observables include their stored replicas, retained raw data, binned
data and cached synthetic samples when present. Compression reduces the
file size without discarding those arrays; it is not a summary-only save
format. The benefit depends on how compressible the measurements are.

Files use Python pickle. Load files only from sources you trust.
