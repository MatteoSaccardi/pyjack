Installation
============

Install from GitHub
-------------------

.. code-block:: console

   python -m pip install git+https://github.com/MatteoSaccardi/pyjack.git

For an existing checkout, install in editable mode:

.. code-block:: console

   python -m pip install -e .

The runtime dependencies are NumPy, Matplotlib and SymPy. SciPy is not
required by the fitting implementation.

Build this documentation
------------------------

The documentation build uses Python 3.11 or newer. From the repository root:

.. code-block:: console

   python -m venv .venv-docs
   source .venv-docs/bin/activate
   python -m pip install -e . -r docs/requirements.txt
   python -m sphinx -W --keep-going -b html docs docs/_build/html

Open ``docs/_build/html/index.html`` in a browser. On Windows, activate the
environment with ``.venv-docs\Scripts\activate`` instead.

Check the executable examples with:

.. code-block:: console

   python -m sphinx -W --keep-going -b doctest docs docs/_build/doctest

On systems with Make, the corresponding commands are ``make -C docs html``
and ``make -C docs doctest``. Both commands treat documentation warnings as
build failures. Generated output belongs in ``docs/_build`` and is not
intended to be committed.

Publish the HTML site
---------------------

The repository includes a ``Documentation`` GitHub Actions workflow that
checks the examples, builds the HTML and publishes it to GitHub Pages
after pushes to ``main`` in ``MatteoSaccardi/pyjack``.

Enable it once in the repository's **Settings > Pages > Build and
deployment**, selecting **GitHub Actions** as the source. Then push the
workflow and documentation changes to ``main``.

After the first successful deployment, the site is available at
`matteosaccardi.github.io/pyjack/ <https://matteosaccardi.github.io/pyjack/>`_.
The generated HTML is uploaded by the workflow; it remains excluded from
Git commits.
