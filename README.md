# pyjack

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/pyjack-logo-dark.svg">
  <img src="docs/_static/pyjack-logo.svg" alt="pyjack" width="280">
</picture>

`pyjack` is a lightweight Python package for handling observables with resampling-based error propagation. It defaults to jackknife and also supports bootstrap analysis for the same observable workflow.

## Features
- Create observables from raw data
- Automatic jackknife sample generation
- Optional bootstrap over binned blocks
- Arithmetic operations in python with proper error propagation
- Support for functions like `exp`, `log`, `sqrt`, etc.
- Confidence intervals with `normal`, `percentile`, and `bca` methods
- Plotting autocorrelation
- Perform fits, see [this paper](https://arxiv.org/pdf/2209.14188)

## Documentation

[Read the HTML documentation](https://matteosaccardi.github.io/pyjack/) for the quickstart, user guide and API reference generated from the current docstrings.

To build the HTML documentation locally, use Python 3.11 or newer in your development environment and run from the repository root:

```bash
python -m pip install -e . -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Then open `docs/_build/html/index.html`. To check the executable examples:

```bash
python -m sphinx -W --keep-going -b doctest docs docs/_build/doctest
```

## Installation
```bash
pip install git+https://github.com/MatteoSaccardi/pyjack.git
```

## Upgrade
To upgrade to the latest version:
```bash
pip install --upgrade git+https://github.com/MatteoSaccardi/pyjack.git
```

## Current best install
```bash
pip install -U git+https://github.com/MatteoSaccardi/pyjack.git@main
```

## Authors

Copyright (C) 2025, Matteo Saccardi

## Usage
The syntax is inspired by the much more complete Python library [`pyobs`](https://github.com/mbruno46/pyobs).

Check out the [tests folder](https://github.com/MatteoSaccardi/pyjack/tree/main/tests) for more examples.

```python
import pyjack
import numpy

my_data = numpy.random.randn(100,10)

obs = pyjack.observable(description='My Observable')
obs.create(my_data)
print(obs)

# Arithmetic operations casted for observables

squared = obs ** 2
exponential = pyjack.exp(obs)

# Possibility to perform fits

numpy.random.seed(42)
data = numpy.random.randn(100,10)*0.3+4
obs = pyjack.observable()
obs.create(data)
fitfunc = 'params0+params1*x'
initial_guess = [3,0]
W = 'diag'
fit1 = pyjack.jackfit(fitfunc,W,initial_guess)
fit1.fit(numpy.arange(obs.data.shape[1]),obs,max_iter=1000,tol=1e-8,num_samples=10000)
print(fit1.result.success, fit1.result.message)
print(fit1.params)
fit1.plot()

```

`method='jackknife'` reproduces the original workflow. Bootstrap is opt-in and uses resampling with replacement of the binned configurations.

Bootstrap example:

```python
obs_boot = pyjack.observable(description='My Bootstrap Observable')
obs_boot.create(my_data, method='bootstrap', binsize=5, n_resamples=2000, seed=42)

low, high = obs_boot.confidence_interval(level=0.68, method='bca')
```

For runnable examples, see:
- `tests/test_jackknife.ipynb`
- `tests/test_bootstrap.ipynb`

Tutorials:
- `tutorials/tutorial_jackknife.ipynb`
- `tutorials/tutorial_bootstrap.ipynb`
- `tutorials/method_choice.md`

## License
GPL-2.0 License
