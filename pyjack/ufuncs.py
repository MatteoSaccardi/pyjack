import numpy
import pyjack
import operator

def _sample_axes(x, axis):
    """Translate component axes, leaving sample axis 0 untouched."""
    ndim = numpy.ndim(x.mean)
    if axis is None:
        # Selects all component axes
        return tuple(range(1, ndim + 1))

    try:
        axes = (operator.index(axis),)
    except TypeError:
        axes = tuple(axis)

    result = []
    for a in axes:
        a = operator.index(a)
        if not -ndim <= a < ndim:
            # Normalize negative aces before adding the sample-axis offset
            raise ValueError(f'[pyjack.ufuncs._sample_axes] Axis {a} is out of range for an observable with {ndim} dimensions')
        result.append(a % ndim + 1)

    return tuple(result)

def _apply_ufunc(func, x, *args, **kwargs):
    shape = numpy.shape(x.mean)
    if x.creator == 'create_from_cov':
        x = x._as_samples(1000)
    samples = x.jack_samples.reshape((x.N,) + shape)
    return x._new(func(samples, *args, **kwargs))

def sqrt(x):    return _apply_ufunc(numpy.sqrt,    x)
def log(x):     return _apply_ufunc(numpy.log,     x)
def log10(x):   return _apply_ufunc(numpy.log10,   x)
def exp(x):     return _apply_ufunc(numpy.exp,     x)
def sin(x):     return _apply_ufunc(numpy.sin,     x)
def cos(x):     return _apply_ufunc(numpy.cos,     x)
def tan(x):     return _apply_ufunc(numpy.tan,     x)
def arcsin(x):  return _apply_ufunc(numpy.arcsin,  x)
def arccos(x):  return _apply_ufunc(numpy.arccos,  x)
def arctan(x):  return _apply_ufunc(numpy.arctan,  x)
def sinh(x):    return _apply_ufunc(numpy.sinh,    x)
def cosh(x):    return _apply_ufunc(numpy.cosh,    x)
def tanh(x):    return _apply_ufunc(numpy.tanh,    x)
def arcsinh(x): return _apply_ufunc(numpy.arcsinh, x)
def arccosh(x): return _apply_ufunc(numpy.arccosh, x)
def arctanh(x): return _apply_ufunc(numpy.arctanh, x)
def abs(x):     return _apply_ufunc(numpy.abs,     x)
def fabs(x):    return _apply_ufunc(numpy.fabs,    x)
def conj(x):    return _apply_ufunc(numpy.conj,    x)
def real(x):    return _apply_ufunc(numpy.real,    x)
def imag(x):    return _apply_ufunc(numpy.imag,    x)

# Recall that _apply_ufunc acts on the jackknife samples, hence the axis of the observable must be shifted by 1
def sum(x, axis=0):
    return _apply_ufunc(numpy.sum, x, axis=_sample_axes(x, axis))

def mean(x, axis=0):
    return _apply_ufunc(numpy.mean, x, axis=_sample_axes(x, axis))

def flip(x, axis=0):
    return _apply_ufunc(numpy.flip, x, axis=_sample_axes(x, axis))

def roll(x, axis=0, shift=0):
    # roll(axis=None) flattens each observable separately
    if axis is None:
        def roll_components(samples):
            flat = samples.reshape(samples.shape[0], -1)
            return numpy.roll(flat, shift=shift, axis=1).reshape(samples.shape)
        return _apply_ufunc(roll_components, x)
    return _apply_ufunc(numpy.roll, x, shift=shift, axis=_sample_axes(x, axis))

def squeeze(x, axis=None):
    # squeeze() removes singleton component dimensions
    axes = tuple(i + 1 for i, size in enumerate(numpy.shape(x.mean)) if size == 1) if axis is None else _sample_axes(x, axis)
    return _apply_ufunc(numpy.squeeze, x, axis=axes)

def transpose(x, axes=None):
    # transpose() keeps sample axis 0 fixed
    if axes is None:
        axes = tuple(reversed(range(numpy.ndim(x.mean))))
    return _apply_ufunc(numpy.transpose, x, axes=(0,) + _sample_axes(x, axes))

def concatenate(x, axis=1):
    # retains its existing default; specify axis explicitly when calling it
    items = tuple(x)
    if not items:
        raise ValueError('[pyjack.ufuncs.concatenate] concatenate requires a nonempty sequence of observables')
    if not all(isinstance(o, pyjack.observable) for o in items):
        raise TypeError('[pyjack.ufuncs.concatenate] concatenate expects observables')

    first = items[0]
    arrays = [first._sample_arrays(o)[1] for o in items]
    if axis is None:
        arrays = [a.reshape(first.N, -1) for a in arrays]
        sample_axis = 1
    else:
        axes = _sample_axes(first, axis)
        if len(axes) != 1:
            raise ValueError('[pyjack.ufuncs.concatenate] concatenate requires a single axis or None')
        sample_axis = axes[0]

    return first._new(numpy.concatenate(arrays, axis=sample_axis))

def dot(x, y):
    # evaluates corresponding samples separately because NumPy’s higher-dimensional dot has different contraction rules from matmul
    a, b = x._sample_arrays(y)
    values = numpy.stack([numpy.dot(a[i], b[0 if b.shape[0] == 1 else i]) for i in range(x.N)])
    return x._new(values)



def increase_statistics(obs, new_data):
    '''
    Increase the statistics of the observable by appending new data to the existing data.
    Apply only to primary observables!

    Parameters
    ----------
    new_data : numpy.ndarray
        New raw measurements with configurations along axis 0,
        even if create() originally used a different axis.

    Notes
    -----
    Returns a new observable built from the combined raw measurements,
    preserving the original bin size, resampling method, bootstrap
    replica count and seed. Previously excluded trailing measurements
    may complete a bin. Requires unchanged primary raw data.
    The input observable is not modified.
    '''
    increased_data = obs._appended_raw_data(new_data)
    increased_obs = pyjack.observable(description=obs.description, label=obs.label)
    increased_obs.create(increased_data, **obs._create_options)
    return increased_obs

# def sum(obs,axis=0):
#     new_jack_samples = obs.jack_samples.sum(axis=axis)
#     new_obs = observable(description=obs.description, label=obs.label)
#     new_obs.create_from_jack_samples(new_jack_samples)
#     new_obs.primary = False
#     return new_obs

# def mean(self,axis=0):
#     new_jack_samples = obs.jack_samples.mean(axis=axis)
#     new_obs = observable(description=obs.description, label=obs.label)
#     new_obs.create_from_jack_samples(new_jack_samples)
#     new_obs.primary = False
#     return new_obs

# def flip(self,axis=0):
#     return self._new(self.jack_samples.flip(axis=axis))

# def roll(self,axis=0,shift=1):
#     return self._new(numpy.roll(self.jack_samples,axis=axis,shift=shift))

# def remove_tensor(self,axis=None):
#     return self._new(self.jack_samples.squeeze(axis=axis))

# def concatenate(self, new_data):
#     '''
#     Concatenate two arrays along the last axis, ensuring compatibility.

#     Parameters
#     ----------
#     new_data : numpy.ndarray
#         The new observable array to be concatenated. It must have the same first dimensions as `data`.

#     Returns
#     -------
#     numpy.ndarray
#         The concatenated array with the same first dimension as the inputs and combined size along the last axis.

#     Raises
#     ------
#     ValueError
#         If `data` and `new_data` do not have the same first dimension or if their shapes beyond the first and last dimensions do not match.

#     Examples
#     --------
#     >>> concatenate(numpy.zeros((100,10,4)), numpy.zeros((100,10)))
#     array with shape (100,10,5)
#     >>> concatenate(numpy.zeros((100,10)), numpy.zeros((100)))
#     array with shape (100,11)
#     >>> concatenate(numpy.zeros((100,10,4)), numpy.zeros((100)))
#     ValueError: data and new_data must have the same first dimension
#     '''
#     data = self.data
#     if data.shape[0] != new_data.shape[0]:
#         raise ValueError('data and new_data must have the same first dimension')
#     while new_data.ndim < data.ndim:
#         new_data = new_data[..., numpy.newaxis]
#     if data.shape[1:-1] != new_data.shape[1:-1]:
#         raise ValueError('Shape mismatch beyond the first and last dimensions')
#     new_data = numpy.concatenate((data, new_data), axis=-1)
#     self.data = new_data
#     self.jack_samples = self.compute_jack_samples(new_data)
#     self.compute_stats_from_jack_samples(self.jack_samples)
