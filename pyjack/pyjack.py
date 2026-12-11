import numpy
import matplotlib.pyplot as plt
from .utils import pretty_print, save, load
from statistics import NormalDist
import warnings

PLOT_STYLE = {'font.size': 16, 'text.usetex': True, 'font.family': 'serif'}

import socket
from datetime import datetime

class observable:
    __array_priority__ = 1000

    def __init__(self, description=None, label=None):
        '''
        Initialize an observable object with optional description and label.

        Parameters
        ----------
        description : str, optional
            A brief description of the observable (default is None).
        label : str, optional
            A label for the observable, used for identification (default is None).

        Attributes
        ----------
        description : str
            Description of the observable.
        label : str
            Label of the observable.
        data : numpy.ndarray or None
            The input data associated with the observable.
        jack_samples : numpy.ndarray or None
            Jackknife samples derived from the input data.
        N : int or None
            The number of configurations in the input data.
        shape : tuple or None
            The shape of the observable without the configuration axis.
        mean : numpy.ndarray or None
            The mean of the jackknife samples.
        err : numpy.ndarray or None
            The standard deviation of the jackknife samples.
        cov : numpy.ndarray or None
            The covariance matrix of the jackknife samples.
        tau_int : numpy.ndarray or None
            The integrated autocorrelation time of the observable.
        '''
        self.description = description
        self.label = label
        
        self.primary = True
        self.creator = None
        self.resampling_method = None
        self.data = None
        self._raw_data = None
        self._create_options = None
        self._sampled = {}
        self._cov_source = None
        self._cov_indices = None
        self.jack_samples = None
        self.N = None
        # self.shape = None
        self.mean = None
        self.err = None
        self.cov = None
        self.tau_int = None

        hostname = socket.gethostname()
        try:
            ip_address = socket.gethostbyname(hostname)
        except socket.gaierror:
            ip_address = 'unresolved'

        self.creation_info = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'hostname': hostname,
            'ip': ip_address
        }
    
    def create(self, data, axis=0, binsize=1, method='jackknife', n_resamples=1000, seed=None):
        '''
        Create the observable from raw data and compute resampling statistics.

        Parameters
        ----------
        data : array_like
            Input data. Configurations are assumed to lie on the first axis unless
            `axis` is specified otherwise.
        axis : int, optional
            Axis containing configurations. It is moved to the front before further
            processing.
        binsize : int, optional
            Positive integer number of configurations per block. Trailing
            configurations that do not fill a block are dropped with a warning.
            At least two complete blocks are required.
        method : {'jackknife', 'bootstrap'}, optional
            Resampling method. The default is `'jackknife'` to preserve backward
            compatibility with existing code.
        n_resamples : int, optional
            Number of bootstrap replicas when `method='bootstrap'`. 
            Must be an integer >= 2.
        seed : int or None, optional
            Seed for bootstrap resampling. Ignored for jackknife.

        Attributes
        ----------
        data : numpy.ndarray
            The input data with configurations along the first axis.
        N : int
            The number of configurations or replicas used internally by the observable.
        shape : tuple
            The shape of the observable without the configuration axis.
        jack_samples : numpy.ndarray
            Internal replica array. For jackknife observables these are jackknife
            samples; for bootstrap observables these are bootstrap replicas. The
            name is preserved for backward compatibility.
        mean : numpy.ndarray
            The mean of the resampling replicas.
        err : numpy.ndarray
            The standard deviation of the observable estimated from the active
            resampling method.
        cov : numpy.ndarray
            The covariance matrix estimated from the active resampling method.
        tau_int : numpy.ndarray
            The integrated autocorrelation time of the observable.

        Notes
        -----
        Reinitializes this observable. Results are computed on a temporary
        observable and adopted only after successful construction.
        Previous cached synthetic samples and raw-data metadata are replaced.
        '''
        updated = observable(description=self.description, label=self.label)
        updated.creation_info = self.creation_info
        updated.primary = True
        updated.creator = 'create'
        updated.resampling_method = method
        data = numpy.array(data, copy=True)
        if axis != 0:
            data = numpy.moveaxis(data, axis, 0)
        
        if not isinstance(binsize, (int, numpy.integer)) or binsize < 1:
            raise ValueError('[pyjack.observable.create] binsize must be a positive integer')

        # Binning happens before either jackknife or bootstrap, so the existing
        # jackknife workflow is preserved and the bootstrap path naturally becomes
        # a block bootstrap over the binned configurations.
        N_orig = data.shape[0]
        n_bins, remainder = divmod(N_orig, binsize)
        if n_bins < 2:
            raise ValueError('[pyjack.observable.create] At least two complete bins are required')
        updated._raw_data = data
        updated._create_options = dict(binsize=binsize, method=method, n_resamples=n_resamples, seed=seed)
        if remainder:
            warnings.warn(f'[pyjack.observable.create] Dropping {remainder} trailing configuration(s) (binsize={binsize}, total={N_orig}).', stacklevel=2)
            data = data[:n_bins * binsize]
        if binsize > 1:
            data = numpy.array([numpy.mean(b, axis=0) for b in numpy.split(data, n_bins, axis=0)])

        updated.data = data
        updated.N = data.shape[0]

        if method == 'jackknife':
            updated.jack_samples = updated.compute_jack_samples(data)
            updated.compute_stats_from_jack_samples(updated.jack_samples)
        elif method == 'bootstrap':
            updated.jack_samples = updated.compute_bootstrap_samples(data, n_resamples=n_resamples, seed=seed)
            updated.compute_stats_from_bootstrap_samples(updated.jack_samples)
        else:
            raise ValueError(f"[pyjack.observable.create] Unknown method '{method}'. Use 'jackknife' or 'bootstrap'.")
        self.__dict__.update(updated.__dict__)

    def compute_jack_samples(self, data=None):
        '''
        Compute jackknife samples of input data.

        Parameters
        ----------
        data : array_like
            Input data, shape (N, ...).

        Returns
        -------
        jack_samples : array_like
            Jackknife samples, shape (N, ...).
        '''
        if data is None:
            data = self.data
        
        # OLD CODE
        # return numpy.array([
        #         numpy.mean(numpy.delete(data, i, axis=0), axis=0)
        #         for i in range(data.shape[0])
        #     ])

        # Sum all bins, then subtract each bin to get the 'leave-one-out' sum
        total_sum = numpy.sum(data, axis=0)
        # Jackknife sample i is (Total - bin_i) / (N_bins - 1)
        return (total_sum - data) / (data.shape[0] - 1)

    def compute_bootstrap_samples(self, data=None, n_resamples=1000, seed=None):
        '''
        Compute bootstrap replicas by resampling the binned configurations with replacement.

        Parameters
        ----------
        data : array_like, optional
            Input data with shape `(N, ...)`, where `N` is the number of binned
            configurations.
        n_resamples : int, optional
            Number of bootstrap replicas to generate. Must be an integer >= 2.
        seed : int or None, optional
            Seed used to initialize the bootstrap random number generator.

        Returns
        -------
        bootstrap_samples : array_like
            Bootstrap replicas with shape `(n_resamples, ...)`.
        '''
        if data is None:
            data = self.data

        if isinstance(n_resamples, (bool, numpy.bool_)) or not isinstance(n_resamples, (int, numpy.integer)) or n_resamples < 2:
            raise ValueError('[pyjack.observable.compute_bootstrap_samples] n_resamples must be an integer >= 2')

        rng = numpy.random.default_rng(seed)
        n_cfg = data.shape[0]
        indices = rng.integers(0, n_cfg, size=(n_resamples, n_cfg))
        return numpy.mean(data[indices], axis=1)
        
    def compute_stats_from_jack_samples(self, jack_samples=None):
        '''
        Computes statistical properties from jackknife samples.

        Parameters
        ----------
        jack_samples : numpy.ndarray
            Jackknife samples, excluding one configuration at a time.

        Attributes
        ----------
        mean : numpy.ndarray
            The mean of the jackknife samples.
        err : numpy.ndarray
            The standard deviation of the jackknife samples.
        cov : numpy.ndarray
            The covariance matrix of the jackknife samples.
        tau_int : numpy.ndarray
            The integrated autocorrelation time of the observable.
        '''
        if jack_samples is None:
            jack_samples = self.jack_samples
        self.jack_samples = jack_samples
        self.N = self.jack_samples.shape[0]
        
        self.mean = numpy.mean(self.jack_samples, axis=0)
        diffs = self.jack_samples - self.mean
        self.err = numpy.sqrt((self.N - 1) / self.N * numpy.sum(numpy.abs(diffs)**2, axis=0))

        reshaped = self.jack_samples.reshape(self.N, -1)
        diffs = reshaped - reshaped.mean(axis=0)
        self.cov = (self.N - 1) / self.N * (diffs.T @ numpy.conj(diffs))

        # Autocorrelation time
        self.tau_int = numpy.zeros(reshaped.shape[1])
        for i in range(reshaped.shape[1]):
            v = reshaped[:, i] - numpy.mean(reshaped[:, i])
            norm = numpy.dot(v, numpy.conj(v)).real
            acf = []
            for lag in range(1, self.N // 2):
                c_lag = numpy.dot(v[:-lag], numpy.conj(v[lag:])).real
                acf_val = c_lag / norm
                if acf_val < 0:
                    break
                acf.append(acf_val)
            self.tau_int[i] = 0.5 + numpy.sum(acf)
        self.tau_int = self.tau_int.reshape(self.shape)

    def compute_stats_from_bootstrap_samples(self, bootstrap_samples=None):
        '''
        Compute statistical properties from bootstrap replicas.

        Parameters
        ----------
        bootstrap_samples : array_like, optional
            Bootstrap replicas with shape `(Nrep, ...)`.

        Notes
        -----
        Bootstrap replicas are treated as ordinary Monte Carlo draws of the estimator,
        so errors and covariances use the usual sample formulas with `ddof=1`.
        '''
        if bootstrap_samples is None:
            bootstrap_samples = self.jack_samples

        self.jack_samples = bootstrap_samples
        self.N = self.jack_samples.shape[0]

        self.mean = numpy.mean(self.jack_samples, axis=0)
        self.err = numpy.std(self.jack_samples, axis=0, ddof=1)

        reshaped = self.jack_samples.reshape(self.N, -1)
        self.cov = numpy.cov(reshaped, rowvar=False, ddof=1)

        # Bootstrap replicas do not define an autocorrelation time. When primary data
        # are available, estimate tau_int from the underlying binned time series instead.
        if self.data is not None:
            self.tau_int = self.compute_tau_int_from_data(self.data)
        else:
            self.tau_int = numpy.full(self.shape, numpy.nan)

    def compute_tau_int_from_data(self, data=None):
        '''
        Estimate the integrated autocorrelation time from a configuration time series.

        Parameters
        ----------
        data : array_like, optional
            Time-ordered data with configurations on the first axis.

        Returns
        -------
        tau_int : array_like
            Integrated autocorrelation time with the observable shape.
        '''
        if data is None:
            data = self.data

        reshaped = numpy.asarray(data).reshape(data.shape[0], -1)
        tau_int = numpy.zeros(reshaped.shape[1])
        for i in range(reshaped.shape[1]):
            v = reshaped[:, i] - numpy.mean(reshaped[:, i])
            norm = numpy.dot(v, numpy.conj(v)).real
            if norm == 0:
                tau_int[i] = 0.5
                continue

            acf = []
            for lag in range(1, reshaped.shape[0] // 2):
                c_lag = numpy.dot(v[:-lag], numpy.conj(v[lag:])).real
                acf_val = c_lag / norm
                if acf_val < 0:
                    break
                acf.append(acf_val)
            tau_int[i] = 0.5 + numpy.sum(acf)

        return tau_int.reshape(data.shape[1:])

    def compute_bca_interval(self, level=0.68):
        '''
        Compute a bias-corrected and accelerated (BCa) bootstrap confidence interval.

        Parameters
        ----------
        level : float, optional
            Central coverage probability, e.g. `0.68` or `0.95`.

        Returns
        -------
        tuple of array_like
            Lower and upper BCa bounds with the observable shape.

        Notes
        -----
        BCa intervals improve on plain percentile intervals by correcting for:

        - bias in the bootstrap distribution (`z0`)
        - skewness / nonlinearity through the acceleration parameter (`a`)

        The acceleration is estimated from a jackknife over the underlying binned
        primary data. Therefore BCa is only available when the observable still
        retains primary data.

        The bias correction compares the bootstrap samples with the mean
        of the retained binned measurements.
        '''
        if getattr(self, 'resampling_method', 'jackknife') != 'bootstrap':
            print('[pyjack.observable.compute_bca_interval] Warning: BCa is defined here only for bootstrap observables. Falling back to normal interval.')
            return self.confidence_interval(level=level, method='normal')

        if self.data is None:
            print("[pyjack.observable.compute_bca_interval] Warning: BCa requires underlying primary data. Falling back to percentile interval.")
            return self.confidence_interval(level=level, method='percentile')

        alpha = 0.5 * (1.0 - level)
        normal = NormalDist()

        samples = self.jack_samples.reshape(self.N, -1)
        theta_hat = numpy.mean(self.data, axis=0).reshape(-1)

        # Bias-correction term from the fraction of bootstrap replicas below the
        # observed estimate. Clipping avoids infinities in the inverse normal CDF.
        prop_less = numpy.mean(samples < theta_hat[None, :], axis=0)
        eps = 0.5 / self.N
        prop_less = numpy.clip(prop_less, eps, 1.0 - eps)
        z0 = numpy.array([normal.inv_cdf(p) for p in prop_less])

        # Acceleration comes from the classical jackknife influence values computed
        # on the underlying binned primary data.
        jk = self.compute_jack_samples(self.data).reshape(self.data.shape[0], -1)
        jk_mean = numpy.mean(jk, axis=0)
        delta = jk_mean[None, :] - jk
        num = numpy.sum(delta ** 3, axis=0)
        den = 6.0 * numpy.sum(delta ** 2, axis=0) ** 1.5
        accel = numpy.divide(num, den, out=numpy.zeros_like(num), where=den != 0)

        z_alpha_low = normal.inv_cdf(alpha)
        z_alpha_high = normal.inv_cdf(1.0 - alpha)

        def adjusted_prob(z_alpha):
            numer = z0 + z_alpha
            denom = 1.0 - accel * numer
            adjusted = z0 + numer / denom
            probs = numpy.array([normal.cdf(val) for val in adjusted])
            return numpy.clip(probs, 0.0, 1.0)

        p_low = adjusted_prob(z_alpha_low)
        p_high = adjusted_prob(z_alpha_high)

        lower = numpy.array([
            numpy.quantile(samples[:, i], p_low[i]) for i in range(samples.shape[1])
        ])
        upper = numpy.array([
            numpy.quantile(samples[:, i], p_high[i]) for i in range(samples.shape[1])
        ])

        return lower.reshape(self.shape), upper.reshape(self.shape)

    def create_from_jack_samples(self, jack_samples=None):
        '''
        Initialize observable from jackknife samples.
        
        Parameters
        ----------
        jack_samples : numpy.ndarray
            Jackknife samples, excluding one configuration at a time.
        
        Attributes
        ----------
        mean : numpy.ndarray
            The mean of the jackknife samples.
        err : numpy.ndarray
            The standard deviation of the jackknife samples.
        cov : numpy.ndarray
            The covariance matrix of the jackknife samples.
        tau_int : numpy.ndarray
            The integrated autocorrelation time of the observable.

        Notes
        -----
        Reinitializes this observable. Results are computed on a temporary
        observable and adopted only after successful construction.
        Previous cached synthetic samples and raw-data metadata are replaced.
        '''

        if jack_samples is None:
            jack_samples = self.jack_samples
        jack_samples = numpy.asarray(jack_samples)

        if jack_samples.ndim == 0 or jack_samples.shape[0] < 2:
            raise ValueError('[pyjack.observable.create_from_jack_samples] At least two jackknife samples are required')

        updated = observable(description=self.description, label=self.label)
        updated.creation_info = self.creation_info
        updated.creator = 'create_from_jack_samples'
        updated.resampling_method = 'jackknife'
        updated.compute_stats_from_jack_samples(jack_samples)
        updated.data = updated.data_from_jack()

        self.__dict__.update(updated.__dict__)

    def create_from_bootstrap_samples(self, bootstrap_samples=None):
        '''
        Initialize observable from bootstrap replicas.

        Parameters
        ----------
        bootstrap_samples : array_like
            Bootstrap replicas with shape `(Nrep, ...)`.

        Attributes
        ----------
        mean : numpy.ndarray
            The mean of the bootstrap replicas.
        err : numpy.ndarray
            The standard deviation estimated from the bootstrap replicas.
        cov : numpy.ndarray
            The covariance matrix estimated from the bootstrap replicas.
        tau_int : numpy.ndarray
            The integrated autocorrelation time estimated from the underlying data
            when available, otherwise `nan`.

        Notes
        -----
        Reinitializes this observable. Results are computed on a temporary
        observable and adopted only after successful construction.
        Previous cached synthetic samples and raw-data metadata are replaced.
        '''
        if bootstrap_samples is None:
            bootstrap_samples = self.jack_samples
        bootstrap_samples = numpy.asarray(bootstrap_samples)

        if bootstrap_samples.ndim == 0 or bootstrap_samples.shape[0] < 2:
            raise ValueError('[pyjack.observable.create_from_bootstrap_samples] At least two bootstrap samples are required')

        updated = observable(description=self.description, label=self.label)
        updated.creation_info = self.creation_info
        updated.creator = 'create_from_bootstrap_samples'
        updated.resampling_method = 'bootstrap'
        updated.compute_stats_from_bootstrap_samples(bootstrap_samples)

        self.__dict__.update(updated.__dict__)

    def create_from_cov(self, mean, cov):
        '''
        Create observable from mean and covariance matrix.
        
        Parameters
        ----------
        mean : array_like
            Mean of observable, shape (...)
        cov : array_like
            Covariance matrix of observable, shape (..., ...)

        Attributes
        ----------
        mean : numpy.ndarray
            Central value of the observable.
        err : numpy.ndarray
            Standard deviation extracted from the covariance.
        cov : numpy.ndarray
            Covariance matrix of the observable.

        Notes
        -----
        Reinitializes this observable only after all calculations succeed.

        The input arrays are copied. Components extracted by indexing retain
        the original mean and full covariance matrix. Their automatically
        generated samples preserve the correlations in that matrix.

        Calling create_from_cov() again changes this observable. Components
        extracted before that call keep the earlier values.

        Use create_from_cov() rather than modifying mean or cov in place.
        '''
        mean = numpy.array(mean, copy=True)
        cov_array = numpy.atleast_2d(cov)

        if cov_array.shape != (mean.size, mean.size):
            raise ValueError('[pyjack.observable.create_from_cov] Covariance dimensions must match the flattened mean')

        err = numpy.sqrt(numpy.diag(cov_array)).reshape(mean.shape)

        updated = observable(description=self.description, label=self.label)
        updated.creation_info = self.creation_info
        updated.creator = 'create_from_cov'
        updated.resampling_method = None
        updated.mean = mean
        updated.cov = numpy.array(cov, copy=True)
        updated.err = err

        self.__dict__.update(updated.__dict__)

    def sample(self, N=1000, seed=42, method=None):
        '''
        Generate resampling replicas from mean and covariance matrix.

        Parameters
        ----------
        N : int, optional
            Number of replicas to generate. Default is 1000. Must be an integer >= 2.
        seed : int, optional
            Seed used for random generation.
        method : {'jackknife', 'bootstrap'} or None, optional
            Replica type to generate. If omitted, uses the observable method when
            available and falls back to `'jackknife'` for backward compatibility.

        Returns
        -------
        observable
            A new observable generated from synthetic replicas consistent with the
            current mean and covariance.

        Notes
        -----
        If this observable was obtained by indexing an observable initialized
        with create_from_cov(), generate all components of the original
        observable together, then return the requested components.

        For calculations involving several components, call sample() once
        on the original observable and index the returned result.
        '''
        if isinstance(N, (bool, numpy.bool_)) or not isinstance(N, (int, numpy.integer)) or N < 2:
            raise ValueError('[pyjack.observable.sample] N must be an integer >= 2')
        
        target_method = method or self.resampling_method or 'jackknife'
        source = getattr(self, '_cov_source', None)
        if source is not None:
            full = source.sample(N, seed=seed, method=target_method)
            selected = self._select_cov_samples(full)
            selected.description = self.description
            selected.label = self.label
            return selected

        obs = observable(description=self.description, label=self.label)

        mean = numpy.asarray(self.mean)
        shape = mean.shape
        flat_mean = mean.ravel()
        dim = flat_mean.shape[0]

        # Flattened covariance matrix
        cov = numpy.atleast_2d(self.cov)
        if cov.shape != (dim, dim):
            raise ValueError(f'[pyjack.observable.sample] Covariance shape {cov.shape} incompatible with mean shape {shape}')

        rng = numpy.random.default_rng(seed)

        if target_method == 'jackknife':
            fluctuations = rng.multivariate_normal(
                mean=numpy.zeros(dim),
                cov=cov * N,
                size=N
            )
            fluctuations -= fluctuations.mean(axis=0)
            data_samples = flat_mean[None, :] + fluctuations
            data_samples = data_samples.reshape((N,) + shape)
            obs.create(data_samples, method='jackknife')
        elif target_method == 'bootstrap':
            data_samples = rng.multivariate_normal(
                mean=flat_mean,
                cov=cov,
                size=N
            )
            data_samples = data_samples.reshape((N,) + shape)
            obs.create_from_bootstrap_samples(data_samples)
        else:
            raise ValueError(f"[pyjack.observable.sample] Unknown method '{target_method}'. Use 'jackknife' or 'bootstrap'.")
        return obs

    def _covariance_source(self):
        """
        Retain the full mean, covariance and cached samples when components
        are extracted by indexing.

        For example, p[0] and p[1] must retain p's full covariance matrix
        and use samples generated together for both components.
        """
        source = getattr(self, '_cov_source', None)
        if source is None:
            source = object.__new__(observable)
            source.__dict__ = self.__dict__.copy()
            source._cov_source = None
            source._cov_indices = None
            self._cov_source = source
            self._cov_indices = None
        return source

    def _select_cov_samples(self, sampled):
        """
        Extract the requested components from samples of the original observable.

        Preserve the row order so corresponding samples of different
        components remain paired.
        """
        indices = getattr(self, '_cov_indices', None)
        if indices is None:
            return sampled
        values = sampled.jack_samples.reshape(sampled.N, -1)[:, indices]
        selected = sampled._new(values.reshape((sampled.N,) + numpy.shape(self.mean)))
        selected.description = self.description
        selected.label = self.label
        return selected
    
    def _as_samples(self, N, method='jackknife'):
        """
        Return N cached jackknife or bootstrap samples.

        For a vector p initialized with create_from_cov(), p[0] and p[1]
        select columns from the same samples generated for p. This retains
        the covariance supplied when p was created.

        To specify correlations between quantities, supply them together
        in one create_from_cov() call with their full covariance matrix.
        """
        source = getattr(self, '_cov_source', None)
        if source is not None:
            return self._select_cov_samples(source._as_samples(N, method))
        cache = getattr(self, '_sampled', None)
        if not isinstance(cache, dict):
            legacy = cache
            cache = {}
            if legacy is not None:
                cache[(legacy.N, legacy.resampling_method)] = legacy
            self._sampled = cache
        key = (N, method)
        if key not in cache:
            cache[key] = self.sample(N, seed=None, method=method)
        return cache[key]


    def data_from_jack(self):
        '''
        Reconstruct original data from jackknife samples.
        '''
        jk_samples = self.jack_samples
        jk = numpy.asarray(jk_samples)
        N = jk.shape[0]
        mean_full = jk.mean(axis=0)
        data = N * mean_full - (N - 1) * jk
        return data

    def confidence_interval(self, level=0.68, method='normal'):
        '''
        Compute a confidence interval for the observable.

        Parameters
        ----------
        level : float, optional
            Central coverage probability, e.g. `0.68` or `0.95`.
        method : {'normal', 'percentile', 'bca'}, optional
            Interval construction method.

            - `'normal'`: symmetric interval `mean +/- z * err`
            - `'percentile'`: bootstrap percentile interval from the stored replicas
            - `'bca'`: bias-corrected and accelerated bootstrap interval

        Returns
        -------
        tuple of array_like
            Lower and upper bounds with the observable shape.
        '''
        if not (0.0 < level < 1.0):
            raise ValueError('[pyjack.observable.confidence_interval] level must be between 0 and 1')

        alpha = 0.5 * (1.0 - level)

        # Jackknife naturally supports the usual symmetric error interval. If a
        # bootstrap-style interval is requested, keep the workflow alive but report
        # the method switch explicitly.
        if getattr(self, 'resampling_method', 'jackknife')  == 'jackknife' and method != 'normal':
            print(f"[pyjack.observable.confidence_interval] Warning: method='{method}' is not available for jackknife observables. Using method='normal' instead.")
            method = 'normal'

        if method == 'normal':
            z = NormalDist().inv_cdf(1.0 - alpha)
            return self.mean - z * self.err, self.mean + z * self.err

        if method == 'percentile':
            if getattr(self, 'resampling_method', 'jackknife') != 'bootstrap':
                print("[pyjack.observable.confidence_interval] Warning: percentile intervals require method='bootstrap'. Using method='normal' instead.")
                return self.confidence_interval(level=level, method='normal')
            lower, upper = numpy.quantile(self.jack_samples, [alpha, 1.0 - alpha], axis=0)
            return lower, upper

        if method == 'bca':
            return self.compute_bca_interval(level=level)

        raise ValueError(f"[pyjack.observable.confidence_interval] Unknown interval method '{method}'.")


    def error(self):
        '''
        Standard error of observable.
        
        Returns
        -------
        error : array_like
            Standard error of observable, shape (...)
        '''
        return self.err

    def covariance_matrix(self):
        '''
        Covariance matrix of observable.
        
        Returns
        -------
        cov : array_like
            Covariance matrix of observable, shape (..., ...)
        '''
        return self.cov

    def autocorr_time(self):
        '''
        Autocorrelation time of observable.
        
        Returns
        -------
        tau_int : array_like
            Autocorrelation time of observable, shape (...)
        '''
        return self.tau_int

    def plot_autocorrelation(self, which_obs=[0]):
        if self.data is None:
            if getattr(self, 'resampling_method', 'jackknife')  == 'bootstrap':
                raise ValueError('[pyjack.observable.plot_autocorrelation] Bootstrap-derived observables do not retain reconstructible time-series data.')
            self.data = self.data_from_jack()
        N = self.data.shape[0]
        data = self.data.reshape(N,-1)
        
        with plt.rc_context(PLOT_STYLE):
            self._plot_autocorrelation(data, N, which_obs)

    def _plot_autocorrelation(self, data, N, which_obs):
        plt.figure(figsize=(10,5))

        for idx,iobs in enumerate(which_obs):
            mean_obs = numpy.mean(data[:,iobs])
            diffs0 = data[:,iobs] - mean_obs
            gamma0 = diffs0 @ diffs0 / N
            gammas = [ gamma0 ]
            # tauint = 0.5
            for t in range(1, int(N/2)):
                diffs_i = data[0:N-t,iobs] - mean_obs
                diffs_i_plus_t = data[t:,iobs] - mean_obs
                gamma_t = diffs_i @ diffs_i_plus_t / ( N - t )
                gammas.append(gamma_t)
                # tauint += gamma_t / gamma0
            plt.plot(gammas, color=f'C{idx}', label=rf'Obs {iobs}, $\tau_{{\mathrm{{int}}}} = {numpy.ravel(self.tau_int)[iobs]:.2f}$')

        plt.legend()
        plt.xlabel(r'$t$')
        plt.title(rf'$\Gamma(t) = \frac{{1}}{{N-t}} \sum_{{i=1}}^{{N-t}} (\mathcal{{O}}_i - \overline{{\mathcal{{O}}}}) (\mathcal{{O}}_{{i+t}} - \overline {{\mathcal{{O}}}})$ , $N={N}$')
        plt.tight_layout()
        plt.draw()
        plt.show()

    @property
    def n_resamples(self):
        """Number of stored resampling replicas, or None if unavailable."""
        if self.creator == 'create_from_cov' or self.jack_samples is None:
            return None
        return self.jack_samples.shape[0]

    @property
    def n_bins(self):
        """Number of resampled bins, or None if unavailable."""
        if self.creator == 'create' and self.data is not None:
            return self.data.shape[0]
        if getattr(self, 'resampling_method', None) == 'jackknife':
            return self.n_resamples
        return None

    @property
    def n_configs(self):
        """Number of retained raw configurations, or None if unavailable."""
        options = getattr(self, '_create_options', None)
        if self.creator != 'create' or options is None or self.n_bins is None:
            return None
        return self.n_bins * options['binsize']
    
    @property
    def shape(self):
        try:
            return self.jack_samples.shape[1:]
        except:
            return self.mean.shape
    
    def __len__(self):
        return self.jack_samples.shape[1]
    
    def save(self, filename):
        save(filename, self)
    
    def load(filename):
        return load(filename)

    def _appended_raw_data(self, new_data):
        raw_data = getattr(self, '_raw_data', None)
        if not self.primary or self.creator != 'create' or raw_data is None:
            raise ValueError('[pyjack.observable._appended_raw_data] Unchanged primary raw data are required')
        return numpy.concatenate((raw_data, numpy.asarray(new_data)), axis=0)
    
    def increase_statistics(self, new_data):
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
        Rebuilds this observable in place from the combined raw measurements,
        preserving the original bin size, resampling method, bootstrap
        replica count and seed. Previously excluded trailing measurements
        may complete a bin. Requires unchanged primary raw data.
        '''
        increased_data = self._appended_raw_data(new_data)
        self.create(increased_data, **self._create_options)

    def __repr__(self):
        if self.mean is not None and self.err is not None:
            if numpy.ndim(self.mean) == 0:
                mean_flat = [numpy.asarray(self.mean).item()]
                err_flat = [numpy.asarray(self.err).item()]
            else:
                mean_flat = self.mean.flatten()
                err_flat = self.err.flatten()
            formatted = ', '.join(pretty_print(x, dx) for x, dx in zip(mean_flat, err_flat))
            return f'pyjack({formatted}, description={self.description})'
        return f'pyjack(mean={self.mean}, err={self.err}, description={self.description})'

    def _new(self, new_jack_samples):
        new_obs = observable(description=self.description, label=self.label)
        if getattr(self, 'resampling_method', 'jackknife') == 'bootstrap':
            new_obs.create_from_bootstrap_samples(new_jack_samples)
        else:
            new_obs.create_from_jack_samples(new_jack_samples)
        new_obs.primary = False
        return new_obs

    def _sample_arrays(self, other):
        """Separate sampled observables from deterministic NumPy operands."""
        if self.jack_samples is None or self.creator == 'create_from_cov':
            raise TypeError('[pyjack.observable._sample_arrays] The left operand must contain jackknife or bootstrap samples')

        a = self.jack_samples
        if isinstance(other, observable):
            shape = numpy.shape(other.mean)
            if other.creator == 'create_from_cov':
                other = other._as_samples(self.N, self.resampling_method)

            if (self.N != other.N or self.resampling_method != other.resampling_method):
                raise ValueError('[pyjack.observable._sample_arrays] Observables must have matching sample counts and resampling methods')
            b = other.jack_samples.reshape((self.N,) + shape)
        else:
            b = numpy.asarray(other)[None, ...]

        return a, b

    @staticmethod
    def _broadcast_samples(a, b):
        """Insert missing component dimensions after the sample dimension."""
        ndim = max(a.ndim, b.ndim)
        a = a.reshape((a.shape[0],) + (1,) * (ndim - a.ndim) + a.shape[1:])
        b = b.reshape((b.shape[0],) + (1,) * (ndim - b.ndim) + b.shape[1:])
        return a, b

    def _elementwise(self, other, operation, reverse=False):
        a, b = self._broadcast_samples(*self._sample_arrays(other))
        values = operation(b, a) if reverse else operation(a, b)
        return self._new(values)

    
    # Arithmetic operations
    def __add__(self, other):
        return self._elementwise(other, numpy.add)

    def __radd__(self, other): 
        return self + other

    def __sub__(self, other):
        return self._elementwise(other, numpy.subtract)

    def __rsub__(self, other): 
        return self._elementwise(other, numpy.subtract, reverse=True)

    def __mul__(self, other):
        return self._elementwise(other, numpy.multiply)

    def __rmul__(self, other): 
        return self * other

    def __truediv__(self, other):
        return self._elementwise(other, numpy.true_divide)

    def __rtruediv__(self, other): 
        return self._elementwise(other, numpy.true_divide, reverse=True)

    def __pow__(self, other):
        return self._elementwise(other, numpy.power)

    def _matmul(self, other, reverse=False):
        a, b = self._sample_arrays(other)
        if reverse:
            a, b = b, a
        
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError('[pyjack.observable._matmul] Matrix multiplication requires vector or matrix operands')

        a_vector = a.ndim == 2
        b_vector = b.ndim == 2
        if a_vector:
            a = a[..., None, :]
        if b_vector:
            b = b[..., :, None]

        a, b = self._broadcast_samples(a, b)
        values = numpy.matmul(a, b)

        if a_vector:
            values = numpy.squeeze(values, axis=-2)
        if b_vector:
            values = numpy.squeeze(values, axis=-1)

        return self._new(values)

    def __matmul__(self, other):
        return self._matmul(other)

    def __rmatmul__(self, other):
        return self._matmul(other, reverse=True)

    def __getitem__(self,key):
        if self.jack_samples is not None:
            if not isinstance(key, tuple):
                key = (key,)
            idx = numpy.arange(numpy.size(self.mean)).reshape(self.shape)[key]
            new_jack_samples = self.jack_samples.reshape(self.N, -1)[:, idx]
            new_obs = observable(description=self.description, label=self.label)
            if getattr(self, 'resampling_method', 'jackknife') == 'bootstrap':
                new_obs.create_from_bootstrap_samples(new_jack_samples)
            else:
                new_obs.create_from_jack_samples(new_jack_samples)
        else:
            idx = numpy.arange(numpy.size(self.mean)).reshape(numpy.shape(self.mean))[key].ravel()
            mean = numpy.array(self.mean)[key]
            cov = numpy.atleast_2d(self.cov)[numpy.ix_(idx, idx)]
            if numpy.ndim(mean) == 0:
                cov = float(cov[0, 0])
            new_obs = observable(description=self.description, label=self.label)
            new_obs.create_from_cov(mean,cov)

            source = self._covariance_source()
            parent_indices = getattr(self, '_cov_indices', None)
            new_obs._cov_source = source
            new_obs._cov_indices = idx if parent_indices is None else parent_indices[idx]
        new_obs.primary = False
        return new_obs
    
    def __setitem__(self, key, value):
        a, b = self._sample_arrays(value)
        samples = numpy.array(a, dtype=numpy.result_type(a.dtype, b.dtype), copy=True)

        for i in range(self.N):
            row = samples[i:i+1].reshape(self.shape)
            row[key] = b[0 if b.shape[0] == 1 else i]

        updated = self._new(samples)
        updated.creation_info = self.creation_info
        self.__dict__.update(updated.__dict__)

    
'''
# Comparison with pyobs
import numpy; from pyjack import pyjack; import pyobs
data = numpy.random.randn(100,10); obs1 = pyjack.observable(); obs1.create(data); obs11 = pyobs.observable(); obs11.create('a',data.reshape(-1),shape=(10,))
'''
