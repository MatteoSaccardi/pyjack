import numpy
import matplotlib.pyplot as plt
# import scipy
# import pyobs
from .pyjack import observable
import sympy
from typing import Union

from .utils import plt_errorbar_fill_color

def _as_real_array(values, name):
    try:
        values = numpy.asarray(values)
        if numpy.iscomplexobj(values):
            raise ValueError
        values = numpy.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'[pyjack.jackfit] {name} must contain real numbers.') from error
    if not numpy.all(numpy.isfinite(values)):
        raise ValueError(f'[pyjack.jackfit] {name} must contain only finite values.')
    return values


def _validate_psd_matrix(values, name, size):
    values = _as_real_array(values, name)
    if values.shape != (size, size):
        raise ValueError(f'[pyjack.jackfit] {name} must have shape ({size}, {size}).')

    diagonal = numpy.diag(values)
    if numpy.any(diagonal < 0):
        raise ValueError(f'[pyjack.jackfit] {name} must be positive semidefinite.')

    zero = diagonal == 0
    if numpy.any(values[zero, :] != 0) or numpy.any(values[:, zero] != 0):
        raise ValueError(f'[pyjack.jackfit] {name} has a zero diagonal with nonzero off-diagonal entries.')

    scale = numpy.sqrt(numpy.where(zero, 1.0, diagonal))
    normalized = values / scale[:, None] / scale[None, :]
    tolerance = size * numpy.finfo(float).eps * max(1.0, numpy.max(numpy.abs(normalized)))

    if numpy.max(numpy.abs(normalized - normalized.T)) > tolerance:
        raise ValueError(f'[pyjack.jackfit] {name} must be symmetric.')

    eigenvalues = numpy.linalg.eigvalsh((normalized + normalized.T) / 2)
    if eigenvalues[0] < -tolerance * max(1.0, numpy.max(numpy.abs(eigenvalues))):
        raise ValueError(f'[pyjack.jackfit] {name} must be positive semidefinite.')

    return (values + values.T) / 2

def svd_sqrt(A):
    U,S,V = numpy.linalg.svd(A)
    return (V.conj().T * numpy.sqrt(S)) @ U.conj().T

def svd_inv(A):
    A = numpy.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.size == 0 or not numpy.all(numpy.isfinite(A)):
        raise ValueError('[pyjack.jackfit.svd_inv] Expected a finite, nonempty square matrix.')
    U,S,V = numpy.linalg.svd(A)
    if S[-1] <= S[0] * max(A.shape) * numpy.finfo(S.dtype).eps:
        print('[pyjack.jackfit.svd_inv] Matrix is numerically singular; an ordinary inverse is not defined reliably.')
    with numpy.errstate(divide='ignore', over='ignore', invalid='ignore'):
        inverse = (V.conj().T * (1.0 / S)) @ U.conj().T
    if not numpy.all(numpy.isfinite(inverse)):
        raise ValueError('[pyjack.jackfit.svd_inv] Cannot represent a finite ordinary inverse.')
    return inverse

class LevenbergMarquardt:
    '''
    Levenberg-Marquardt algorithm for non-linear least-squares minimization
    '''
    def __init__(self, x: numpy.ndarray, y: numpy.ndarray, model: callable, jacobian: callable, W2: numpy.ndarray, initial_guess: numpy.ndarray, max_iter: int = 1000, tol: float = 1e-8):
        '''
        Initialize and perform Levenberg-Marquardt minimization

        Parameters:
        - x: Independent variable values.
        - y: Observed dependent variable values.
        - model: Function representing the model to fit.
        - jacobian: Function computing the Jacobian matrix.
        - W2: Weighting matrix (e.g. inverse of covariance matrix or its diagonal).
        - initial_guess: Initial parameter estimates.
        - max_iter: Maximum number of iterations (default: 1000).
        - tol: Dimensionless tolerance on the absolute cosines between the
            weighted residual and weighted Jacobian columns (default: 1e-8).
            Residuals at estimated floating point precision also count as convergence.
        '''
        self.success: bool = 0
        self.message: str = ''
        self.x: Union[numpy.ndarray, None] = None
        self.initial_guess: numpy.ndarray = _as_real_array(initial_guess, 'initial_guess')
        self.minimize(x, y, model, jacobian, W2, initial_guess, max_iter, tol)

    def minimize(self, x: numpy.ndarray, y: numpy.ndarray, model: callable, jacobian: callable, W2: numpy.ndarray, 
                 initial_guess: numpy.ndarray, max_iter: int = 1000, tol: float = 1e-8):
        if isinstance(max_iter, (bool, numpy.bool_)) or not isinstance(max_iter, (int, numpy.integer)) or max_iter < 1:
            raise ValueError(f'[pyjack.jackfit.LevenbergMarquardt.minimize] max_iter must be an integer >= 1.')
        tol = _as_real_array(tol, 'tol')
        if tol.ndim != 0 or tol <= 0:
            raise ValueError('[pyjack.jackfit.LevenbergMarquardt.minimize] tol must be a finite positive real number.')
        
        message = f'[pyjack.jackfit.LevenbergMarquardt.minimize] Maximum number of iterations reached, namely {max_iter}, with tolerance {tol}. Exiting without convergence'
        success = 0
        params = _as_real_array(initial_guess, 'initial_guess').copy()
        lambda_ = 1e-3 # Initial damping factor
        eps = numpy.finfo(float).eps
        for i in range(max_iter):
            prediction = numpy.broadcast_to(_as_real_array(model(x, *params), 'model values'), y.shape)
            residuals = y - prediction
            J = _as_real_array(jacobian(x, *params), 'Jacobian').T
            if J.shape != (len(y), len(params)):
                raise ValueError(f'[pyjack.jackfit.LevenbergMarquardt.minimize] Jacobian has an incompatible shape.')
            H = J.T @ W2 @ J
            b = J.T @ W2 @ residuals
            chi2_current = float(residuals @ W2 @ residuals)
            if not numpy.all(numpy.isfinite(H)) or not numpy.all(numpy.isfinite(b)) or not numpy.isfinite(chi2_current):
                raise ValueError('[pyjack.jackfit.LevenbergMarquardt.minimize] Nonfinite weighted residuals or normal equations.')

            scale = numpy.sqrt(numpy.maximum(numpy.diag(H), 0.0))
            scale = numpy.where(scale > 0, scale, 1.0)
            roundoff = eps * (numpy.abs(y) + numpy.abs(prediction) + numpy.abs(J) @ numpy.abs(params))
            if chi2_current <= 0 or numpy.all(numpy.abs(residuals) <= roundoff):
                success = True
            elif numpy.max(numpy.abs(b / scale)) <= tol * numpy.sqrt(chi2_current):
                success = True
            if success:
                message = f'[pyjack.jackfit.LevenbergMarquardt.minimize] Convergence reached after {i} iterations.'
                break

            A = H / scale[:, None] / scale[None, :] + lambda_ * numpy.eye(len(params))

            try:
                delta_p = numpy.linalg.solve(A, b/scale) / scale
            except numpy.linalg.LinAlgError:
                lambda_ *= 10
                continue

            new_params = params + delta_p
            with numpy.errstate(over='ignore', invalid='ignore', divide='ignore'):
                trial = numpy.asarray(model(x, *new_params))
                chi2_new = numpy.inf
                if not numpy.iscomplexobj(trial) and numpy.all(numpy.isfinite(trial)):
                    new_residuals = y - trial
                    chi2_new = float(new_residuals @ W2 @ new_residuals)
            
            # Check if improvement is significant
            if chi2_new < chi2_current:
                params = new_params
                lambda_ /= 10 # Reduce damping
            else:
                lambda_ *= 10 # Increase damping
            if not numpy.isfinite(lambda_):
                message = f'[pyjack.jackfit.LevenbergMarquardt.minimize] Damping overflowed without convergence.'
                break

        self.success = success
        self.message = message
        self.x = params

def chi2(params, x, y, model, W2):
    r'''
    Compute chi-squared given model function and matrix W as
        \sum_{x1,x2} [y(x1)-model(x1)] W2(x1,x2) [y(x2)-model(x2)]
    '''
    res = y - model(x, *params)
    return res.T @ W2 @ res

def chi2_residuals(params, x, y, model, W2):
    '''
    Compute chi-squared residuals for least-squares fitting:
        r(x) = sqrt(W2) * (y - model(x))
    '''
    res = y - model(x, *params)
    return svd_sqrt(W2) @ res
    
def expr_to_func(expr):
    '''
    Convert a string expression into a model function and its Jacobian matrix.
    
    Parameters:
    - expr : str
        A string representing the model function. The model should be expressed 
        in terms of parameters labeled as `params0`, `params1`, etc.
        Example: `'params0 * exp(-params1 * x)'`.
    
    Returns:
    - f_sympy : callable
        A callable model function using sympy.
    - f_numpy : callable
        A callable model function using numpy.
    - J : callable
        A callable function computing the Jacobian matrix.
    '''
    x = sympy.symbols('x')
    # Extract unique parameter symbols
    expr_sympy = sympy.sympify(expr)
    params = sorted([s for s in expr_sympy.free_symbols if 'params' in s.name], key=lambda s: s.name)
    f_sympy = sympy.lambdify((x, *params), expr_sympy, 'sympy')
    f_numpy = sympy.lambdify((x, *params), expr_sympy, 'numpy')
    # Compute Jacobian
    jacobian = [sympy.diff(expr_sympy, param) for param in params]
    J = sympy.lambdify((x, *params), jacobian, 'numpy')
    return f_sympy, f_numpy, J

def expr_to_pyobs(expr):
    '''
    Converts an expression by making it suitable for a pyobs function call:
    1. Replacing standalone elementary functions (exp, log, sin, etc.) with `pyobs.*`
       while keeping `numpy.*` or `math.*` prefixed functions unchanged.
    2. Replacing `params0`, `params1`, ... with `params[0]`, `params[1]`, ...
       after modifying function names.
    
    Parameters:
        expr (str): A mathematical expression as a string.

    Returns:
        str: The modified expression.
    '''
    function_map = {
        'exp': 'pyobs.exp',
        'log': 'pyobs.log',
        'sin': 'pyobs.sin',
        'cos': 'pyobs.cos',
        'tan': 'pyobs.tan',
        'sqrt': 'pyobs.sqrt',
        'arcsin': 'pyobs.arcsin',
        'arccos': 'pyobs.arccos',
        'arctan': 'pyobs.arctan',
        'cosh': 'pyobs.cosh',
        'sinh': 'pyobs.sinh',
        'tanh': 'pyobs.tanh',
        'arcsinh': 'pyobs.arcsinh',
        'arccosh': 'pyobs.arccosh'
    }
    result = []
    i = 0
    while i < len(expr):
        # Check if the current substring is a function name
        for func in function_map:
            if expr[i:].startswith(func): # Found a function
                # Check if it's prefixed by 'numpy.' or '.pyobs'
                prefix_start = max(0, i - 6) # Look back up to 6 characters
                prefix = expr[prefix_start:i]
                if not (prefix.endswith('numpy.') or prefix.endswith('pyobs.')):
                    result.append(function_map[func]) # Replace function
                    i += len(func) # Move index forward
                    break
        else:
            result.append(expr[i])
            i += 1 # Move forward by one character
    modified_expr = ''.join(result)
    # Step 2: Replace paramsX (e.g., params0, params1) with params[X]
    result = []
    i = 0
    while i < len(modified_expr):
        if modified_expr[i:].startswith('params'):
            j = i + 6 # Move past 'params'
            while j < len(modified_expr) and modified_expr[j].isdigit():
                j += 1 # Collect digits
            param_index = modified_expr[i+6:j] # Extract number
            result.append(f'params[{param_index}]') # Replace with params[index]
            i = j  # Move index forward
        else:
            result.append(modified_expr[i])
            i += 1 # Move forward by one character
    modified_expr = ''.join(result)
    # Return a lambda function of (x, params)
    return eval(f'lambda x, params: {modified_expr}', {'pyobs': pyobs, 'numpy': numpy})

class jackfit:
    def __init__(self, expr_model: str, W2: Union[numpy.ndarray, str], initial_guess):
        '''
        Initialize the jackfit class
        
        Parameters:
        - expr_model : str
            A string representing the model function. The model should be expressed 
            in terms of parameters labeled as `params0`, `params1`, etc.
            Example: `'params0 * exp(-params1 * x)'`.
        - W2 : str or array-like
            The weighting matrix for the chi-squared minimization. 
            -> `'diag'`: Uses the diagonal elements of the covariance matrix (uncorrelated errors).
            -> `'full'`: Uses the full covariance matrix (correlated errors).
            -> If an explicit array is provided, it is used as is; if 1d, taken as the diagonal of a 2d matrix.
        - initial_guess : list or array-like
            Initial guess for the fit parameters. The length must match the number of parameters in `expr`.
        '''
        self.expr_model = expr_model
        self.W2 = W2
        self._weight_mode = W2 if isinstance(W2, str) else None
        self.initial_guess = _as_real_array(initial_guess, 'initial_guess')
        independent_params = sorted([s for s in sympy.sympify(expr_model).free_symbols if 'params' in s.name], key=lambda s: s.name)
        if len(initial_guess) != len(independent_params):
            raise ValueError('[pyjack.jackfit.__init__] The model you use must be defined in terms of an expression containing parameters in the form of params#, e.g. params0 * exp(-params1*x), in the same number as the length of the initial_guess for fit parameters!')

        sym_model, self.model, jacobian = expr_to_func(expr_model)
        def array_jacobian(x,*params):
            x = numpy.asarray(x)
            return [numpy.broadcast_to(j, x.shape) for j in jacobian(x, *params)]

        self.jacobian = array_jacobian
        # self.pyobs_model = expr_to_pyobs(expr_model)
        self.params = None
        self.P = None
        self.chi2exp = None
        self.chi2obs = [None,None]
        self.pvalue = [None,None]
    
    def __call__(self, x: numpy.ndarray, plot=False, cov=False, log=False):
        return self.extrapolate(x,plot,cov,log)
    
    def chi2(self, params, x, y):
        r'''
        Compute chi-squared given model function and matrix W as
            \sum_{x1,x2} [y(x1)-model(x1)] W2(x1,x2) [y(x2)-model(x2)]
        '''
        res = y - self.model(x, *params)
        return res.T @ self.W2 @ res
    
    def chi2_residuals(self, params, x, y):
        '''
        Compute chi-squared residuals for least-squares fitting:
            r(x) = W (y - model(x)), W = sqrt(W2)
        '''
        res = y - self.model(x, *params)
        return self.W @ res
    
    def compute_proj(self, W2=None, J=None):
        if W2 is None:
            W2 = self.W2
            W = self.W
        else:
            W = svd_sqrt(W2)
        if J is None:
            J = self.J
        # to compute W (1-P) W, we do not need W = sqrt(W2) -> avoid it
        # W2 has shape (T,T), J has shape (Npars,T)
        H = J @ W2 @ J.T # shape (Npars,Npars) # Eq. (A.2)
        scale = numpy.sqrt(numpy.diag(H)) # to work with O(1) numbers
        if not numpy.all(numpy.isfinite(scale)) or numpy.any(scale <= 0):
            raise ValueError('[pyjack.jackfit.compute_proj] Every fitted parameter must have a nonzero weighted derivative.')

        self.constH = H[0, 0]
        self.Hinv = svd_inv(H / scale[:, None] / scale[None, :])
        self.Hinv = ((self.Hinv + self.Hinv.T) / 2) / scale[:, None] / scale[None, :] * self.constH
        # EVERY TIME THERE IS Hinv, MULTIPLY BY 1/self.constH BACK
        # e.g. by absorbing it in W or W2
        W2J = W2 @ J.T
        self.W1PW = W2 - (W2J/numpy.sqrt(self.constH)) @ self.Hinv @ (W2J.T/numpy.sqrt(self.constH))
        # compute P (just to check, as it will never be explicitly needed)
        WJ = W @ J.T / numpy.sqrt(self.constH) # shape (T,Npars)
        self.P = WJ @ self.Hinv @ WJ.T # Eq. (A.4)
        # check projector properties in Eq. (2.9)
        # i.e. P WJ = WJ, P^2 = P, tr(P) = Npars
        check = numpy.linalg.norm(self.P@WJ-WJ) / numpy.linalg.norm(WJ)
        if check > 1e-8:
            print(f'[pyjack.jackfit.compute_proj] PWJ=WJ does not hold: ||PWJ-WJ|| / ||WJ||={check}')
        check = numpy.linalg.norm(self.P@self.P-self.P) / numpy.linalg.norm(self.P)
        if check > 1e-8:
            print(f'[pyjack.jackfit.compute_proj] P^2=P does not hold: ||PP-P|| / ||P||={check}')
        if numpy.fabs(numpy.sum(numpy.diag(self.P))-WJ.shape[1]) > 1e-8:
            print(f'[pyjack.jackfit.compute_proj] tr[P] = {numpy.sum(numpy.diag(self.P))} != Npars = {WJ.shape[1]}')
        
    def compute_chi2exp(self, cov=None, W2=None, J=None):
        # Eq. (2.13)
        if cov is None:
            cov = self.cov
        if W2 is not None or J is not None or getattr(self, 'W1PW', None) is None:
            self.compute_proj(W2, J)
        W1PW = self.W1PW # W @ (numpy.eye(W.shape[0]) - self.P) @ W
        chi2exp = numpy.sum(numpy.diag(cov @ W1PW))

        # Existing independent-bin approximation (W = 0).
        obs = getattr(self, 'obs', None)
        n_bins = getattr(obs, 'n_bins', None)
        err_chi2exp = numpy.nan
        if n_bins is not None:
            err_chi2exp = numpy.sqrt(2.0 / n_bins) * chi2exp
        # err_chi2exp = numpy.sqrt( 2 * (2*self.errinfo[self.tag].W+1) / ncnfg ) * chi2exp # Eq. (3.11) # pyobs
        # err_chi2exp = numpy.sqrt( 2 * (2*0+1) / ncnfg ) * chi2exp
        return chi2exp, err_chi2exp
    
    def compute_chi2expMB(self, W2=None, J=None):
        if W2 is None:
            if (J is not None) or (J is None and self.W1PW is not None):
                self.compute_proj(W2,J)
        else:
            self.compute_proj(W2,J)
        w, v = numpy.linalg.eig(self.W1PW) #W @ (numpy.eye(W.shape[0]) - self.P) @ W
        c2exp = self.obs @ v
        # _, ce, dce = c2exp.error_core(plot=False, errinfo=self.errinfo, pfile=None) # pyobs
        ce, dce = c2exp.mean(), c2exp.error()
        return w @ ce, w @ dce
        
    def compute_cov_params(self, cov=None, W2=None, J=None):
        # cov and W have shape (T,T), J has shape (Npars,T)
        if cov is None:
            cov = self.cov
        if W2 is not None or J is not None or getattr(self, 'W1PW', None) is None:
            self.compute_proj(W2, J)
        if J is None:
            J = self.J
        if W2 is None:
            W2 = self.W2
        # Also here, for cov_params in Eq. (A.3), W = sqrt(W2) is never needed
        #WJ = W @ J.T # shape (T,Npars)
        #Wr = W / numpy.sqrt(self.constH)
        #WJ /= numpy.sqrt(self.constH)
        #cov_params = self.Hinv @ (WJ.T @ Wr @ cov @ Wr @ WJ) @ self.Hinv # Eq. (A.3)
        cov_params = self.Hinv @ J @ (W2/self.constH) @ cov @ (W2/self.constH) @ J.T @ self.Hinv
        return cov_params

    def compute_pvalue(self, chi2obs=None, cov=None, W2=None, J=None, num_samples=10000):
        r'''
        Compute, using Monte-Carlo integration, the p-value as
               Q(\chi^2_{\obs},\nu) 
               = \int \prod_{i=1}^{N_\nu} dz_i P(z_i)
               \theta( \sum_{j=1}^{N_\nu} \lambda_j(\nu) z_j^2 - \chi^2_{obs} )
        where P(z_i) = exp{-z_i^2/2} / \sqrt{2\pi}
        '''
        if chi2obs is None:
            chi2obs = self.chi2obs
        if isinstance(num_samples, (bool, numpy.bool_)) or not isinstance(num_samples, (int, numpy.integer)) or num_samples < 2:
            raise ValueError('[pyjack.jackfit.compute_pvalue] num_samples must be an integer >= 2.')
        chi2obs = _as_real_array(chi2obs, 'chi2obs')
        if chi2obs.ndim != 0:
            raise ValueError('[pyjack.jackfit.compute_pvalue] chi2obs must be a scalar.')
        if cov is None:
            cov = self.cov
        if W2 is not None or J is not None or getattr(self, 'W1PW', None) is None:
            self.compute_proj(W2, J)
        # Compute nu from Eq. (2.17)
        #W1PW = W @ (numpy.eye(W.shape[0])-self.P) @ W
        #sqrt_cov = svd_sqrt(self.cov)
        #nu = sqrt_cov @ W1PW @ sqrt_cov
        # As we only want to compute the eigenvalues of nu, it suffices to compute those of
        lambdas = numpy.linalg.eigvals(cov @ self.W1PW)
        scale = numpy.max(numpy.abs(lambdas))
        if scale == 0:
            scale = 1.0
        lambdas = scale * numpy.real_if_close(lambdas / scale)
        if numpy.iscomplexobj(lambdas):
            raise ValueError('[pyjack.jackfit.compute_pvalue] Spectrum is not real within numerical tolerance.')
        lambdas = lambdas[lambdas > 0]
        N_nu = len(lambdas)
        if N_nu == 0:
            return float(chi2obs <= 0), 0.0
        z = numpy.random.randn(num_samples,N_nu)
        # Rather than
        sum_lambda_z2 = (z**2) @ lambdas # numpy.sum(lambdas*z**2,axis=1)
        theta = sum_lambda_z2 >= chi2obs # numpy.where(sum_lambda_z2 >= chi2obs, 1, 0)
        # using <z_i^2>=1 i.e. <sum_i z_i^2>=N_nu, we rather employ
        #sum_lambda_z2_chi2obs = (z**2) @ (lambdas-chi2obs/N_nu)
        #theta = sum_lambda_z2_chi2obs >= 0 # numpy.where(sum_lambda_z2_chi2obs >= 0, 1, 0)
        p = numpy.mean(theta)
        dp = numpy.std(theta,ddof=1) / numpy.sqrt(num_samples)
        return p, dp
        
    def fit(self, x: numpy.ndarray, obs: observable, max_iter: int = 1000, tol: float = 1e-8, num_samples: int = 10000, cov = None, mean = None):
        '''
        Perform a chi-squared minimization fit using the Levenberg-Marquardt algorithm.

        Parameters:
        -----------
        x : array-like
            The independent variable values.
        obs : pyjack observable
            A `pyjack` observable containing the measured data. 
            The fit uses `obs.mean` and `obs.covariance_matrix()`, unless
            explicit `mean` and `cov` arguments are supplied.
            The current fitting interface expects a one-dimensional observable,
            i.e. `obs.mean` should be a vector aligned with `x`. For
            multidimensional observables, select or reshape the component you
            want to fit before calling `fit()`.
        max_iter : int = 1000
            Maximum number of iterations for Levenberg-Marquardt minimizer.
        tol : float = 1e-8
            Dimensionless tolerance on the absolute cosines between the
            weighted residual and weighted Jacobian columns.
            Residuals at estimated floating point precision also count as convergence.
        num_samples : int = 10000
            Number of Monte Carlo samples used to estimate the p-value.
            Must be an integer >= 2.
        cov : array-like, optional
            Covariance matrix of the fitted measurements.
            Overrides `obs.covariance_matrix()` when provided.
        mean : array-like
            If provided, takes precedence over `obs.mean`to define the average vector.
        Notes:
        ------
        - The function extracts the covariance matrix from `obs`.
        - The function converts the model expression into a numerical function and its Jacobian using `expr_to_func()`.
        - The chi-squared minimization is performed using the LevenbergMarquardt class.
        '''
        for name in ('params', 'best_params', 'cov_params', 'result', 'J', 'P', 'W1PW', 'Hinv', 'constH', 'chi2obs', 'chi2exp', 'pvalue'):
            setattr(self, name, None)

        x = _as_real_array(x, 'x')
        y = _as_real_array(obs.mean if mean is None else mean, 'mean')
        if x.ndim != 1 or y.ndim != 1 or x.size == 0 or x.shape != y.shape:
            raise ValueError('[pyjack.jackfit.fit] x and mean must be nonempty one-dimensional arrays with equal lengths.')

        self.initial_guess = _as_real_array(self.initial_guess, 'initial_guess')
        if self.initial_guess.ndim != 1 or self.initial_guess.size == 0 or self.initial_guess.size > y.size:
            raise ValueError('[pyjack.jackfit.fit] initial_guess must be a nonempty vector with no more parameters than data points.')

        cov = _validate_psd_matrix(obs.covariance_matrix() if cov is None else cov, 'cov', len(y))
        self.x, self.mean, self.cov = x, y, cov
        self.obs, self.max_iter, self.tol = obs, max_iter, tol

        mode = getattr(self, '_weight_mode', None)
        if mode in ('diag', 'full'):
            sd = numpy.sqrt(numpy.diag(cov))
            if numpy.any(sd == 0):
                raise ValueError('[pyjack.jackfit.fit] Automatic weights require strictly positive data variances.')

            if mode == 'diag':
                self.W2 = numpy.diag(1 / sd**2)
            else:
                inverse = svd_inv(cov / sd[:, None] / sd[None, :])
                self.W2 = ((inverse + inverse.T) / 2) / sd[:, None] / sd[None, :]

        elif isinstance(self.W2, str):
            raise ValueError("[pyjack.jackfit.fit] W2 must be 'diag', 'full', or an explicit vector or matrix.")

        weights = _as_real_array(self.W2, 'W2')
        if weights.ndim == 1:
            weights = numpy.diag(weights)
        self.W2 = _validate_psd_matrix(weights, 'W2', len(y))
        self.W = svd_sqrt(self.W2)
        #result = scipy.optimize.minimize(chi2, initial_guess, args=(x, y, model, W))
        #result = scipy.optimize.least_squares(chi2_residuals, initial_guess, args=(x, y, model, W),jac=lambda params, *args: numpy.array(jacobian(args[0], *params)).T, method='lm')
        result = LevenbergMarquardt(x, y, self.model, self.jacobian, self.W2, self.initial_guess, self.max_iter, self.tol)
        self.result = result
        if not result.success:
            print('[pyjack.jackfit.fit] Fit did not converge: ' + result.message)
        else:
            print('[pyjack.jackfit.fit] Fit did converge: ' + result.message)
        self.best_params = result.x
        self.J = numpy.array(self.jacobian(x, *self.best_params))
        # Compute expected chi^2, covariance matrix of parameters and p-value
        self.chi2obs = self.chi2(self.best_params,x,y)
        self.compute_proj()
        self.chi2exp = self.compute_chi2exp()
        self.cov_params = self.compute_cov_params()
        self.pvalue = self.compute_pvalue(num_samples=num_samples)
        self.params = observable(description='Best parameters of fit')
        self.params.create_from_cov(self.best_params,self.cov_params)
        print(f'[pyjack.jackfit.fit] chi2obs = {self.chi2obs}')
        print(f'[pyjack.jackfit.fit] chi2exp = {self.chi2exp[0]} +- {self.chi2exp[1]}')
        print(f'[pyjack.jackfit.fit] p-value = {self.pvalue[0]} +- {self.pvalue[1]}')
    
    def extrapolate(self, x, plot=False, cov=False, log=False):
        '''
        Extrapolate the fitted model function using the fitted parameters.
        '''
        if self.params is None:
            raise ValueError('[pyjack.jackfit.extrapolate] Fit has not been performed yet.')
        x = numpy.array(x)
        #return self.pyobs_model(x,self.params) does not correctly propagate errors on estimated parameters
        mean_extr = self.model(x, *self.best_params)
        J = numpy.array(self.jacobian(x, *self.best_params)) # new xs w.r.t those at which we computed self.J
        cov_extr = J.T @ self.cov_params @ J
        extrapolated = observable(description='Extrapolated values')
        extrapolated.create_from_cov(mean_extr, cov_extr)
        if plot:
            self.plot(x,extrapolated,log)
        if cov:
            return extrapolated, cov_extr
        else:
            return extrapolated
    
    def plot(self, x=None, extrapolated=None, log=False):
        if x is None:
            x = numpy.linspace(self.x[0],self.x[-1],100*len(self.x))
        if extrapolated is None:
            extrapolated = self.extrapolate(x, plot=False)
        plt.figure(figsize=(10,6))
        # plt.errorbar(self.x,*(self.obs.error()),color='C0',label=r'Data',fmt='.')
        plt.errorbar(self.x,self.obs.mean,self.obs.err,color='C0',label=r'Data',fmt='.')
        plt_errorbar_fill_color(x,extrapolated.mean,extrapolated.err,color='C1',label=r'Extrapolated')
        plt.legend()
        if isinstance(log,list):
            if log[0]:
                plt.xscale('log')
            if log[1]:
                plt.yscale('log')
        elif log:
            plt.yscale('log')
        plt.xlabel(r'$x$')
        plt.ylabel(r'$y(x)$')
        plt.title(r'Fit')
        plt.grid()
        plt.tight_layout()
        plt.draw()
        plt.show()

"""
def jackknife_fit(x, y_samples, model, W, initial_guess):
    '''
    Perform a jackknife resampling to compute parameter errors.
    '''
    n_samples, n_data = y_samples.shape
    
    # Perform fit on central values
    y_central = numpy.mean(y_samples, axis=0)
    best_params, _ = fit_chi2(x, y_central, model, W, initial_guess)
    # Fit for each jackknife sample
    jackknife_params = numpy.zeros((n_samples, len(best_params)))
    for i in range(n_samples):
        y_jackknife = (numpy.sum(y_samples, axis=0) - y_samples[i]) / (n_samples - 1)
        jackknife_params[i], _, _ = fit_chi2(x, y_jackknife, model, inv_cov, initial_guess)
    # Compute jackknife errors
    param_errors = numpy.sqrt((n_samples - 1) * numpy.mean((jackknife_params - best_params) ** 2, axis=0))
    return best_params, param_errors
"""
