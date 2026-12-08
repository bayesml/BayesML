# Code Author
# Yuta Nakahara <y.nakahara@waseda.jp>
# Document Author
# Yuta Nakahara <y.nakahara@waseda.jp>
import warnings
import numpy as np
from scipy.special import expit
from scipy.stats import multivariate_normal as ss_multivariate_normal
import matplotlib.pyplot as plt

from .. import base
from .._exceptions import ParameterFormatError, DataFormatError, CriteriaError, ResultWarning, ParameterFormatWarning
from .. import _check

_LOG_2PI = np.log(2.0 * np.pi)


class GenModel(base.Generative):
    """The stochastic data generative model and the prior distribution.

    Parameters
    ----------
    c_degree : int
        A positive integer. The dimension of the explanatory variable.
        If you consider an intercept term, it should be included as one of the
        elements of the explanatory variable.
    w_vec : numpy ndarray, optional
        A vector of real numbers, by default ``[0.0, ..., 0.0]``.
    h_lambdas : float or numpy.ndarray, optional
        Positive real numbers, (Laplace regularization strength),
        by default ``[1.0, 1.0, ... , 1.0]``.
        If a single real number is input, it will be broadcasted.
    seed : {None, int}, optional
        A seed to initialize ``numpy.random.default_rng()``,
        by default ``None``.
    """

    def __init__(
            self,
            c_degree,
            w_vec=None,
            h_lambdas=None,
            seed=None):
        # constants
        self.c_degree = _check.pos_int(c_degree, 'c_degree', ParameterFormatError)
        self.rng = np.random.default_rng(seed)

        # params
        self.w_vec = np.zeros(self.c_degree)
        self.v_vec = np.ones(self.c_degree)

        # h_params
        self.h_lambdas = np.ones(self.c_degree)

        self.set_params(w_vec)
        self.set_h_params(h_lambdas)

    def get_constants(self):
        """Get constants of GenModel.

        Returns
        -------
        constants : dict of {str: int}
            * ``"c_degree"`` : the value of ``self.c_degree``
        """
        return {'c_degree': self.c_degree}

    def set_h_params(self, h_lambdas=None):
        """Set the hyperparameters of the prior distribution.

        Parameters
        ----------
        h_lambdas : float or numpy.ndarray, optional
            Positive real numbers, (Laplace regularization strength),
            by default ``None``.
            If a single real number is input, it will be broadcasted.
        """
        if h_lambdas is not None:
            _check.pos_floats(h_lambdas, 'h_lambdas', ParameterFormatError)
            if np.ndim(h_lambdas) > 0:
                _check.shape_consistency(
                    np.shape(h_lambdas), 'h_lambdas.shape',
                    (self.c_degree,), '(self.c_degree,)',
                    ParameterFormatError
                )
            self.h_lambdas[:] = h_lambdas
        return self

    def get_h_params(self):
        """Get the hyperparameters of the prior distribution.

        Returns
        -------
        h_params : dict of {str: numpy ndarray}
            * ``"h_lambdas"`` : The value of ``self.h_lambdas``
        """
        return {'h_lambdas': self.h_lambdas}

    def gen_params(self):
        r"""Generate parameters from the prior distribution.

        The latent scale variables :math:`v_j \sim \mathrm{Exp}(\lambda_{0,j}^2/2)`
        are generated first and set at ``self.v_vec``, and then
        :math:`w_j \sim \mathcal{N}(0, v_j)` is generated and set at
        ``self.w_vec``. Marginally, each :math:`w_j` follows the Laplace
        distribution with the scale :math:`1/\lambda_{0,j}`.
        """
        self.v_vec[:] = self.rng.exponential(
            scale=2.0 / self.h_lambdas ** 2,
        )
        self.w_vec[:] = self.rng.normal(
            loc=0.0,
            scale=np.sqrt(self.v_vec)
        )
        return self

    def set_params(self, w_vec=None):
        """Set the parameters of the stochastic data generative model.

        Parameters
        ----------
        w_vec : numpy ndarray, optional
            A vector of real numbers, by default ``None``.
        """
        if w_vec is not None:
            _check.float_vec(w_vec, 'w_vec', ParameterFormatError)
            _check.shape_consistency(
                w_vec.shape[0], 'w_vec.shape[0]',
                self.c_degree, 'self.c_degree',
                ParameterFormatError
            )
            self.w_vec[:] = w_vec
        return self

    def get_params(self):
        """Get the parameters of the stochastic data generative model.

        Returns
        -------
        params : dict of {str: numpy ndarray}
            * ``"w_vec"`` : The value of ``self.w_vec``
        """
        return {'w_vec': self.w_vec}

    def gen_sample(self, sample_size=None, x=None, constant=True):
        """Generate a sample from the stochastic data generative model.

        If ``x`` is given, it will be used for explanatory variables as it is
        (independent of the other options: ``sample_size`` and ``constant``).

        If ``x`` is not given, it will be generated from i.i.d. standard
        normal distributions. The size of the generated sample is defined by
        ``sample_size``. If ``constant`` is ``True``, the last element of the
        generated explanatory variables will be overwritten by ``1.0``.

        Parameters
        ----------
        sample_size : int, optional
            A positive integer, by default ``None``.
        x : numpy ndarray, optional
            A float array whose shape is ``(sample_size, c_degree)``,
            by default ``None``.
        constant : bool, optional
            A boolean value, by default ``True``.

        Returns
        -------
        x : numpy ndarray
            A float array whose shape is ``(sample_size, c_degree)``.
        y : numpy ndarray
            A 1-dimensional int array whose size is ``sample_size``.
            Each element is 0 or 1.
        """
        if x is not None:
            _check.float_vecs(x, 'x', DataFormatError)
            _check.shape_consistency(
                x.shape[-1], 'x.shape[-1]',
                self.c_degree, 'self.c_degree',
                DataFormatError
            )
            x = x.reshape(-1, self.c_degree)
            sample_size = x.shape[0]
        elif sample_size is not None:
            _check.pos_int(sample_size, 'sample_size', DataFormatError)
            x = self.rng.multivariate_normal(
                np.zeros(self.c_degree),
                np.eye(self.c_degree),
                size=sample_size
            )
            if constant:
                x[:, -1] = 1.0
        else:
            raise DataFormatError(
                "Either of sample_size or x must be given as an input."
            )

        prob = expit(x @ self.w_vec)
        y = (self.rng.random(sample_size) < prob).astype(int)
        return x, y

    def save_sample(self, filename, sample_size=None, x=None, constant=True):
        """Save the generated sample as NumPy ``.npz`` format.

        If ``x`` is given, it will be used for explanatory variables as it is
        (independent of the other options: ``sample_size`` and ``constant``).

        If ``x`` is not given, it will be generated from i.i.d. standard
        normal distributions. The size of the generated sample is defined by
        ``sample_size``. If ``constant`` is ``True``, the last element of the
        generated explanatory variables will be overwritten by ``1.0``.

        The generated sample is saved as a NpzFile with keywords ``"x"``
        and ``"y"``.

        Parameters
        ----------
        filename : str
            The filename to which the sample is saved.
            ``.npz`` will be appended if it is not there.
        sample_size : int, optional
            A positive integer, by default ``None``.
        x : numpy ndarray, optional
            A float array whose shape is ``(sample_size, c_degree)``,
            by default ``None``.
        constant : bool, optional
            A boolean value, by default ``True``.

        See Also
        --------
        numpy.savez_compressed
        """
        x, y = self.gen_sample(sample_size, x, constant)
        np.savez_compressed(filename, x=x, y=y)

    def visualize_model(self, sample_size=100, constant=True):
        r"""Visualize the stochastic data generative model and generated samples.

        Supported cases are ``c_degree = 2`` with ``constant = True`` and
        ``c_degree = 1`` with ``constant = False`` (the curve
        :math:`\sigma(\boldsymbol{w}^\top \boldsymbol{x})` with samples), and
        ``c_degree = 3`` with ``constant = True`` and ``c_degree = 2`` with
        ``constant = False`` (a heat map of
        :math:`\sigma(\boldsymbol{w}^\top \boldsymbol{x})` over the input plane
        with samples).

        Parameters
        ----------
        sample_size : int, optional
            A positive integer, by default ``100``.
        constant : bool, optional
            A boolean value, by default ``True``.

        Examples
        --------
        >>> import numpy as np
        >>> from bayesml import sparselogisticregression
        >>> model = sparselogisticregression.GenModel(
        ...     c_degree=2,
        ...     w_vec=np.array([3.0, 1.0])
        ... )
        >>> model.visualize_model()
        w_vec:
        [3. 1.]

        .. image:: ./images/sparselogisticregression_example.png
        """
        if (self.c_degree == 2 and constant) or (self.c_degree == 1 and not constant):
            print(f"w_vec:\n{self.w_vec}")
            _check.pos_int(sample_size, 'sample_size', DataFormatError)
            sample_x, sample_y = self.gen_sample(
                sample_size=sample_size, constant=constant
            )
            fig, ax = plt.subplots()

            margin = (sample_x[:, 0].max() - sample_x[:, 0].min()) * 0.1
            x = np.linspace(
                sample_x[:, 0].min() - margin,
                sample_x[:, 0].max() + margin,
                1000
            )
            if constant:
                ax.plot(
                    x, expit(x * self.w_vec[0] + self.w_vec[1]),
                    label=rf'$\sigma$({self.w_vec[0]:.2f}*x + {self.w_vec[1]:.2f})',
                    c='black'
                )
            else:
                ax.plot(
                    x, expit(x * self.w_vec[0]),
                    label=rf'$\sigma$({self.w_vec[0]:.2f}*x)',
                    c='black'
                )

            negative = (sample_y == 0)
            positive = (sample_y == 1)
            ax.scatter(sample_x[negative, 0], sample_y[negative], c='blue')
            ax.scatter(sample_x[positive, 0], sample_y[positive], c='red')

            ax.set_ylim([-0.1, 1.1])
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.legend()
            plt.show()
        elif (self.c_degree == 3 and constant) or (self.c_degree == 2 and not constant):
            print(f"w_vec:\n{self.w_vec}")
            _check.pos_int(sample_size, 'sample_size', DataFormatError)
            sample_x, sample_y = self.gen_sample(
                sample_size=sample_size, constant=constant
            )
            fig, ax = plt.subplots()

            margin0 = (sample_x[:, 0].max() - sample_x[:, 0].min()) * 0.1
            margin1 = (sample_x[:, 1].max() - sample_x[:, 1].min()) * 0.1
            x0 = np.linspace(
                sample_x[:, 0].min() - margin0,
                sample_x[:, 0].max() + margin0,
                300
            )
            x1 = np.linspace(
                sample_x[:, 1].min() - margin1,
                sample_x[:, 1].max() + margin1,
                300
            )
            xx0, xx1 = np.meshgrid(x0, x1)
            grid = np.empty((300, 300, self.c_degree))
            grid[:, :, 0] = xx0
            grid[:, :, 1] = xx1
            if constant:
                grid[:, :, 2] = 1.0
            ax.imshow(
                expit(grid @ self.w_vec),
                extent=[xx0.min(), xx0.max(), xx1.min(), xx1.max()],
                origin='lower',
                cmap='bwr',
                alpha=0.5,
                vmin=0,
                vmax=1,
                aspect='auto',
            )

            negative = (sample_y == 0)
            positive = (sample_y == 1)
            ax.scatter(sample_x[negative, 0], sample_x[negative, 1], color='blue', label='y=0')
            ax.scatter(sample_x[positive, 0], sample_x[positive, 1], color='red', label='y=1')

            ax.set_xlabel("x[0]")
            ax.set_ylabel("x[1]")
            ax.legend()
            plt.show()
        else:
            raise ParameterFormatError(
                "This function supports only the following cases: "
                "c_degree = 2 and constant = True; "
                "c_degree = 1 and constant = False; "
                "c_degree = 3 and constant = True; "
                "c_degree = 2 and constant = False."
            )


class LearnModel(base.Posterior, base.PredictiveMixin):
    r"""The posterior distribution and the predictive distribution.

    The posterior distribution is approximated by the variational Bayesian
    method with the Jaakkola--Jordan local variational bound of the logistic
    likelihood. The approximate posterior distribution is
    :math:`q(\boldsymbol{w}) \prod_j q(v_j)`, where
    :math:`q(\boldsymbol{w}) = \mathcal{N}(\boldsymbol{\mu}_n, \boldsymbol{\Lambda}_n^{-1})`
    and :math:`q(v_j) = \mathrm{GIG}(1/2, a_{n,j}, b_{n,j})`.

    Parameters
    ----------
    c_degree : int
        A positive integer. The dimension of the explanatory variable.
        If you consider an intercept term, it should be included as one of the
        elements of the explanatory variable.
    h0_lambdas : float or numpy.ndarray, optional
        Positive real numbers, (Laplace regularization strength),
        by default ``[1.0, 1.0, ... , 1.0]``.
        If a single real number is input, it will be broadcasted.
    seed : {None, int}, optional
        A seed to initialize ``numpy.random.default_rng()`` used for VB
        random restarts, by default ``None``.

    Attributes
    ----------
    hn_mu_vec : numpy ndarray
        A vector of real numbers.
    hn_lambda_mat : numpy ndarray
        A positive definite matrix.
    hn_as : numpy ndarray
        A vector of positive real numbers (:math:`= \lambda_0^2`).
    hn_bs : numpy ndarray
        A vector of positive real numbers.
    xis : numpy ndarray
        Non-negative real numbers. The local variational parameters
        for the training samples given at the last call of ``update_posterior``.
        Those for the earlier samples are frozen and kept only through
        the accumulated statistics when ``warm_start=True``.
    p_mus : numpy ndarray
        Real numbers.
    p_sigmas_sq : numpy ndarray
        Non-negative real numbers.
    vl : float
        The variational lower bound.
    """

    def __init__(
            self,
            c_degree,
            h0_lambdas=None,
            seed=None):
        # constants
        self.c_degree = _check.pos_int(c_degree, 'c_degree', ParameterFormatError)
        self.rng = np.random.default_rng(seed)

        # h0_params
        self.h0_lambdas = np.ones(self.c_degree)

        # hn_params
        self.hn_mu_vec = np.zeros(self.c_degree)
        self.hn_lambda_mat = np.eye(self.c_degree)
        self.hn_as = np.ones(self.c_degree)
        self.hn_bs = np.ones(self.c_degree)

        # p_params
        self.p_mus = np.zeros(1)
        self.p_sigmas_sq = np.zeros(1)

        # local variational parameters
        self.xis = np.ones(0)
        self._xis_sq = np.ones(0)
        self._lambda_xis = np.ones(0)
        self._g_xis = np.zeros(0)

        # VB features (private)
        self._hn_lambda_mat_inv = np.eye(self.c_degree)
        self._e_ww_mat = np.eye(self.c_degree)
        self._e_v_invs = np.ones(self.c_degree)

        # statistics
        # sum_i (y_i - 1/2) x_i over all the samples learned so far
        self._y_x_vec = np.zeros(self.c_degree)
        # Contributions of the past samples, whose xis are frozen
        # (used for sequential learning with warm_start=True)
        #   sum_i 2 lambda(xi_i) x_i x_i^T
        self._lambda_xx_mat = np.zeros((self.c_degree, self.c_degree))
        #   sum_i g(xi_i)
        self._g_xis_sum = 0.0

        # ELBO and its components
        self.vl = 0.0
        self._vl_p_y = 0.0
        # combined: E[ln p(w|v)] + E[ln p(v|lam0)] + H[q(v)] after cancellations
        # (except the constant d/2 * (1 + ln 2pi), which is included in _vl_q_w)
        self._vl_p_w_v_q_v = 0.0
        self._vl_q_w = 0.0

        self.set_h0_params(h0_lambdas)

    def get_constants(self):
        """Get constants of LearnModel.

        Returns
        -------
        constants : dict of {str: int}
            * ``"c_degree"`` : the value of ``self.c_degree``
        """
        return {'c_degree': self.c_degree}

    def set_h0_params(self, h0_lambdas=None):
        """Set initial values of the hyperparameters of the prior distribution.

        Note that ``reset_hn_params()`` is called inside this method.

        Parameters
        ----------
        h0_lambdas : float or numpy.ndarray, optional
            Positive real numbers, (Laplace regularization strength),
            by default ``None``.
            If a single real number is input, it will be broadcasted.
        """
        if h0_lambdas is not None:
            _check.pos_floats(h0_lambdas, 'h0_lambdas', ParameterFormatError)
            if np.ndim(h0_lambdas) > 0:
                _check.shape_consistency(
                    np.shape(h0_lambdas), 'h0_lambdas.shape',
                    (self.c_degree,), '(self.c_degree,)',
                    ParameterFormatError
                )
            self.h0_lambdas[:] = h0_lambdas
        self.reset_hn_params()
        return self

    def get_h0_params(self):
        """Get the initial values of the hyperparameters of the prior distribution.

        Returns
        -------
        h0_params : dict of {str: numpy ndarray}
            * ``"h0_lambdas"`` : The value of ``self.h0_lambdas``
        """
        return {'h0_lambdas': self.h0_lambdas}

    def reset_hn_params(self):
        """Reset the hyperparameters of the posterior distribution to initial values.

        Usually, ``hn_params`` are reset to the output of ``self.get_h0_params()``,
        but the prior distribution and the approximate posterior distribution
        have different forms in this model. Therefore, they are set to the
        solution of the variational Bayesian updating formula with no data.

        Note that ``calc_pred_dist`` is called with a zero vector inside this method.
        """
        self.set_hn_params(
            hn_mu_vec=np.zeros(self.c_degree),
            hn_lambda_mat=np.diag(self.h0_lambdas ** 2),
            hn_as=self.h0_lambdas ** 2,
            hn_bs=1.0 / self.h0_lambdas ** 2,
        )
        return self

    def overwrite_h0_params(self):
        """Overwrite the initial values of the hyperparameters of the prior distribution by the learned values.

        Usually, ``h0_params`` are overwritten by the output of ``self.get_hn_params()``,
        but the prior distribution and the approximate posterior distribution
        have different forms in this model. Therefore, ``h0_lambdas`` are set
        to minimize KL(GIG(1/2, ``hn_as``, ``hn_bs``) || Exp(0.5 * ``h0_lambdas`` ** 2)).
        Note that the information of ``hn_mu_vec`` and ``hn_lambda_mat`` is
        not inherited.

        Note that ``reset_hn_params()`` is called inside this method.
        """
        self.set_h0_params(
            h0_lambdas=np.sqrt(
                (2.0 * self.hn_as) / (1.0 + np.sqrt(self.hn_as * self.hn_bs))
            )
        )
        return self

    def set_hn_params(
            self,
            hn_mu_vec=None,
            hn_lambda_mat=None,
            hn_as=None,
            hn_bs=None):
        """Set updated values of the hyperparameters of the posterior distribution.

        Note that ``calc_pred_dist`` is called with a zero vector inside this method.

        Parameters
        ----------
        hn_mu_vec : numpy ndarray, optional
            A vector of real numbers, by default ``None``.
        hn_lambda_mat : numpy ndarray, optional
            A positive definite matrix, by default ``None``.
        hn_as : float or numpy.ndarray, optional
            Positive real numbers, by default ``None``.
            If a single real number is input, it will be broadcasted.
            It should coincide with ``self.h0_lambdas ** 2``, because the
            variational lower bound ``vl`` is calculated under this assumption.
            Otherwise, ``ParameterFormatWarning`` is raised.
        hn_bs : float or numpy.ndarray, optional
            Positive real numbers, by default ``None``.
            If a single real number is input, it will be broadcasted.
        """
        if hn_mu_vec is not None:
            _check.float_vec(hn_mu_vec, 'hn_mu_vec', ParameterFormatError)
            _check.shape_consistency(
                hn_mu_vec.shape[0], 'hn_mu_vec.shape[0]',
                self.c_degree, 'self.c_degree',
                ParameterFormatError
            )
            self.hn_mu_vec[:] = hn_mu_vec
        if hn_lambda_mat is not None:
            _check.pos_def_sym_mat(hn_lambda_mat, 'hn_lambda_mat', ParameterFormatError)
            _check.shape_consistency(
                hn_lambda_mat.shape[0], 'hn_lambda_mat.shape[0]',
                self.c_degree, 'self.c_degree',
                ParameterFormatError
            )
            self.hn_lambda_mat[:] = hn_lambda_mat
        if hn_as is not None:
            _check.pos_floats(hn_as, 'hn_as', ParameterFormatError)
            if np.ndim(hn_as) > 0:
                _check.shape_consistency(
                    np.shape(hn_as), 'hn_as.shape',
                    (self.c_degree,), '(self.c_degree,)',
                    ParameterFormatError
                )
            self.hn_as[:] = hn_as
            if not np.allclose(self.hn_as, self.h0_lambdas ** 2):
                warnings.warn(
                    "hn_as does not coincide with h0_lambdas ** 2. "
                    "The variational lower bound vl will not be calculated correctly.",
                    ParameterFormatWarning
                )
        if hn_bs is not None:
            _check.pos_floats(hn_bs, 'hn_bs', ParameterFormatError)
            if np.ndim(hn_bs) > 0:
                _check.shape_consistency(
                    np.shape(hn_bs), 'hn_bs.shape',
                    (self.c_degree,), '(self.c_degree,)',
                    ParameterFormatError
                )
            self.hn_bs[:] = hn_bs
        self._calc_q_w_features()
        self._calc_q_v_features()
        self.calc_pred_dist(np.zeros(self.c_degree))
        return self

    def get_hn_params(self):
        """Get the hyperparameters of the posterior distribution.

        Returns
        -------
        hn_params : dict of {str: numpy ndarray}
            * ``"hn_mu_vec"`` : The value of ``self.hn_mu_vec``
            * ``"hn_lambda_mat"`` : The value of ``self.hn_lambda_mat``
            * ``"hn_as"`` : The value of ``self.hn_as``
            * ``"hn_bs"`` : The value of ``self.hn_bs``
        """
        return {
            'hn_mu_vec': self.hn_mu_vec,
            'hn_lambda_mat': self.hn_lambda_mat,
            'hn_as': self.hn_as,
            'hn_bs': self.hn_bs,
        }

    def _check_sample_x(self, x):
        _check.float_vecs(x, 'x', DataFormatError)
        if x.shape[-1] != self.c_degree:
            raise DataFormatError(f"x.shape[-1] must be c_degree:{self.c_degree}")
        return x.reshape(-1, self.c_degree)

    def _check_sample_y(self, y):
        return _check.ints_of_01(y, 'y', DataFormatError)

    def _check_sample(self, x, y):
        self._check_sample_x(x)
        self._check_sample_y(y)
        if type(y) is np.ndarray:
            if x.shape[:-1] != y.shape:
                raise DataFormatError("x.shape[:-1] and y.shape must be same.")
        elif x.shape[:-1] != ():
            raise DataFormatError("If y is a scaler, x.shape[:-1] must be the empty tuple ().")
        return x.reshape(-1, self.c_degree), np.ravel(y)

    # ------------------------------------------------------------------ #
    # VB private methods
    # ------------------------------------------------------------------ #

    def _calc_q_w_features(self):
        self._hn_lambda_mat_inv[:] = np.linalg.inv(self.hn_lambda_mat)
        # E[w w^T] = Lambda_n^{-1} + mu_n mu_n^T
        self._e_ww_mat[:] = self._hn_lambda_mat_inv + np.outer(self.hn_mu_vec, self.hn_mu_vec)

    def _calc_q_v_features(self):
        # E[v_j^{-1}] = sqrt(a_{n,j} / b_{n,j})
        self._e_v_invs[:] = np.sqrt(self.hn_as / self.hn_bs)

    def _calc_xi_features(self):
        # lambda(xi) = (sigma(xi) - 1/2) / (2 xi),  lambda(0) = 1/8
        nonzero = self.xis > 1.0e-8
        self._lambda_xis[:] = 0.125
        self._lambda_xis[nonzero] = (
            (expit(self.xis[nonzero]) - 0.5) / (2.0 * self.xis[nonzero])
        )
        # g(xi) = ln sigma(xi) - xi / 2 + lambda(xi) xi^2
        self._g_xis[:] = (
            -np.logaddexp(0.0, -self.xis)
            - 0.5 * self.xis
            + self._lambda_xis * self._xis_sq
        )

    def _init_xi(self, sample_size):
        self.xis = np.ones(sample_size)
        self._xis_sq = np.ones(sample_size)
        self._lambda_xis = np.empty(sample_size)
        self._g_xis = np.empty(sample_size)
        self._calc_xi_features()

    def _init_xi_warm(self, x):
        # xi_i^2 = x_i^T E[w w^T] x_i under the current q(w)
        sample_size = x.shape[0]
        self.xis = np.empty(sample_size)
        self._xis_sq = np.empty(sample_size)
        self._lambda_xis = np.empty(sample_size)
        self._g_xis = np.empty(sample_size)
        self._update_xi(x)

    def _accumulate_xi_stats(self, x):
        # Freeze xis of the current samples and fold their contributions
        # into the statistics of the past samples
        self._lambda_xx_mat += 2.0 * (self._lambda_xis * x.T) @ x
        self._g_xis_sum += self._g_xis.sum()

    def _init_q_v_gaussian_prior(self):
        # E[v_j^{-1}] = lambda_{0,j}^2, i.e., the VB solution with no data
        # (the same state as reset_hn_params()). Then, the first update of q(w)
        # uses the Gaussian prior with precision lambda_{0,j}^2.
        self.hn_bs[:] = 1.0 / self.h0_lambdas ** 2
        self._calc_q_v_features()

    def _init_q_v_exponential_rv(self):
        # Randomize b_{n,j} to explore different local optima
        self.hn_bs[:] = self.rng.exponential(scale=1.0, size=self.c_degree)
        self._calc_q_v_features()

    def _init_q_v_manual(self, initial_bs):
        # initial_bs is validated in update_posterior before any state change
        self.hn_bs[:] = initial_bs
        self._calc_q_v_features()

    def _update_q_w(self, x):
        self.hn_lambda_mat[:] = (
            self._lambda_xx_mat
            + 2.0 * (self._lambda_xis * x.T) @ x
            + np.diag(self._e_v_invs)
        )
        self.hn_mu_vec[:] = np.linalg.solve(self.hn_lambda_mat, self._y_x_vec)
        self._calc_q_w_features()

    def _update_q_v(self):
        # a_{n,j} = lambda_{0,j}^2 (constant)
        # b_{n,j} = mu_{n,j}^2 + (Lambda_n^{-1})_{jj}
        self.hn_as[:] = self.h0_lambdas ** 2
        self.hn_bs[:] = np.diag(self._e_ww_mat)
        self._calc_q_v_features()

    def _update_xi(self, x):
        # xi_i^2 = x_i^T (Lambda_n^{-1} + mu_n mu_n^T) x_i
        self._xis_sq[:] = np.einsum('ij,jk,ik->i', x, self._e_ww_mat, x)
        self.xis[:] = np.sqrt(self._xis_sq)
        self._calc_xi_features()

    def _calc_vl(self, x):
        # E[ln p(y | X, w)] lower-bounded by the local variational bound.
        # The past samples (frozen xis) contribute through
        #   sum_i lambda(xi_i) x_i^T E[w w^T] x_i = (1/2) tr(E[w w^T] _lambda_xx_mat)
        # Note: this must be called before _accumulate_xi_stats(x),
        # otherwise the contributions of x are counted twice.
        self._vl_p_y = (
            self.hn_mu_vec @ self._y_x_vec
            - 0.5 * np.sum(self._e_ww_mat * self._lambda_xx_mat)
            - self._lambda_xis @ np.einsum('ij,jk,ik->i', x, self._e_ww_mat, x)
            + self._g_xis_sum
            + self._g_xis.sum()
        )

        # Combined: E[ln p(w|v)] + E[ln p(v|lam0)] + H[q(v)]
        # E[ln v_j] terms cancel (valid when a_{n,j} = lambda_{0,j}^2).
        #   sum_j [ ln(lam0/2) - (1/2) E[v_j^{-1}] (mu_j^2 + S_jj + b_{n,j}) ]
        self._vl_p_w_v_q_v = (
            np.sum(np.log(0.5 * self.h0_lambdas))
            - 0.5 * np.sum(
                self._e_v_invs * (np.diag(self._e_ww_mat) + self.hn_bs)
            )
        )

        # H[q(w)] - (d/2) ln(2 pi) + (d/2)(1 + ln(2 pi)) - (d/2)
        # = (d/2)(1 + ln(2 pi)) - (1/2) ln|Lambda_n|
        self._vl_q_w = (
            0.5 * self.c_degree * (1.0 + _LOG_2PI)
            - 0.5 * np.linalg.slogdet(self.hn_lambda_mat)[1]
        )

        self.vl = (self._vl_p_y
                   + self._vl_p_w_v_q_v
                   + self._vl_q_w)

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def update_posterior(
            self,
            x,
            y,
            max_itr=1000,
            num_init=10,
            tolerance=1.0e-8,
            init_type='gaussian_prior',
            initial_bs=None,
            warm_start=False):
        """Update the hyperparameters of the posterior distribution using training data.

        Parameters
        ----------
        x : numpy ndarray
            A float array whose shape is ``(sample_size, c_degree)``.
            If you want to use a constant term, it should be included in ``x``.
        y : numpy ndarray
            A 1-dimensional int array whose size is ``sample_size``.
            Each element must be 0 or 1.
        max_itr : int, optional
            Maximum number of VB iterations per initialization, by default ``1000``.
        num_init : int, optional
            Number of random restarts, by default ``10``.
            If ``init_type`` is ``'gaussian_prior'`` or ``'manual'`` or ``warm_start`` is ``True``,
            this argument is ignored.
        tolerance : float, optional
            Convergence threshold on relative change of VL, by default ``1.0e-8``.
        init_type : str, optional
            Initialization method for the variational Bayesian method, by default ``'gaussian_prior'``.
            If ``warm_start`` is ``True``, this argument is ignored.
            The local variational parameters ``xis`` are initialized to 1.0
            in all cases. This function supports the following values:

            * ``'gaussian_prior'`` : At the first iteration, the Laplace prior is replaced by a Gaussian prior with precision ``h0_lambdas ** 2``. The Laplace prior is used from the second iteration.
            * ``'exponential_rv'`` : Randomly initialize ``hn_bs`` from an exponential distribution with scale 1.0.
            * ``'manual'`` : Manually set initial values of ``hn_bs``. In this case, the argument ``initial_bs`` must be given.
        initial_bs : numpy ndarray, optional
            A vector of positive real numbers, by default ``None``.
            If ``init_type`` is ``'manual'``, this argument must be given.
        warm_start : bool, optional
            If ``True``, the posterior is updated sequentially, by default ``False``.
            The statistics of the past samples are kept with their local
            variational parameters ``xis`` frozen (the sequential update of
            Jaakkola and Jordan), and the variational Bayesian method starts
            from the current posterior. ``xis`` of the new samples are
            initialized by the current posterior. If ``False``, the statistics
            of the past samples are discarded.
        """
        if init_type not in ('gaussian_prior', 'exponential_rv', 'manual'):
            raise ParameterFormatError(
                "Unsupported init_type! "
                "This function supports 'gaussian_prior', 'exponential_rv', and 'manual'."
            )
        if init_type == 'manual':
            if initial_bs is None:
                raise ParameterFormatError(
                    "initial_bs must be given when init_type is 'manual'."
                )
            _check.pos_floats(initial_bs, 'initial_bs', ParameterFormatError)
            if np.ndim(initial_bs) > 0:
                _check.shape_consistency(
                    np.shape(initial_bs), 'initial_bs.shape',
                    (self.c_degree,), '(self.c_degree,)',
                    ParameterFormatError
                )
        x, y = self._check_sample(x, y)
        if not warm_start:
            self._y_x_vec[:] = 0.0
            self._lambda_xx_mat[:] = 0.0
            self._g_xis_sum = 0.0
        self._y_x_vec += (y - 0.5) @ x

        tmp_vl = 0.0
        tmp_mu_vec = np.zeros(self.c_degree)
        tmp_lambda_mat = np.eye(self.c_degree)
        tmp_as = self.h0_lambdas ** 2
        tmp_bs = np.ones(self.c_degree)
        tmp_xis = np.ones(x.shape[0])

        convergence_flag = True
        for i in range(num_init):
            if warm_start:
                self._init_xi_warm(x)
            else:
                self.reset_hn_params()
                self._init_xi(x.shape[0])
                if init_type == 'gaussian_prior':
                    self._init_q_v_gaussian_prior()
                elif init_type == 'exponential_rv':
                    self._init_q_v_exponential_rv()
                else:
                    self._init_q_v_manual(initial_bs)
            self._calc_vl(x)
            print(f'\r{i}. VL: {self.vl}', end='')
            for t in range(max_itr):
                vl_before = self.vl
                self._update_q_w(x)
                self._update_q_v()
                self._update_xi(x)
                self._calc_vl(x)
                print(f'\r{i}. VL: {self.vl} t={t} ', end='')
                if np.abs((self.vl - vl_before) / (np.abs(vl_before) + 1.0e-300)) < tolerance:
                    convergence_flag = False
                    print('(converged)', end='')
                    break
            if i == 0 or self.vl > tmp_vl:
                print('*')
                tmp_vl = self.vl
                tmp_mu_vec[:] = self.hn_mu_vec
                tmp_lambda_mat[:] = self.hn_lambda_mat
                tmp_as[:] = self.hn_as
                tmp_bs[:] = self.hn_bs
                tmp_xis[:] = self.xis
            else:
                print('')

            if warm_start or init_type in ('gaussian_prior', 'manual'):
                break

        if convergence_flag:
            warnings.warn("Algorithm has not converged even once.", ResultWarning)

        self.hn_mu_vec[:] = tmp_mu_vec
        self.hn_lambda_mat[:] = tmp_lambda_mat
        self.hn_as[:] = tmp_as
        self.hn_bs[:] = tmp_bs
        self.xis[:] = tmp_xis
        self._xis_sq[:] = tmp_xis ** 2
        self._calc_q_w_features()
        self._calc_q_v_features()
        self._calc_xi_features()
        self._calc_vl(x)
        self._accumulate_xi_stats(x)
        return self

    def estimate_params(self, loss="squared", dict_out=False):
        """Estimate the parameter of the stochastic data generative model under the given criterion.

        Parameters
        ----------
        loss : str, optional
            Loss function underlying the Bayes risk function, by default ``"squared"``.
            This function supports ``"squared"``, ``"0-1"``, ``"abs"``, and ``"KL"``.
        dict_out : bool, optional
            If ``True``, output will be a dict, by default ``False``.

        Returns
        -------
        estimates : numpy ndarray, rv_frozen, or dict of {str: numpy ndarray or rv_frozen}
            * ``w_vec`` : the estimate for w_vec

            The estimated value under the given loss function.
            If the loss function is ``"KL"``, the approximate posterior
            distribution itself will be returned as rv_frozen object of scipy.stats.

        See Also
        --------
        scipy.stats.rv_continuous
        """
        if loss in ("squared", "0-1", "abs"):
            w_vec_hat = self.hn_mu_vec
        elif loss == "KL":
            w_vec_hat = ss_multivariate_normal(
                mean=self.hn_mu_vec,
                cov=self._hn_lambda_mat_inv
            )
        else:
            raise CriteriaError(
                "Unsupported loss function! "
                "This function supports \"squared\", \"0-1\", \"abs\", and \"KL\"."
            )
        if dict_out:
            return {'w_vec': w_vec_hat}
        return w_vec_hat

    def visualize_posterior(self):
        """Visualize the posterior distribution for the parameter.

        Examples
        --------
        >>> import numpy as np
        >>> from bayesml import sparselogisticregression
        >>> gen_model = sparselogisticregression.GenModel(
        ...     c_degree=2,
        ...     w_vec=np.array([3.0, 1.0]),
        ...     seed=0
        ... )
        >>> x, y = gen_model.gen_sample(sample_size=200)
        >>> learn_model = sparselogisticregression.LearnModel(c_degree=2)
        >>> learn_model.update_posterior(x, y)
        >>> learn_model.visualize_posterior()

        .. image:: ./images/sparselogisticregression_posterior.png
        """
        print("hn_mu_vec:")
        print(f"{self.hn_mu_vec}")
        print("hn_lambda_mat:")
        print(f"{self.hn_lambda_mat}")
        w_vec_pdf = self.estimate_params(loss="KL")
        hn_lambda_inv = self._hn_lambda_mat_inv
        if self.c_degree == 1:
            fig, ax = plt.subplots()
            x = np.linspace(
                self.hn_mu_vec[0] - 4.0 * np.sqrt(hn_lambda_inv[0, 0]),
                self.hn_mu_vec[0] + 4.0 * np.sqrt(hn_lambda_inv[0, 0]),
                100
            )
            ax.plot(x, w_vec_pdf.pdf(x))
            ax.set_xlabel("w_vec")
            ax.set_ylabel("Density")
            plt.show()
        elif self.c_degree == 2:
            fig, ax = plt.subplots()
            x = np.linspace(
                self.hn_mu_vec[0] - 3.0 * np.sqrt(hn_lambda_inv[0, 0]),
                self.hn_mu_vec[0] + 3.0 * np.sqrt(hn_lambda_inv[0, 0]),
                100
            )
            y = np.linspace(
                self.hn_mu_vec[1] - 3.0 * np.sqrt(hn_lambda_inv[1, 1]),
                self.hn_mu_vec[1] + 3.0 * np.sqrt(hn_lambda_inv[1, 1]),
                100
            )
            xx, yy = np.meshgrid(x, y)
            grid = np.stack([xx, yy], axis=-1)
            ax.contourf(xx, yy, w_vec_pdf.pdf(grid))
            ax.plot(self.hn_mu_vec[0], self.hn_mu_vec[1], marker="x", color="red")
            ax.set_xlabel("w_vec[0]")
            ax.set_ylabel("w_vec[1]")
            plt.show()
        else:
            raise ParameterFormatError(
                "visualize_posterior supports only c_degree = 1 or 2."
            )

    def get_p_params(self):
        """Get the parameters of the predictive distribution.

        Returns
        -------
        p_params : dict of {str: numpy ndarray}
            * ``"p_mus"`` : The value of ``self.p_mus``
            * ``"p_sigmas_sq"`` : The value of ``self.p_sigmas_sq``
        """
        return {'p_mus': self.p_mus, 'p_sigmas_sq': self.p_sigmas_sq}

    def calc_pred_dist(self, x):
        """Calculate the parameters of the predictive distribution.

        Parameters
        ----------
        x : numpy ndarray
            A float array. The size along the last dimension must coincide with ``c_degree``.
            If you want to use a constant term, it should be included in ``x``.
        """
        x = self._check_sample_x(x)
        self.p_mus = x @ self.hn_mu_vec
        self.p_sigmas_sq = np.einsum('ij,jk,ik->i', x, self._hn_lambda_mat_inv, x)
        return self

    def make_prediction(self, loss="0-1"):
        """Predict a new data point under the given criterion.

        Parameters
        ----------
        loss : str, optional
            Loss function underlying the Bayes risk function, by default ``"0-1"``.
            This function supports ``"squared"``, ``"0-1"``, ``"abs"``, and ``"KL"``.

        Returns
        -------
        predicted_values : numpy ndarray
            The predicted values under the given loss function.
            The size of the predicted values is the same as the sample size of
            ``x`` when you called ``calc_pred_dist(x)``.

            * ``"squared"`` : the predictive probabilities of ``y = 1``.
            * ``"0-1"``, ``"abs"`` : the predicted labels (0 or 1).
            * ``"KL"`` : the predictive distributions as an array whose shape
              is ``(sample_size, 2)``, where the columns are the probabilities
              of ``y = 0`` and ``y = 1``.
        """
        probs = expit(
            self.p_mus / np.sqrt(1.0 + np.pi * self.p_sigmas_sq / 8.0)
        )
        if loss == "squared":
            return probs
        elif loss in ("0-1", "abs"):
            return (probs > 0.5).astype(int)
        elif loss == "KL":
            pred_dists = np.empty((probs.shape[0], 2))
            pred_dists[:, 0] = 1.0 - probs
            pred_dists[:, 1] = probs
            return pred_dists
        else:
            raise CriteriaError(
                "Unsupported loss function! "
                "This function supports \"squared\", \"0-1\", \"abs\", and \"KL\"."
            )

    def pred_and_update(
            self,
            x,
            y,
            loss="0-1",
            max_itr=1000,
            tolerance=1.0e-8):
        """Predict a new data point and update the posterior sequentially.

        Note that ``update_posterior`` is called with ``warm_start=True`` inside this method.

        Parameters
        ----------
        x : numpy ndarray
            A float array whose shape is ``(sample_size, c_degree)``.
            If you want to use a constant term, it should be included in ``x``.
        y : numpy ndarray
            A 1-dimensional int array whose size is ``sample_size``.
            Each element must be 0 or 1.
        loss : str, optional
            Loss function underlying the Bayes risk function, by default ``"0-1"``.
            This function supports ``"squared"``, ``"0-1"``, ``"abs"``, and ``"KL"``.
        max_itr : int, optional
            Maximum number of VB iterations, by default ``1000``.
        tolerance : float, optional
            Convergence threshold on relative change of VL, by default ``1.0e-8``.

        Returns
        -------
        predicted_values : numpy ndarray
            The predicted values under the given loss function.
        """
        self.calc_pred_dist(x)
        prediction = self.make_prediction(loss=loss)
        self.update_posterior(
            x,
            y,
            max_itr=max_itr,
            tolerance=tolerance,
            warm_start=True,
        )
        return prediction

    def fit(
            self,
            x,
            y,
            max_itr=1000,
            num_init=10,
            tolerance=1.0e-8,
            init_type='gaussian_prior',
            initial_bs=None):
        """Fit the model to the data.

        This function is a wrapper of the following functions:

        >>> self.reset_hn_params()
        >>> self.update_posterior(x, y, max_itr, num_init, tolerance, init_type, initial_bs)
        >>> return self

        Parameters
        ----------
        x : numpy ndarray
            A float array whose shape is ``(sample_size, c_degree)``.
            If you want to use a constant term, it should be included in ``x``.
        y : numpy ndarray
            A 1-dimensional int array whose size is ``sample_size``.
            Each element must be 0 or 1.
        max_itr : int, optional
            Maximum number of VB iterations per initialization, by default ``1000``.
        num_init : int, optional
            Number of random restarts, by default ``10``.
            If ``init_type`` is ``'gaussian_prior'`` or ``'manual'``, this argument is ignored.
        tolerance : float, optional
            Convergence threshold on relative change of VL, by default ``1.0e-8``.
        init_type : str, optional
            Initialization method, by default ``'gaussian_prior'``.
            See ``update_posterior`` for details.
        initial_bs : numpy ndarray, optional
            A vector of positive real numbers, by default ``None``.

        Returns
        -------
        self : LearnModel
            The fitted model.
        """
        self.reset_hn_params()
        self.update_posterior(x, y, max_itr, num_init, tolerance, init_type, initial_bs)
        return self

    def predict(self, x):
        """Predict the data.

        This function is a wrapper of the following functions:

        >>> self.calc_pred_dist(x)
        >>> return self.make_prediction(loss="0-1")

        Parameters
        ----------
        x : numpy ndarray
            A float array. The size along the last dimension must coincide with ``c_degree``.
            If you want to use a constant term, it should be included in ``x``.

        Returns
        -------
        predicted_values : numpy ndarray
            The predicted labels (0 or 1) under the 0-1 loss function.
            The size of the predicted values is the same as the sample size of ``x``.
        """
        self.calc_pred_dist(x)
        return self.make_prediction(loss="0-1")

    def predict_proba(self, x):
        """Predict the probabilities of the labels.

        This function is a wrapper of the following functions:

        >>> self.calc_pred_dist(x)
        >>> return self.make_prediction(loss="KL")

        Parameters
        ----------
        x : numpy ndarray
            A float array. The size along the last dimension must coincide with ``c_degree``.
            If you want to use a constant term, it should be included in ``x``.

        Returns
        -------
        predicted_probs : numpy ndarray
            An array whose shape is ``(sample_size, 2)``, where the columns are
            the predictive probabilities of ``y = 0`` and ``y = 1``.
        """
        self.calc_pred_dist(x)
        return self.make_prediction(loss="KL")
