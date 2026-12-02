# Code Author
# Yuta Nakahara <y.nakahara@waseda.jp>
# Document Author
# Yuta Nakahara <y.nakahara@waseda.jp>
import numpy as np
from scipy.special import expit
import matplotlib.pyplot as plt

from .. import base
from .._exceptions import ParameterFormatError, DataFormatError, CriteriaError, ResultWarning, ParameterFormatWarning
from .. import _check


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
