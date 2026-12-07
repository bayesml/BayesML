# Document Author
# Yuta Nakahara <y.nakahara@waseda.jp>
r"""
This module provides the sparse logistic regression model with the Laplace prior distribution (represented as a Gaussian scale mixture).

.. image:: ./images/sparselogisticregression_example.png

Stochastic Data Generative Model
--------------------------------

The stochastic data generative model is as follows:

* :math:`d \in \mathbb{N}`: a dimension of explanatory variables
* :math:`\boldsymbol{x} \in \mathbb{R}^d`: an explanatory variable. If you consider an intercept term, it should be included as one of the elements of :math:`\boldsymbol{x}`.
* :math:`y \in \{0, 1\}`: an objective variable
* :math:`\boldsymbol{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d`: a regression coefficient vector (parameter)

.. math::
    p(y | \boldsymbol{x}, \boldsymbol{w})
    = \sigma(\boldsymbol{w}^\top \boldsymbol{x})^y
    \left\{1 - \sigma(\boldsymbol{w}^\top \boldsymbol{x})\right\}^{1-y},

where :math:`\sigma(\cdot)` is the sigmoid function:

.. math::
    \sigma(a) = \frac{1}{1 + \exp(-a)}.

.. math::
    \mathbb{E}[y | \boldsymbol{x}, \boldsymbol{w}] &= \sigma(\boldsymbol{w}^\top \boldsymbol{x}), \\
    \mathbb{V}[y | \boldsymbol{x}, \boldsymbol{w}] &= \sigma(\boldsymbol{w}^\top \boldsymbol{x})\left\{1 - \sigma(\boldsymbol{w}^\top \boldsymbol{x})\right\}.

Prior Distribution
------------------

The prior distribution is as follows:

* :math:`\boldsymbol{v} = (v_1, \ldots, v_d)^\top \in \mathbb{R}_{>0}^d`: latent scale variables
* :math:`\boldsymbol{\lambda}_0 = (\lambda_{0,1}, \ldots, \lambda_{0,d})^\top \in \mathbb{R}_{>0}^d`: a hyperparameter vector (Laplace regularization strength for each dimension)

.. math::
    p(\boldsymbol{w} | \boldsymbol{v})
    &= \mathcal{N}(\boldsymbol{w} | \boldsymbol{0}, \mathrm{diag}(\boldsymbol{v})) \\
    &= (2\pi)^{-d/2}
    \left(\prod_{j=1}^d v_j\right)^{-1/2}
    \exp\left\{
        -\frac{1}{2}\boldsymbol{w}^\top
        \mathrm{diag}(\boldsymbol{v})^{-1}
        \boldsymbol{w}
    \right\}, \\
    p(\boldsymbol{v} | \boldsymbol{\lambda}_0)
    &= \prod_{j=1}^d \mathrm{Exp}\left(v_j \middle| \frac{\lambda_{0,j}^2}{2}\right)
    = \prod_{j=1}^d \frac{\lambda_{0,j}^2}{2}\exp\left(-\frac{\lambda_{0,j}^2}{2}v_j\right).

Marginalizing out each :math:`v_j` yields the Laplace prior on :math:`w_j`:

.. math::
    p(w_j | \lambda_{0,j})
    = \int_0^\infty p(w_j | v_j) p(v_j | \lambda_{0,j})\, dv_j
    = \frac{\lambda_{0,j}}{2}
    \exp\left(-\lambda_{0,j} |w_j|\right).

Posterior Distribution
----------------------

The approximate posterior distribution in the :math:`t`-th iteration of a variational Bayesian method is as follows:

* :math:`n \in \mathbb{N}`: a sample size
* :math:`\boldsymbol{X} = (\boldsymbol{x}_1, \ldots, \boldsymbol{x}_n)^\top \in \mathbb{R}^{n \times d}`: given explanatory variables
* :math:`\boldsymbol{y} = (y_1, \ldots, y_n)^\top \in \{0, 1\}^n`: given objective variables
* :math:`\boldsymbol{\mu}_n^{(t)} \in \mathbb{R}^d`: a hyperparameter
* :math:`\boldsymbol{\Lambda}_n^{(t)} \in \mathbb{R}^{d \times d}`: a hyperparameter (a positive definite matrix)
* :math:`a_{n,j}^{(t)} \in \mathbb{R}_{>0}`: a hyperparameter for :math:`q(v_j)`
* :math:`b_{n,j}^{(t)} \in \mathbb{R}_{>0}`: a hyperparameter for :math:`q(v_j)`
* :math:`K_{\nu}(\cdot)`: the modified Bessel function of the second kind

.. math::
    q(\boldsymbol{w}, \boldsymbol{v})
    &= \mathcal{N}\left(
        \boldsymbol{w} \middle|
        \boldsymbol{\mu}_n^{(t)},
        (\boldsymbol{\Lambda}_n^{(t)})^{-1}
    \right)
    \prod_{j=1}^d \mathrm{GIG}\left(
        v_j \middle| 1/2,\, a_{n,j}^{(t)},\, b_{n,j}^{(t)}
    \right) \\
    &= \frac{|\boldsymbol{\Lambda}_n^{(t)}|^{1/2}}{(2\pi)^{d/2}}
    \exp\left\{
        -\frac{1}{2}(\boldsymbol{w} - \boldsymbol{\mu}_n^{(t)})^\top
        \boldsymbol{\Lambda}_n^{(t)}
        (\boldsymbol{w} - \boldsymbol{\mu}_n^{(t)})
    \right\} \\
    &\qquad \times \prod_{j=1}^d
    \sqrt{\frac{a_{n,j}^{(t)}}{2\pi}}\,
    v_j^{-1/2}
    \exp\left\{
        \sqrt{a_{n,j}^{(t)} b_{n,j}^{(t)}}
        - \frac{1}{2}\left(a_{n,j}^{(t)} v_j + b_{n,j}^{(t)} v_j^{-1}\right)
    \right\},

where :math:`\mathrm{GIG}(x | p, a, b) = \frac{(a/b)^{p/2}}{2K_p(\sqrt{ab})} x^{p-1} \exp\left\{-\frac{1}{2}(ax + bx^{-1})\right\}`, and the second equality uses :math:`K_{1/2}(z) = \sqrt{\pi/(2z)}\, e^{-z}`.

The updating rules of the hyperparameters are as follows:

* :math:`\boldsymbol{\xi}^{(t)} = (\xi_1^{(t)}, \ldots, \xi_n^{(t)})^\top \in \mathbb{R}_{\geq 0}^n`: a variational parameter

.. math::
    \boldsymbol{\Lambda}_n^{(t+1)}
    &= 2\sum_{i=1}^n \lambda(\xi_i^{(t)}) \boldsymbol{x}_i \boldsymbol{x}_i^\top
    + \mathrm{diag}\left(
        \sqrt{\frac{a_{n,1}^{(t)}}{b_{n,1}^{(t)}}},
        \ldots,
        \sqrt{\frac{a_{n,d}^{(t)}}{b_{n,d}^{(t)}}}
    \right), \\
    \boldsymbol{\mu}_n^{(t+1)}
    &= (\boldsymbol{\Lambda}_n^{(t+1)})^{-1}
    \sum_{i=1}^n (y_i - 1/2) \boldsymbol{x}_i, \\
    a_{n,j}^{(t+1)}
    &= \lambda_{0,j}^2, \\
    b_{n,j}^{(t+1)}
    &= (\mu_{n,j}^{(t+1)})^2
    + \left((\boldsymbol{\Lambda}_n^{(t+1)})^{-1}\right)_{jj}, \\
    \xi_i^{(t+1)}
    &= \left[
        \boldsymbol{x}_i^\top
        \left\{
            (\boldsymbol{\Lambda}_n^{(t+1)})^{-1}
            + \boldsymbol{\mu}_n^{(t+1)} \boldsymbol{\mu}_n^{(t+1)\top}
        \right\}
        \boldsymbol{x}_i
    \right]^{1/2},

where :math:`\lambda(\cdot)` is the following function. Note that :math:`\lambda(\xi_i)` is different from the prior hyperparameter :math:`\lambda_{0,j}`.

.. math::
    \lambda(\xi) = \frac{1}{2\xi}\left\{\sigma(\xi) - \frac{1}{2}\right\}
    \quad (\xi > 0),
    \qquad \lambda(0) = \lim_{\xi \to 0} \lambda(\xi) = \frac{1}{8}.

Accordingly,

.. math::
    \mathbb{E}[\boldsymbol{w} | \boldsymbol{X}, \boldsymbol{y}]
    \approx \boldsymbol{\mu}_n.

Predictive Distribution
-----------------------

The approximate predictive distribution is as follows:

* :math:`\boldsymbol{x}_{n+1} \in \mathbb{R}^d`: a new explanatory variable
* :math:`y_{n+1} \in \{0, 1\}`: a new objective variable
* :math:`\mu_{\mathrm{p}} \in \mathbb{R}`: a parameter of the predictive distribution
* :math:`\sigma_{\mathrm{p}}^2 \in \mathbb{R}_{\geq 0}`: a parameter of the predictive distribution

.. math::
    p(y_{n+1} | \boldsymbol{X}, \boldsymbol{y}, \boldsymbol{x}_{n+1})
    \approx \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)^{y_{n+1}}
    \left\{1 - \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)\right\}^{1 - y_{n+1}},

where the parameters are obtained from the hyperparameters of the approximate posterior distribution as follows:

.. math::
    \mu_{\mathrm{p}} &= \boldsymbol{x}_{n+1}^\top \boldsymbol{\mu}_n, \\
    \sigma_{\mathrm{p}}^2 &= \boldsymbol{x}_{n+1}^\top \boldsymbol{\Lambda}_n^{-1} \boldsymbol{x}_{n+1},

and :math:`\kappa(\cdot)` is defined as

.. math::
    \kappa(\sigma^2) = (1 + \pi \sigma^2 / 8)^{-1/2}.

Star Us on GitHub
-----------------

.. include:: _star.rst

Classes
-------
"""

from ._sparselogisticregression import GenModel
from ._sparselogisticregression import LearnModel

__all__ = ["GenModel", "LearnModel"]
