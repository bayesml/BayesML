---
header-includes:
  - \usepackage{bm}
mathspec: true
---

The sparse logistic regression model with the Laplace prior distribution (represented as a Gaussian scale mixture).

The stochastic data generative model is as follows:

* $d \in \mathbb{N}$: a dimension of explanatory variables
* $\boldsymbol{x} \in \mathbb{R}^d$: an explanatory variable. If you consider an intercept term, it should be included as one of the elements of $\boldsymbol{x}$.
* $y \in \{0, 1\}$: an objective variable
* $\boldsymbol{w} = (w_1, \ldots, w_d)^\top \in \mathbb{R}^d$: a regression coefficient vector (parameter)

$$
\begin{align}
    p(y | \boldsymbol{x}, \boldsymbol{w})
    &= \sigma(\boldsymbol{w}^\top \boldsymbol{x})^y
    \left\{1 - \sigma(\boldsymbol{w}^\top \boldsymbol{x})\right\}^{1-y},
\end{align}
$$

where $\sigma(\cdot)$ is the sigmoid function:

$$
\begin{align}
    \sigma(a) &= \frac{1}{1 + \exp(-a)}.
\end{align}
$$

$$
\begin{align}
    \mathbb{E}[y | \boldsymbol{x}, \boldsymbol{w}] &= \sigma(\boldsymbol{w}^\top \boldsymbol{x}), \\
    \mathbb{V}[y | \boldsymbol{x}, \boldsymbol{w}] &= \sigma(\boldsymbol{w}^\top \boldsymbol{x})\left\{1 - \sigma(\boldsymbol{w}^\top \boldsymbol{x})\right\}.
\end{align}
$$

The prior distribution is as follows:

* $\boldsymbol{v} = (v_1, \ldots, v_d)^\top \in \mathbb{R}_{>0}^d$: latent scale variables
* $\boldsymbol{\lambda}_0 = (\lambda_{0,1}, \ldots, \lambda_{0,d})^\top \in \mathbb{R}_{>0}^d$: a hyperparameter vector (Laplace regularization strength for each dimension)

$$
\begin{align}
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
\end{align}
$$

Marginalizing out each $v_j$ yields the Laplace prior on $w_j$:

$$
\begin{align}
    p(w_j | \lambda_{0,j})
    &= \int_0^\infty p(w_j | v_j) p(v_j | \lambda_{0,j})\, dv_j
    = \frac{\lambda_{0,j}}{2}
    \exp\left(-\lambda_{0,j} |w_j|\right).
\end{align}
$$

The approximate posterior distribution in the $t$-th iteration of a variational Bayesian method is as follows:

* $n \in \mathbb{N}$: a sample size
* $\boldsymbol{X} = (\boldsymbol{x}_1, \ldots, \boldsymbol{x}_n)^\top \in \mathbb{R}^{n \times d}$: given explanatory variables
* $\boldsymbol{y} = (y_1, \ldots, y_n)^\top \in \{0, 1\}^n$: given objective variables
* $\boldsymbol{\mu}_n^{(t)} \in \mathbb{R}^d$: a hyperparameter
* $\boldsymbol{\Lambda}_n^{(t)} \in \mathbb{R}^{d \times d}$: a hyperparameter (a positive definite matrix)
* $a_{n,j}^{(t)} \in \mathbb{R}_{>0}$: a hyperparameter for $q(v_j)$
* $b_{n,j}^{(t)} \in \mathbb{R}_{>0}$: a hyperparameter for $q(v_j)$
* $K_{\nu}(\cdot)$: the modified Bessel function of the second kind

$$
\begin{align}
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
    \right\} \nonumber \\
    &\qquad \times \prod_{j=1}^d
    \sqrt{\frac{a_{n,j}^{(t)}}{2\pi}}\,
    v_j^{-1/2}
    \exp\left\{
        \sqrt{a_{n,j}^{(t)} b_{n,j}^{(t)}}
        - \frac{1}{2}\left(a_{n,j}^{(t)} v_j + b_{n,j}^{(t)} v_j^{-1}\right)
    \right\},
\end{align}
$$

where $\mathrm{GIG}(x | p, a, b) = \frac{(a/b)^{p/2}}{2K_p(\sqrt{ab})} x^{p-1} \exp\left\{-\frac{1}{2}(ax + bx^{-1})\right\}$, and the second equality uses $K_{1/2}(z) = \sqrt{\pi/(2z)}\, e^{-z}$.

The updating rules of the hyperparameters are as follows:

* $\boldsymbol{\xi}^{(t)} = (\xi_1^{(t)}, \ldots, \xi_n^{(t)})^\top \in \mathbb{R}_{\geq 0}^n$: a variational parameter

$$
\begin{align}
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
\end{align}
$$

where $\lambda(\cdot)$ is the following function. Note that $\lambda(\xi_i)$ is different from the prior hyperparameter $\lambda_{0,j}$.

$$
\begin{align}
    \lambda(\xi) &= \frac{1}{2\xi}\left\{\sigma(\xi) - \frac{1}{2}\right\}
    \quad (\xi > 0),
    \qquad \lambda(0) = \lim_{\xi \to 0} \lambda(\xi) = \frac{1}{8}.
\end{align}
$$

Accordingly,

$$
\begin{align}
    \mathbb{E}[\boldsymbol{w} | \boldsymbol{X}, \boldsymbol{y}]
    &\approx \boldsymbol{\mu}_n.
\end{align}
$$

The approximate predictive distribution is as follows:

* $\boldsymbol{x}_{n+1} \in \mathbb{R}^d$: a new explanatory variable
* $y_{n+1} \in \{0, 1\}$: a new objective variable
* $\mu_{\mathrm{p}} \in \mathbb{R}$: a parameter of the predictive distribution
* $\sigma_{\mathrm{p}}^2 \in \mathbb{R}_{\geq 0}$: a parameter of the predictive distribution

$$
\begin{align}
    p(y_{n+1} | \boldsymbol{X}, \boldsymbol{y}, \boldsymbol{x}_{n+1})
    &\approx \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)^{y_{n+1}}
    \left\{1 - \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)\right\}^{1 - y_{n+1}},
\end{align}
$$

where the parameters are obtained from the hyperparameters of the approximate posterior distribution as follows:

$$
\begin{align}
    \mu_{\mathrm{p}} &= \boldsymbol{x}_{n+1}^\top \boldsymbol{\mu}_n, \\
    \sigma_{\mathrm{p}}^2 &= \boldsymbol{x}_{n+1}^\top \boldsymbol{\Lambda}_n^{-1} \boldsymbol{x}_{n+1},
\end{align}
$$

and $\kappa(\cdot)$ is defined as

$$
\begin{align}
    \kappa(\sigma^2) &= (1 + \pi \sigma^2 / 8)^{-1/2}.
\end{align}
$$
