---
header-includes:
  - \usepackage{bm}
mathspec: true
---

# Variational Lower Bound for Sparse Logistic Regression

This note derives the variational lower bound (ELBO), variational posterior update rules,
and the predictive distribution for the sparse logistic regression model with the
Gaussian–exponential scale mixture representation of the Laplace prior.
The logistic likelihood is lower-bounded by the Jaakkola–Jordan local variational bound.

## Model

Let $\boldsymbol{X} = (\boldsymbol{x}_1, \ldots, \boldsymbol{x}_n)^\top \in \mathbb{R}^{n \times d}$ and $\boldsymbol{y} = (y_1, \ldots, y_n)^\top \in \{0, 1\}^n$.

$$
\begin{align}
    p(\boldsymbol{y} | \boldsymbol{X}, \boldsymbol{w})
    &= \prod_{i=1}^n
    \sigma(\boldsymbol{w}^\top \boldsymbol{x}_i)^{y_i}
    \left\{1 - \sigma(\boldsymbol{w}^\top \boldsymbol{x}_i)\right\}^{1-y_i}, \\
    p(\boldsymbol{w} | \boldsymbol{v})
    &= \mathcal{N}\left(
        \boldsymbol{w} \middle| \boldsymbol{0}, \mathrm{diag}(\boldsymbol{v})
    \right)
    = \prod_{j=1}^d (2\pi v_j)^{-1/2}
    \exp\left(-\frac{w_j^2}{2 v_j}\right), \\
    p(\boldsymbol{v} | \boldsymbol{\lambda}_0)
    &= \prod_{j=1}^{d}
    \mathrm{Exp}\left(v_j \middle| \frac{\lambda_{0,j}^2}{2}\right)
    = \prod_{j=1}^d \frac{\lambda_{0,j}^2}{2}
    \exp\left(-\frac{\lambda_{0,j}^2}{2} v_j\right),
\end{align}
$$

where $\sigma(a) = \{1 + \exp(-a)\}^{-1}$ and $\boldsymbol{\lambda}_0 = (\lambda_{0,1}, \ldots, \lambda_{0,d})^\top \in \mathbb{R}_{>0}^d$ is a hyperparameter vector (Laplace regularization strength for each dimension).

### Laplace marginal

Using the integral, valid for $a > 0$ and $b > 0$,

$$
\begin{align}
    \int_0^\infty v^{-1/2}
    \exp\left\{-\frac{1}{2}\left(a v + b v^{-1}\right)\right\} dv
    = \sqrt{\frac{2\pi}{a}} \exp\left(-\sqrt{ab}\right),
\end{align}
$$

with $a = \lambda_{0,j}^2$ and $b = w_j^2$, we obtain

$$
\begin{align}
    p(w_j | \lambda_{0,j})
    &= \frac{\lambda_{0,j}^2}{2\sqrt{2\pi}}
    \int_0^\infty v_j^{-1/2}
    \exp\left\{-\frac{1}{2}\left(\lambda_{0,j}^2 v_j + w_j^2 v_j^{-1}\right)\right\} dv_j
    = \frac{\lambda_{0,j}}{2} \exp\left(-\lambda_{0,j} |w_j|\right).
\end{align}
$$

## Local Variational Bound of the Likelihood

Let $a_i := \boldsymbol{w}^\top \boldsymbol{x}_i$. The likelihood of one sample can be written as

$$
\begin{align}
    p(y_i | \boldsymbol{x}_i, \boldsymbol{w})
    = \exp(y_i a_i)\, \sigma(-a_i).
\end{align}
$$

For any $\xi_i \in \mathbb{R}$, the Jaakkola–Jordan bound gives

$$
\begin{align}
    \sigma(-a_i)
    \geq \sigma(\xi_i)
    \exp\left\{
        -\frac{a_i + \xi_i}{2}
        - \lambda(\xi_i)\left(a_i^2 - \xi_i^2\right)
    \right\},
\end{align}
$$

where

$$
\begin{align}
    \lambda(\xi) = \frac{1}{2\xi}\left\{\sigma(\xi) - \frac{1}{2}\right\}
    \quad (\xi \neq 0),
    \qquad \lambda(0) = \frac{1}{8}.
\end{align}
$$

The function $\lambda(\xi_i)$ follows the notation of the logistic regression model and is different from the prior hyperparameter $\lambda_{0,j}$. Since the bound depends only on $\xi_i^2$, we restrict $\xi_i \geq 0$. Therefore,

$$
\begin{align}
    \ln p(y_i | \boldsymbol{x}_i, \boldsymbol{w})
    \geq \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i^\top \boldsymbol{w}
    - \lambda(\xi_i) \boldsymbol{w}^\top \boldsymbol{x}_i \boldsymbol{x}_i^\top \boldsymbol{w}
    + g(\xi_i),
\end{align}
$$

where

$$
\begin{align}
    g(\xi) := \ln \sigma(\xi) - \frac{\xi}{2} + \lambda(\xi) \xi^2.
\end{align}
$$

## Variational Distribution

We use the mean-field factorization:

$$
\begin{align}
    q(\boldsymbol{w}, \boldsymbol{v})
    = q(\boldsymbol{w}) \prod_{j=1}^{d} q(v_j).
\end{align}
$$

The ELBO with the local bound is

$$
\begin{align}
    \mathcal{L}(q, \boldsymbol{\xi})
    = \mathbb{E}_q\left[
        \sum_{i=1}^n \left\{
            \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i^\top \boldsymbol{w}
            - \lambda(\xi_i) (\boldsymbol{x}_i^\top \boldsymbol{w})^2
            + g(\xi_i)
        \right\}
        + \ln p(\boldsymbol{w} | \boldsymbol{v})
        + \ln p(\boldsymbol{v} | \boldsymbol{\lambda}_0)
    \right]
    - \mathbb{E}_q[\ln q(\boldsymbol{w}, \boldsymbol{v})],
\end{align}
$$

and satisfies $\mathcal{L}(q, \boldsymbol{\xi}) \leq \ln p(\boldsymbol{y} | \boldsymbol{X}, \boldsymbol{\lambda}_0)$.

## Update Rules for Variational Parameters

### Update for $q(\boldsymbol{w})$

Collecting terms depending on $\boldsymbol{w}$:

$$
\begin{align}
    \ln q^*(\boldsymbol{w})
    &= \sum_{i=1}^n \left\{
        \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i^\top \boldsymbol{w}
        - \lambda(\xi_i) \boldsymbol{w}^\top \boldsymbol{x}_i \boldsymbol{x}_i^\top \boldsymbol{w}
    \right\}
    - \frac{1}{2} \boldsymbol{w}^\top
    \mathrm{diag}\left(
        \mathbb{E}_{q(v_1)}[v_1^{-1}], \ldots, \mathbb{E}_{q(v_d)}[v_d^{-1}]
    \right)
    \boldsymbol{w}
    + \mathrm{const.}
\end{align}
$$

This is quadratic in $\boldsymbol{w}$, so $q^*(\boldsymbol{w}) = \mathcal{N}(\boldsymbol{w} | \boldsymbol{\mu}_n, \boldsymbol{\Lambda}_n^{-1})$:

$$
\begin{align}
    q^*(\boldsymbol{w})
    = \frac{|\boldsymbol{\Lambda}_n|^{1/2}}{(2\pi)^{d/2}}
    \exp\left\{
        -\frac{1}{2}(\boldsymbol{w} - \boldsymbol{\mu}_n)^\top
        \boldsymbol{\Lambda}_n
        (\boldsymbol{w} - \boldsymbol{\mu}_n)
    \right\},
\end{align}
$$

with

$$
\begin{align}
    \boldsymbol{\Lambda}_n
    &= 2\sum_{i=1}^n \lambda(\xi_i) \boldsymbol{x}_i \boldsymbol{x}_i^\top
    + \mathrm{diag}\left(
        \mathbb{E}_{q(v_1)}[v_1^{-1}], \ldots, \mathbb{E}_{q(v_d)}[v_d^{-1}]
    \right), \\
    \boldsymbol{\mu}_n
    &= \boldsymbol{\Lambda}_n^{-1} \sum_{i=1}^n \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i.
\end{align}
$$

### Update for $q(v_j)$

Collecting terms depending on $v_j$:

$$
\begin{align}
    \ln q^*(v_j)
    &= \mathbb{E}_{q(\boldsymbol{w})}\left[
        -\frac{1}{2}\ln v_j - \frac{w_j^2}{2 v_j}
    \right]
    - \frac{\lambda_{0,j}^2}{2} v_j
    + \mathrm{const.} \\
    &= -\frac{1}{2}\ln v_j
    - \frac{1}{2}\left\{
        \lambda_{0,j}^2 v_j
        + \mathbb{E}_{q(\boldsymbol{w})}[w_j^2] v_j^{-1}
    \right\}
    + \mathrm{const.}
\end{align}
$$

Since $v_j^{-1/2} = v_j^{p-1}$ with $p = 1/2$, this is $\mathrm{GIG}(v_j | 1/2, a_{n,j}, b_{n,j})$, where

$$
\begin{align}
    \mathrm{GIG}(x | p, a, b)
    = \frac{(a/b)^{p/2}}{2 K_p(\sqrt{ab})}
    x^{p-1}
    \exp\left\{-\frac{1}{2}(ax + bx^{-1})\right\}, \quad x > 0,
\end{align}
$$

$K_p(\cdot)$ is the modified Bessel function of the second kind, and

$$
\begin{align}
    a_{n,j} &= \lambda_{0,j}^2, \\
    b_{n,j} &= \mathbb{E}_{q(\boldsymbol{w})}[w_j^2]
    = \mu_{n,j}^2 + \left(\boldsymbol{\Lambda}_n^{-1}\right)_{jj}.
\end{align}
$$

Using $K_{1/2}(z) = \sqrt{\pi/(2z)}\, e^{-z}$, or directly from (4), the density is

$$
\begin{align}
    q^*(v_j)
    = \sqrt{\frac{a_{n,j}}{2\pi}}\,
    v_j^{-1/2}
    \exp\left\{
        \sqrt{a_{n,j} b_{n,j}}
        - \frac{1}{2}\left(a_{n,j} v_j + b_{n,j} v_j^{-1}\right)
    \right\}.
\end{align}
$$

### Update for $\boldsymbol{\xi}$

Only the following part of the ELBO depends on $\xi_i$:

$$
\begin{align}
    \mathcal{L}_{\xi_i}
    = g(\xi_i) - \lambda(\xi_i) A_i
    = \ln \sigma(\xi_i) - \frac{\xi_i}{2} - \lambda(\xi_i)(A_i - \xi_i^2),
\end{align}
$$

where

$$
\begin{align}
    A_i := \mathbb{E}_{q(\boldsymbol{w})}[(\boldsymbol{x}_i^\top \boldsymbol{w})^2]
    = \boldsymbol{x}_i^\top
    \left(\boldsymbol{\Lambda}_n^{-1} + \boldsymbol{\mu}_n \boldsymbol{\mu}_n^\top\right)
    \boldsymbol{x}_i.
\end{align}
$$

Using $\frac{d}{d\xi}\ln\sigma(\xi) = 1 - \sigma(\xi)$ and $2\xi\lambda(\xi) = \sigma(\xi) - 1/2$,

$$
\begin{align}
    \frac{\partial \mathcal{L}_{\xi_i}}{\partial \xi_i}
    &= 1 - \sigma(\xi_i) - \frac{1}{2}
    - \lambda'(\xi_i)(A_i - \xi_i^2)
    + 2\xi_i \lambda(\xi_i) \\
    &= -\lambda'(\xi_i)(A_i - \xi_i^2).
\end{align}
$$

Since $\lambda'(\xi) < 0$ for $\xi > 0$, $\mathcal{L}_{\xi_i}$ increases for $\xi_i^2 < A_i$ and decreases for $\xi_i^2 > A_i$. The maximizer is

$$
\begin{align}
    \xi_i = \sqrt{A_i}
    = \left[
        \boldsymbol{x}_i^\top
        \left(\boldsymbol{\Lambda}_n^{-1} + \boldsymbol{\mu}_n \boldsymbol{\mu}_n^\top\right)
        \boldsymbol{x}_i
    \right]^{1/2}.
\end{align}
$$

### Summary of one iteration

Given $\boldsymbol{\xi}^{(t)}$, $\boldsymbol{a}_n^{(t)}$, and $\boldsymbol{b}_n^{(t)}$:

$$
\begin{align}
    \boldsymbol{\Lambda}_n^{(t+1)}
    &= 2\sum_{i=1}^n \lambda(\xi_i^{(t)}) \boldsymbol{x}_i \boldsymbol{x}_i^\top
    + \mathrm{diag}\left(
        \sqrt{a_{n,1}^{(t)} / b_{n,1}^{(t)}}, \ldots,
        \sqrt{a_{n,d}^{(t)} / b_{n,d}^{(t)}}
    \right), \\
    \boldsymbol{\mu}_n^{(t+1)}
    &= (\boldsymbol{\Lambda}_n^{(t+1)})^{-1}
    \sum_{i=1}^n \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i, \\
    a_{n,j}^{(t+1)} &= \lambda_{0,j}^2, \\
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
    \right]^{1/2}.
\end{align}
$$

## Expectations of the Variational Distributions

### Expectations of $q(\boldsymbol{w})$

Let $\boldsymbol{S} := \boldsymbol{\Lambda}_n^{-1}$.

$$
\begin{align}
    \mathbb{E}_{q(\boldsymbol{w})}[\boldsymbol{w}] &= \boldsymbol{\mu}_n, \\
    \mathbb{E}_{q(\boldsymbol{w})}[\boldsymbol{w}\boldsymbol{w}^\top] &= \boldsymbol{S} + \boldsymbol{\mu}_n \boldsymbol{\mu}_n^\top, \\
    \mathbb{E}_{q(\boldsymbol{w})}[w_j^2] &= \mu_{n,j}^2 + S_{jj}.
\end{align}
$$

### Expectations of $q(v_j) = \mathrm{GIG}(v_j | 1/2, a_{n,j}, b_{n,j})$

Let $z_{n,j} := \sqrt{a_{n,j} b_{n,j}}$. The moments of the GIG distribution are

$$
\begin{align}
    \mathbb{E}_{q(v_j)}[v_j^r]
    = \left(\frac{b_{n,j}}{a_{n,j}}\right)^{r/2}
    \frac{K_{1/2+r}(z_{n,j})}{K_{1/2}(z_{n,j})}.
\end{align}
$$

Using $K_{-1/2}(z) = K_{1/2}(z)$ and $K_{3/2}(z) = K_{1/2}(z)(1 + 1/z)$:

$$
\begin{align}
    m_j^{(-1)} &:= \mathbb{E}_{q(v_j)}[v_j^{-1}]
    = \sqrt{\frac{a_{n,j}}{b_{n,j}}}, \\
    m_j^{(1)} &:= \mathbb{E}_{q(v_j)}[v_j]
    = \sqrt{\frac{b_{n,j}}{a_{n,j}}} \left(1 + \frac{1}{z_{n,j}}\right)
    = \sqrt{\frac{b_{n,j}}{a_{n,j}}} + \frac{1}{a_{n,j}}, \\
    m_j^{\mathrm{log}} &:= \mathbb{E}_{q(v_j)}[\ln v_j]
    = \frac{1}{2} \ln \frac{b_{n,j}}{a_{n,j}}
    + \left.\frac{\partial}{\partial p} \ln K_p(z_{n,j})\right|_{p=1/2}.
\end{align}
$$

As shown below, $m_j^{\mathrm{log}}$ cancels in the ELBO and does not need to be computed.

## Variational Lower Bound (ELBO)

The ELBO is decomposed as

$$
\begin{align}
    \mathcal{L}(q, \boldsymbol{\xi})
    = \mathcal{L}_{\boldsymbol{y}}
    + \mathcal{L}_{\boldsymbol{w}}
    + \mathcal{L}_{\boldsymbol{v}}
    + \mathcal{H}_{\boldsymbol{w}}
    + \sum_{j=1}^d \mathcal{H}_{v_j}.
\end{align}
$$

### Likelihood term

$$
\begin{align}
    \mathcal{L}_{\boldsymbol{y}}
    &= \sum_{i=1}^n \left\{
        \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i^\top \boldsymbol{\mu}_n
        - \lambda(\xi_i)\, \boldsymbol{x}_i^\top
        \left(\boldsymbol{S} + \boldsymbol{\mu}_n \boldsymbol{\mu}_n^\top\right)
        \boldsymbol{x}_i
        + g(\xi_i)
    \right\}.
\end{align}
$$

### Gaussian scale-mixture prior term

$$
\begin{align}
    \mathcal{L}_{\boldsymbol{w}}
    &= -\frac{d}{2} \ln(2\pi)
    - \frac{1}{2} \sum_{j=1}^d m_j^{\mathrm{log}}
    - \frac{1}{2} \sum_{j=1}^d m_j^{(-1)}
    \left(\mu_{n,j}^2 + S_{jj}\right).
\end{align}
$$

### Exponential prior term

$$
\begin{align}
    \mathcal{L}_{\boldsymbol{v}}
    &= \sum_{j=1}^d \left\{
        \ln \frac{\lambda_{0,j}^2}{2}
        - \frac{\lambda_{0,j}^2}{2} m_j^{(1)}
    \right\}.
\end{align}
$$

### Entropy of $q(\boldsymbol{w})$

$$
\begin{align}
    \mathcal{H}_{\boldsymbol{w}}
    &= \frac{d}{2}\{1 + \ln(2\pi)\}
    - \frac{1}{2} \ln |\boldsymbol{\Lambda}_n|.
\end{align}
$$

### Entropy of $q(v_j)$

$$
\begin{align}
    \mathcal{H}_{v_j}
    &= \ln\{2 K_{1/2}(z_{n,j})\}
    - \frac{1}{4} \ln \frac{a_{n,j}}{b_{n,j}}
    + \frac{1}{2} m_j^{\mathrm{log}}
    + \frac{1}{2}\left(a_{n,j} m_j^{(1)} + b_{n,j} m_j^{(-1)}\right).
\end{align}
$$

Using $\ln\{2K_{1/2}(z)\} = \frac{1}{2}\ln(2\pi) - \frac{1}{2}\ln z - z$, $a_{n,j} m_j^{(1)} = z_{n,j} + 1$, and $b_{n,j} m_j^{(-1)} = z_{n,j}$,

$$
\begin{align}
    \mathcal{H}_{v_j}
    = \frac{1}{2}\left\{1 + \ln(2\pi) - \ln a_{n,j}\right\}
    + \frac{1}{2} m_j^{\mathrm{log}}.
\end{align}
$$

### Simplified ELBO for implementation

When $a_{n,j} = \lambda_{0,j}^2$, the $m_j^{\mathrm{log}}$ terms cancel between $\mathcal{L}_{\boldsymbol{w}}$ and $\mathcal{H}_{v_j}$. Moreover, $\lambda_{0,j}^2 m_j^{(1)} = \lambda_{0,j}\sqrt{b_{n,j}} + 1$. Therefore,

$$
\begin{align}
    &\mathcal{L}_{\boldsymbol{w}}
    + \mathcal{L}_{\boldsymbol{v}}
    + \mathcal{H}_{\boldsymbol{w}}
    + \sum_{j=1}^d \mathcal{H}_{v_j} \nonumber \\
    &= \frac{d}{2}\{1 + \ln(2\pi)\}
    - \frac{1}{2} \ln |\boldsymbol{\Lambda}_n|
    + \sum_{j=1}^d \left[
        \ln \frac{\lambda_{0,j}}{2}
        - \frac{\lambda_{0,j}}{2}\left\{
            \frac{\mu_{n,j}^2 + S_{jj}}{\sqrt{b_{n,j}}}
            + \sqrt{b_{n,j}}
        \right\}
    \right].
\end{align}
$$

This expression is valid for any $b_{n,j} > 0$, so it can be used to check that the ELBO increases after each individual update. Consequently,

$$
\begin{align}
    \mathcal{L}(q, \boldsymbol{\xi})
    &= \sum_{i=1}^n \left\{
        \left(y_i - \frac{1}{2}\right) \boldsymbol{x}_i^\top \boldsymbol{\mu}_n
        - \lambda(\xi_i)\, \boldsymbol{x}_i^\top
        \left(\boldsymbol{S} + \boldsymbol{\mu}_n \boldsymbol{\mu}_n^\top\right)
        \boldsymbol{x}_i
        + g(\xi_i)
    \right\} \nonumber \\
    &\quad + \frac{d}{2}\{1 + \ln(2\pi)\}
    - \frac{1}{2} \ln |\boldsymbol{\Lambda}_n|
    + \sum_{j=1}^d \left[
        \ln \frac{\lambda_{0,j}}{2}
        - \frac{\lambda_{0,j}}{2}\left\{
            \frac{\mu_{n,j}^2 + S_{jj}}{\sqrt{b_{n,j}}}
            + \sqrt{b_{n,j}}
        \right\}
    \right].
\end{align}
$$

Immediately after updating $q(v_j)$, we have $b_{n,j} = \mu_{n,j}^2 + S_{jj}$, and the last bracket reduces to

$$
\begin{align}
    \ln \frac{\lambda_{0,j}}{2} - \lambda_{0,j}\sqrt{\mu_{n,j}^2 + S_{jj}}.
\end{align}
$$

## Predictive Distribution

Because $q(\boldsymbol{w}, \boldsymbol{v}) = q(\boldsymbol{w}) q(\boldsymbol{v})$ and $y_{n+1}$ depends on $\boldsymbol{v}$ only through $\boldsymbol{w}$, the latent variable $\boldsymbol{v}$ integrates out:

$$
\begin{align}
    p(y_{n+1} = 1 | \boldsymbol{X}, \boldsymbol{y}, \boldsymbol{x}_{n+1})
    &\approx \int \sigma(\boldsymbol{w}^\top \boldsymbol{x}_{n+1})
    q(\boldsymbol{w})\, d\boldsymbol{w}
    = \int \sigma(a)\, \mathcal{N}(a | \mu_{\mathrm{p}}, \sigma_{\mathrm{p}}^2)\, da,
\end{align}
$$

where $a = \boldsymbol{w}^\top \boldsymbol{x}_{n+1}$ and

$$
\begin{align}
    \mu_{\mathrm{p}} &= \boldsymbol{x}_{n+1}^\top \boldsymbol{\mu}_n, \\
    \sigma_{\mathrm{p}}^2 &= \boldsymbol{x}_{n+1}^\top \boldsymbol{\Lambda}_n^{-1} \boldsymbol{x}_{n+1}.
\end{align}
$$

This integral has no closed form. Approximating $\sigma(a) \approx \Phi(\sqrt{\pi/8}\, a)$, where $\Phi(\cdot)$ is the standard normal cumulative distribution function, and using

$$
\begin{align}
    \int \Phi(ca)\, \mathcal{N}(a | \mu, s^2)\, da
    = \Phi\left(\frac{c\mu}{\sqrt{1 + c^2 s^2}}\right),
\end{align}
$$

with $c^2 = \pi/8$ gives

$$
\begin{align}
    \int \sigma(a)\, \mathcal{N}(a | \mu_{\mathrm{p}}, \sigma_{\mathrm{p}}^2)\, da
    \approx \Phi\left(\sqrt{\frac{\pi}{8}}\, \kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)
    \approx \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right),
\end{align}
$$

where

$$
\begin{align}
    \kappa(\sigma^2) = (1 + \pi \sigma^2 / 8)^{-1/2}.
\end{align}
$$

Hence, the approximate predictive distribution is the Bernoulli distribution

$$
\begin{align}
    p(y_{n+1} | \boldsymbol{X}, \boldsymbol{y}, \boldsymbol{x}_{n+1})
    \approx \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)^{y_{n+1}}
    \left\{1 - \sigma\left(\kappa(\sigma_{\mathrm{p}}^2) \mu_{\mathrm{p}}\right)\right\}^{1 - y_{n+1}}.
\end{align}
$$

## Parameter Names for Implementation

| Symbol | Name | Shape | Description |
|---|---|---|---|
| $d$ | `c_degree` | scalar | dimension of explanatory variables |
| $\boldsymbol{w}$ | `w_vec` | $d$ | regression coefficients |
| $\boldsymbol{\lambda}$ (GenModel) | `h_lambdas` | $d$ | Laplace regularization strengths |
| $\boldsymbol{\lambda}_0$ | `h0_lambdas` | $d$ | prior hyperparameter |
| $\boldsymbol{\mu}_n$ | `hn_mu_vec` | $d$ | mean of $q(\boldsymbol{w})$ |
| $\boldsymbol{\Lambda}_n$ | `hn_lambda_mat` | $d \times d$ | precision of $q(\boldsymbol{w})$ |
| $\boldsymbol{a}_n$ | `hn_as` | $d$ | GIG parameter of $q(v_j)$ |
| $\boldsymbol{b}_n$ | `hn_bs` | $d$ | GIG parameter of $q(v_j)$ |
| $\boldsymbol{\xi}$ | `xis` | $n$ | local variational parameters |
| $\mu_{\mathrm{p}}$ | `p_mus` | input-dependent | predictive parameter |
| $\sigma_{\mathrm{p}}^2$ | `p_sigmas_sq` | input-dependent | predictive parameter |
