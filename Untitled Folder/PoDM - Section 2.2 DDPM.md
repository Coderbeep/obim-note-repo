---
cssclasses:
  - justify
---

# Section 2.2 — Variational Perspective: DDPM

> [!info]
> **Guiding question.** How can we learn to generate complicated data by reversing a simple, fixed process that gradually turns data into Gaussian noise?

# 1. The central idea

## 1.1 DDPM as a hierarchical generative model

A **Denoising Diffusion Probabilistic Model**, or DDPM, can be understood as a special kind of Hierarchical Variational Autoencoder. The hierarchy is
$$
x_0 \longrightarrow x_1 \longrightarrow \cdots \longrightarrow x_L,
$$

where:
- the clean data sample is represented by
$$
x_0 \sim p_{\mathrm{data}};
$$

- every subsequent state is a noisier version of the previous state;
- the final state is designed to be approximately standard Gaussian noise:

$$
x_L \approx \mathcal{N}(0,I).
$$

The intermediate variables have the same dimensionality as the data. They are not compressed latent codes in the usual VAE sense. Instead, they represent the data at different noise levels.

## 1.2 The two directions

### 1.2.1 Forward direction: fixed noising
$$
x_0
\longrightarrow
x_1
\longrightarrow
\cdots
\longrightarrow
x_L.
$$
The forward process starts with real data and repeatedly adds Gaussian noise to it. Contains no trainable parameters, so acts like a fixed stochastic encoder.

### 1.2.2 Reverse direction: learned denoising
$$
x_L
\longrightarrow
x_{L-1}
\longrightarrow
\cdots
\longrightarrow
x_
0.
$$
The reverse process starts with Gaussian noise, repeatedly removes small amounts of it, acting like a hierarchical decoder. The main advantage is that the network never has to generate an entire sample in one step. It only has to solve a sequence of easier local denoising problems.

## 1.3 Relationship to an HVAE

A conventional HVAE learns both:

1. an encoder moving upward through the latent hierarchy;
2. a decoder moving downward through the hierarchy.

A DDPM fixes the upward process and learns only the downward process.

This removes an important source of instability. The meanings of the intermediate levels cannot drift during training because the noise levels are specified in advance.

---

# 2. The forward process

## 2.1 One noising step

For each timestep, choose a noise level

$$
\beta_i \in (0,1).
$$

The book defines the corresponding signal-retention coefficient as

$$
\alpha_i := \sqrt{1-\beta_i^2}.
$$

Consequently,

$$
\alpha_i^2+\beta_i^2=1.
$$

The forward transition kernel is

$$
p(x_i\mid x_{i-1})
=
\mathcal{N}
\left(
x_i;
\alpha_i x_{i-1},
\beta_i^2I
\right).
$$

Equivalently, one may sample the transition using

$$
x_i
=
\alpha_i x_{i-1}
+
\beta_i\epsilon_i,
\qquad
\epsilon_i\sim\mathcal{N}(0,I).
$$

### 2.1.1 Interpretation

Each step performs two operations:

1. shrink the existing signal by multiplying it by the coefficient

$$
\alpha_i;
$$

2. add fresh Gaussian noise with scale

$$
\beta_i.
$$

The identity

$$
\alpha_i^2+\beta_i^2=1
$$

keeps the variance controlled. Signal variance is removed at the same time that noise variance is introduced.

## 2.2 The noise schedule

The sequence

$$
\{\beta_i\}_{i=1}^{L}
$$

is called the **noise schedule**.

It determines how quickly information is destroyed.

- Small values produce gentle corruption.
- Large values produce aggressive corruption.
- Many small steps make individual reverse transitions easier to approximate.
- Fewer large steps make sampling faster but make each reverse transition more complicated.

The book assumes a predetermined, typically increasing schedule. Later timesteps therefore contain progressively less information about the original sample.

## 2.3 Directly sampling an arbitrary noise level

Define the cumulative signal coefficient 

$$
\bar{\alpha}_i
:=
\prod_{k=1}^{i}\alpha_k
=
\prod_{k=1}^{i}\sqrt{1-\beta_k^2}.
$$

Repeated application of the forward transitions gives the perturbation kernel

$$
p_i(x_i\mid x_0)
=
\mathcal{N}
\left(
x_i;
\bar{\alpha}_i x_0,
(1-\bar{\alpha}_i^2)I
\right).
$$

Therefore, an arbitrary noisy state can be generated directly:

$$
x_i
=
\bar{\alpha}_i x_0
+
\sqrt{1-\bar{\alpha}_i^2}\,\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
$$

This is one of the most important computational properties of DDPM.

Training does not require simulating all preceding states. To train at level number

$$
i,
$$

we can sample clean data, sample Gaussian noise, and construct the corresponding noisy input in one operation.

## 2.4 Why the variance is exactly the stated value

Suppose that, after several steps, the noisy state has the form

$$
x_{i-1}
=
\bar{\alpha}_{i-1}x_0
+
\sqrt{1-\bar{\alpha}_{i-1}^2}\,\bar{\epsilon}.
$$

Applying one additional transition gives

$$
x_i
=
\alpha_i\bar{\alpha}_{i-1}x_0
+
\alpha_i\sqrt{1-\bar{\alpha}_{i-1}^2}\,\bar{\epsilon}
+
\beta_i\epsilon_i.
$$

The signal coefficient becomes

$$
\alpha_i\bar{\alpha}_{i-1}
=
\bar{\alpha}_i.
$$

Because the two noise terms are independent, their variances add:

$$
\alpha_i^2(1-\bar{\alpha}_{i-1}^2)+\beta_i^2.
$$

Using

$$
\alpha_i^2+\beta_i^2=1
$$

and

$$
\bar{\alpha}_i^2
=
\alpha_i^2\bar{\alpha}_{i-1}^2,
$$

we obtain

$$
\alpha_i^2(1-\bar{\alpha}_{i-1}^2)+\beta_i^2
=
1-\bar{\alpha}_i^2.
$$

Thus the Gaussian form is preserved through the entire chain.

## 2.5 Convergence toward the prior

If the schedule destroys enough signal, then

$$
\bar{\alpha}_L\approx 0.
$$

The forward marginal becomes

$$
p_L(x_L\mid x_0)
\approx
\mathcal{N}(0,I).
$$

The dependence on the original sample disappears, motivating the prior

$$
p_{\mathrm{prior}}
:=
\mathcal{N}(0,I).
$$

This prior is convenient because it can be sampled without knowing anything about the data distribution.

---

# 3. The reverse-process problem

## 3.1 What generation requires

Generation begins with

$$
x_L\sim p_{\mathrm{prior}}
$$

and repeatedly samples

$$
x_{i-1}\sim p_\phi(x_{i-1}\mid x_i).
$$

Ideally, the learned transition would equal the true reverse transition:

$$
p_\phi(x_{i-1}\mid x_i)
\approx
p(x_{i-1}\mid x_i).
$$

The natural objective is therefore

$$
\mathbb{E}_{p_i(x_i)}
\left[
D_{\mathrm{KL}}
\left(
p(x_{i-1}\mid x_i)
\;\|\;
p_\phi(x_{i-1}\mid x_i)
\right)
\right].
$$

## 3.2 Why the true reverse transition is intractable

Bayes' rule gives

$$
p(x_{i-1}\mid x_i)
=
p(x_i\mid x_{i-1})
\frac{p_{i-1}(x_{i-1})}{p_i(x_i)}.
$$

The forward transition is known, but the marginals are

$$
p_i(x_i)
=
\int
p_i(x_i\mid x_0)
p_{\mathrm{data}}(x_0)
\,dx_0.
$$

The underlying density

$$
p_{\mathrm{data}}(x_0)
$$

is not known analytically. We only possess samples from it. Consequently, the marginal densities and their ratio cannot normally be evaluated exactly.

## 3.3 The multimodality problem

A single noisy observation can be compatible with many possible clean samples.

For example, a highly corrupted image may plausibly have originated from several different objects. The true reverse transition averages over all possible clean origins:

$$
p(x_{i-1}\mid x_i)
=
\int
p(x_{i-1}\mid x_i,x_0)
p(x_0\mid x_i)
\,dx_0.
$$

This is generally a mixture distribution and may be multimodal.

Its mean can even lie between meaningful modes. A direct mean prediction may then correspond to no realistic sample—much like averaging two distinct images can produce a blurry image.

---

# 4. The conditioning trick

## 4.1 Condition on the known training sample

During training, the clean source sample is known. Instead of immediately trying to calculate

$$
p(x_{i-1}\mid x_i),
$$

DDPM uses

$$
p(x_{i-1}\mid x_i,x_0).
$$

Bayes' rule gives

$$
p(x_{i-1}\mid x_i,x_0)
=
p(x_i\mid x_{i-1})
\frac{p(x_{i-1}\mid x_0)}
     {p(x_i\mid x_0)}.
$$

Every distribution on the right is known from the fixed forward process.

## 4.2 Why conditioning makes the target tractable

Two properties are doing the work.

### 4.2.1 Markov property

Once the immediately preceding state is known, the next state does not additionally depend on the original clean sample:

$$
p(x_i\mid x_{i-1},x_0)
=
p(x_i\mid x_{i-1}).
$$

### 4.2.2 Gaussian closure

The three relevant distributions are Gaussian:

$$
p(x_i\mid x_{i-1}),
$$

$$
p(x_{i-1}\mid x_0),
$$

and

$$
p(x_i\mid x_0).
$$

A Gaussian prior combined with a linear-Gaussian observation model produces a Gaussian posterior. Therefore,

$$
p(x_{i-1}\mid x_i,x_0)
$$

has a closed-form mean and variance.

## 4.3 Equivalence of marginal and conditional training

The book's key result is

$$
\begin{aligned}
&
\mathbb{E}_{p_i(x_i)}
\left[
D_{\mathrm{KL}}
\left(
p(x_{i-1}\mid x_i)
\;\|\;
p_\phi(x_{i-1}\mid x_i)
\right)
\right]
\\
&=
\mathbb{E}_{p_{\mathrm{data}}(x_0)}
\mathbb{E}_{p(x_i\mid x_0)}
\left[
D_{\mathrm{KL}}
\left(
p(x_{i-1}\mid x_i,x_0)
\;\|\;
p_\phi(x_{i-1}\mid x_i)
\right)
\right]
+
C,
\end{aligned}
$$

where

$$
C
$$

does not depend on the model parameters.

The two objectives can differ numerically, but they have the same parameter-dependent part and therefore the same optimizer.

## 4.4 Intuition for the equivalence theorem

The conditional target varies with the clean sample, but the model receives only the noisy state and the timestep:

$$
p_\phi(x_{i-1}\mid x_i).
$$

It cannot memorize a separate output for every hidden clean origin. When the conditional losses are averaged over all clean samples compatible with a particular noisy state, the best model recovers their posterior-weighted mixture:

$$
p^*(x_{i-1}\mid x_i)
=
\mathbb{E}_{p(x_0\mid x_i)}
\left[
p(x_{i-1}\mid x_i,x_0)
\right].
$$

By the law of total probability,

$$
p^*(x_{i-1}\mid x_i)
=
p(x_{i-1}\mid x_i).
$$

Thus a tractable conditional target can be used to learn the intractable marginal reverse kernel.

## 4.5 The closed-form reverse conditional

The reverse conditional is

$$
p(x_{i-1}\mid x_i,x_0)
=
\mathcal{N}
\left(
x_{i-1};
\mu(x_i,x_0,i),
\sigma^2(i)I
\right),
$$

with mean

$$
\mu(x_i,x_0,i)
=
\frac{\bar{\alpha}_{i-1}\beta_i^2}
     {1-\bar{\alpha}_i^2}
x_0
+
\frac{(1-\bar{\alpha}_{i-1}^2)\alpha_i}
     {1-\bar{\alpha}_i^2}
x_i
$$

and variance

$$
\sigma^2(i)
=
\frac{1-\bar{\alpha}_{i-1}^2}
     {1-\bar{\alpha}_i^2}
\beta_i^2.
$$

## 4.6 Meaning of the posterior mean

The posterior mean is a weighted combination of:

1. the clean source sample;
2. the currently observed noisy sample.

At low noise, the current state is highly informative, so it receives substantial weight.

At high noise, the clean source supplied during training becomes more important for specifying which reverse target should be used.

## 4.7 The first-step edge case

Using the convention

$$
\bar{\alpha}_0=1,
$$

the posterior variance at the first reverse step becomes

$$
\sigma^2(1)=0.
$$

This is one reason why the main diffusion KL sum begins at

$$
i=2.
$$

The final transition from the first noisy state to data is handled separately as a reconstruction term.

---

# 5. Modeling the reverse transition

## 5.1 Gaussian model

DDPM models each reverse transition as

$$
p_\phi(x_{i-1}\mid x_i)
=
\mathcal{N}
\left(
x_{i-1};
\mu_\phi(x_i,i),
\sigma^2(i)I
\right).
$$

The neural network predicts the mean, while Section 2.2 fixes the variance to the analytical posterior variance.

The timestep must be provided because the same numerical input can require very different denoising behavior at different noise levels.

## 5.2 Matching all hierarchy levels

The conditional diffusion objective for one clean sample is

$$
\mathcal{L}_{\mathrm{diffusion}}(x_0;\phi)
=
\sum_{i=2}^{L}
\mathbb{E}_{p(x_i\mid x_0)}
\left[
D_{\mathrm{KL}}
\left(
p(x_{i-1}\mid x_i,x_0)
\;\|\;
p_\phi(x_{i-1}\mid x_i)
\right)
\right].
$$

Each summand trains one level of the reverse hierarchy.

## 5.3 Gaussian KL becomes weighted regression

Both distributions are Gaussian and use the same covariance. Their KL divergence therefore reduces, up to a parameter-independent constant, to squared error between their means:

$$
\mathcal{L}_{\mathrm{diffusion}}(x_0;\phi)
=
\sum_{i=2}^{L}
\frac{1}{2\sigma^2(i)}
\mathbb{E}_{p(x_i\mid x_0)}
\left[
\left\|
\mu_\phi(x_i,i)
-
\mu(x_i,x_0,i)
\right\|_2^2
\right]
+
C.
$$

Averaging over real data gives

$$
\mathcal{L}_{\mathrm{DDPM}}(\phi)
=
\sum_{i=2}^{L}
\frac{1}{2\sigma^2(i)}
\mathbb{E}_{x_0\sim p_{\mathrm{data}}}
\mathbb{E}_{p(x_i\mid x_0)}
\left[
\left\|
\mu_\phi(x_i,i)
-
\mu(x_i,x_0,i)
\right\|_2^2
\right].
$$

The apparently difficult task of learning an entire reverse probability distribution has become a supervised regression problem.

---

# 6. Practical prediction parameterizations

## 6.1 Why not predict the reverse mean directly?

The network could directly predict

$$
\mu_\phi(x_i,i).
$$

In practice, it is often more convenient to predict an interpretable quantity from which the mean can be reconstructed.

The two parameterizations introduced in Section 2.2 are:

1. noise prediction;
2. clean-data prediction.
dddddddddddddddddddddddddddddddddddd
---

## 6.2 Noise prediction

### 6.2.1 Forward construction

A training input is constructed as

$$
x_i
=
\bar{\alpha}_i x_0
+
\sqrt{1-\bar{\alpha}_i^2}\,\epsilon,
\qquad
\epsilon\sim\mathcal{N}(0,I).
$$

The exact posterior mean can be rewritten as

$$
\mu(x_i,x_0,i)
=
\frac{1}{\alpha_i}
\left(
x_i
-
\frac{1-\alpha_i^2}
     {\sqrt{1-\bar{\alpha}_i^2}}
\epsilon
\right).
$$

This motivates a neural network

$$
\epsilon_\phi(x_i,i)
$$

that estimates the injected noise.

The model mean is then defined by

$$
\mu_\phi(x_i,i)
=
\frac{1}{\alpha_i}
\left(
x_i
-
\frac{1-\alpha_i^2}
     {\sqrt{1-\bar{\alpha}_i^2}}
\epsilon_\phi(x_i,i)
\right).
$$

### 6.2.2 Mean error becomes noise error

Because the exact and learned means have the same algebraic form,

$$
\left\|
\mu_\phi(x_i,i)
-
\mu(x_i,x_0,i)
\right\|_2^2
$$

is proportional to

$$
\left\|
\epsilon_\phi(x_i,i)-\epsilon
\right\|_2^2.
$$

More explicitly,

$$
\left\|
\mu_\phi-\mu
\right\|_2^2
=
\frac{(1-\alpha_i^2)^2}
     {\alpha_i^2(1-\bar{\alpha}_i^2)}
\left\|
\epsilon_\phi-\epsilon
\right\|_2^2.
$$

Thus mean prediction and noise prediction are reparameterizations of the same underlying reverse model.

### 6.2.3 Simplified DDPM loss

In practice, the timestep-dependent weighting is often omitted:

$$
\mathcal{L}_{\mathrm{simple}}(\phi)
=
\mathbb{E}_{i}
\mathbb{E}_{x_0\sim p_{\mathrm{data}}}
\mathbb{E}_{\epsilon\sim\mathcal{N}(0,I)}
\left[
\left\|
\epsilon_\phi(x_i,i)-\epsilon
\right\|_2^2
\right].
$$

The noisy input is always constructed using

$$
x_i
=
\bar{\alpha}_i x_0
+
\sqrt{1-\bar{\alpha}_i^2}\,\epsilon.
$$

### 6.2.4 Intuition: the noise detective

The network sees:

- a corrupted sample;
- the level of corruption.

Its task is to identify the Gaussian component that explains the corruption. Once that component has been estimated, the reverse mean can move the sample toward cleaner data.

### 6.2.5 Optimal noise predictor

Squared-error regression produces a conditional expectation. Therefore, the population-optimal predictor is

$$
\epsilon^*(x_i,i)
=
\mathbb{E}
\left[
\epsilon\mid x_i
\right].
$$

The network does not generally recover the exact noise realization. A noisy state may be compatible with several clean origins and several noise realizations. It predicts their conditional average.

---

## 6.3 Clean-data prediction

Instead of predicting noise, a neural network may predict the original clean sample:

$$
x_\phi(x_i,i).
$$

Substituting this estimate into the analytical posterior mean gives

$$
\mu_\phi(x_i,i)
=
\frac{\bar{\alpha}_{i-1}\beta_i^2}
     {1-\bar{\alpha}_i^2}
x_\phi(x_i,i)
+
\frac{(1-\bar{\alpha}_{i-1}^2)\alpha_i}
     {1-\bar{\alpha}_i^2}
x_i.
$$

The corresponding regression objective has the form

$$
\mathbb{E}_{i,x_0,\epsilon}
\left[
\omega_i
\left\|
x_\phi(x_i,i)-x_0
\right\|_2^2
\right],
$$

where the weight depends only on the timestep.

The population-optimal clean predictor is

$$
x^*(x_i,i)
=
\mathbb{E}
\left[
x_0\mid x_i
\right].
$$

## 6.4 Equivalence of noise and clean prediction

The two predictions are connected by the forward equation:

$$
x_i
=
\bar{\alpha}_i x_\phi(x_i,i)
+
\sqrt{1-\bar{\alpha}_i^2}\,
\epsilon_\phi(x_i,i).
$$

Solving for the clean prediction gives

$$
x_\phi(x_i,i)
=
\frac{
x_i
-
\sqrt{1-\bar{\alpha}_i^2}\,
\epsilon_\phi(x_i,i)
}{
\bar{\alpha}_i
}.
$$

Solving for the noise prediction gives

$$
\epsilon_\phi(x_i,i)
=
\frac{
x_i-\bar{\alpha}_i x_\phi(x_i,i)
}{
\sqrt{1-\bar{\alpha}_i^2}
}.
$$

They encode the same information when transformed consistently.

## 6.5 Why a one-step clean prediction may look blurry

The optimal squared-error clean predictor is a conditional mean:

$$
\mathbb{E}
\left[
x_0\mid x_i
\right].
$$

At high noise levels, several substantially different clean samples may explain the same input. Their mean can average incompatible structures and appear blurry.

DDPM does not rely on one high-noise clean prediction as its final output. It repeatedly denoises and resamples across many levels, allowing structure and detail to emerge progressively.

---

# 7. DDPM's variational lower bound

## 7.1 Joint generative model

The learned reverse chain defines

$$
p_\phi(x_0,x_{1:L})
=
p_\phi(x_0\mid x_1)
\left[
\prod_{i=2}^{L}
p_\phi(x_{i-1}\mid x_i)
\right]
p_{\mathrm{prior}}(x_L).
$$

The data likelihood is obtained by integrating out every noisy latent state:

$$
p_\phi(x_0)
=
\int
p_\phi(x_0,x_{1:L})
\,dx_{1:L}.
$$

## 7.2 Negative ELBO decomposition

The negative log-likelihood is bounded by

$$
-\log p_\phi(x_0)
\leq
-\mathcal{L}_{\mathrm{ELBO}}(x_0;\phi).
$$

The negative ELBO decomposes as

$$
-\mathcal{L}_{\mathrm{ELBO}}
=
\mathcal{L}_{\mathrm{prior}}
+
\mathcal{L}_{\mathrm{recon}}
+
\mathcal{L}_{\mathrm{diffusion}}.
$$

## 7.3 Prior-matching term

$$
\mathcal{L}_{\mathrm{prior}}(x_0)
=
D_{\mathrm{KL}}
\left(
p(x_L\mid x_0)
\;\|\;
p_{\mathrm{prior}}(x_L)
\right).
$$

This measures whether the final forward state is sufficiently close to the chosen Gaussian prior.

With an appropriate schedule and enough noising,

$$
p(x_L\mid x_0)
\approx
p_{\mathrm{prior}}(x_L),
$$

so this term becomes small and does not depend on the learned reverse network.

## 7.4 Reconstruction term

$$
\mathcal{L}_{\mathrm{recon}}(x_0;\phi)
=
\mathbb{E}_{p(x_1\mid x_0)}
\left[
-\log p_\phi(x_0\mid x_1)
\right].
$$

This is the final step from a slightly noisy state back to observable data.

It is separated from the other reverse transitions because the analytical posterior variance collapses at the final step and because the output distribution may require a data-specific likelihood model.

## 7.5 Diffusion term

$$
\mathcal{L}_{\mathrm{diffusion}}(x_0;\phi)
=
\sum_{i=2}^{L}
\mathbb{E}_{p(x_i\mid x_0)}
\left[
D_{\mathrm{KL}}
\left(
p(x_{i-1}\mid x_i,x_0)
\;\|\;
p_\phi(x_{i-1}\mid x_i)
\right)
\right].
$$

This term trains every intermediate reverse transition.

It is the sum of local matching problems distributed over noise levels.

## 7.6 Why this is still maximum-likelihood learning

The denoising loss may initially look like an informal regression objective. The ELBO shows that it is connected to probabilistic maximum-likelihood learning.

Minimizing the negative ELBO improves an upper bound on

$$
-\log p_\phi(x_0).
$$

Thus DDPM is simultaneously:

- a denoising model;
- a hierarchical latent-variable model;
- a variational generative model;
- an approximate maximum-likelihood model.

## 7.7 Data-processing interpretation

Let the complete noisy trajectory be treated as a latent variable:

$$
z=x_{1:L}.
$$

The forward joint distribution is

$$
p(x_0,x_{1:L})
=
p_{\mathrm{data}}(x_0)
\prod_{i=1}^{L}
p(x_i\mid x_{i-1}).
$$

The model joint distribution is the learned reverse chain. Matching the complete joint distributions is stronger than matching only their visible-data marginals:

$$
D_{\mathrm{KL}}
\left(
p_{\mathrm{data}}(x_0)
\;\|\;
p_\phi(x_0)
\right)
\leq
D_{\mathrm{KL}}
\left(
p(x_0,x_{1:L})
\;\|\;
p_\phi(x_0,x_{1:L})
\right).
$$

This explains why optimizing the trajectory-level variational objective controls the mismatch at the data level.

---

# 8. Training procedure

A single stochastic training iteration can be organized hierarchically.

## 8.1 Sample the clean target

$$
x_0\sim p_{\mathrm{data}}.
$$

## 8.2 Sample a noise level
ddsadasd
$$
i\sim \mathrm{Uniform}\{1,\ldots,L\}.
$$

Other timestep-sampling distributions are possible, but the simplified presentation uses uniform sampling.

## 8.3 Sample Gaussian noise

$$
\epsilon\sim\mathcal{N}(0,I).
$$

## 8.4 Construct the noisy input directly

$$
x_i
=
\bar{\alpha}_i x_0
+
\sqrt{1-\bar{\alpha}_i^2}\,\epsilon.
$$

## 8.5 Predict the noise

$$
\widehat{\epsilon}
=
\epsilon_\phi(x_i,i).
$$

## 8.6 Apply the regression loss

$$
\ell
=
\left\|
\widehat{\epsilon}-\epsilon
\right\|_2^2.
$$

## 8.7 Update the parameters

Use the gradient

$$
\nabla_\phi\ell
$$

in an optimizer step.

Because an arbitrary noise level can be sampled directly, training one example requires one network evaluation rather than simulating the full forward chain.

---

# 9. Sampling after training

## 9.1 Initialization

After training, freeze the network parameters and sample

$$
x_L\sim\mathcal{N}(0,I).
$$

## 9.2 Reverse update

For timesteps decreasing from the maximum level to the first level, use

$$
x_{i-1}
\leftarrow
\frac{1}{\alpha_i}
\left(
x_i
-
\frac{1-\alpha_i^2}
     {\sqrt{1-\bar{\alpha}_i^2}}
\epsilon_{\phi^*}(x_i,i)
\right)
+
\sigma(i)\epsilon_i,
$$

where

$$
\epsilon_i\sim\mathcal{N}(0,I).
$$

The first part is the predicted reverse mean:

$$
\mu_{\phi^*}(x_i,i)
=
\frac{1}{\alpha_i}
\left(
x_i
-
\frac{1-\alpha_i^2}
     {\sqrt{1-\bar{\alpha}_i^2}}
\epsilon_{\phi^*}(x_i,i)
\right).
$$

The second part restores the stochasticity required by the reverse transition:

$$
\sigma(i)\epsilon_i.
$$

At the final step, the variance defined in this section satisfies

$$
\sigma(1)=0,
$$

so no additional random noise is injected.

---

# 10. Denoise-then-re-noise interpretation

## 10.1 First estimate the clean sample

Convert the predicted noise into a clean-data estimate:

$$
x_{\phi^*}(x_i,i)
=
\frac{
x_i
-
\sqrt{1-\bar{\alpha}_i^2}\,
\epsilon_{\phi^*}(x_i,i)
}{
\bar{\alpha}_i
}.
$$

## 10.2 Then move to the next lower noise level

Define the posterior variance

$$
\widetilde{\beta}_i^2
=
\frac{
(1-\bar{\alpha}_{i-1}^2)(1-\alpha_i^2)
}{
1-\bar{\alpha}_i^2
}.
$$

Because

$$
1-\alpha_i^2=\beta_i^2,
$$

this is the same as

$$
\widetilde{\beta}_i^2
=
\frac{
1-\bar{\alpha}_{i-1}^2
}{
1-\bar{\alpha}_i^2
}
\beta_i^2.
$$

The update can be rewritten as

$$
\begin{aligned}
x_{i-1}
\leftarrow{}&
\bar{\alpha}_{i-1}
x_{\phi^*}(x_i,i)
\\
&+
\sqrt{
1-\bar{\alpha}_{i-1}^2-\widetilde{\beta}_i^2
}
\,
\epsilon_{\phi^*}(x_i,i)
+
\widetilde{\beta}_i\epsilon_i.
\end{aligned}
$$

The two noise contributions have total variance

$$
\left(
1-\bar{\alpha}_{i-1}^2-\widetilde{\beta}_i^2
\right)
+
\widetilde{\beta}_i^2
=
1-\bar{\alpha}_{i-1}^2.
$$

Therefore, the result has the correct noise-level structure for timestep

$$
i-1.
$$

## 10.3 Conceptual meaning

Each sampling step can be viewed as:

1. **Denoise:** estimate the clean signal hidden beneath the current noisy state.
2. **Re-noise:** corrupt that estimate again, but only to the smaller noise level required by the next state.

This is more precise than thinking that the model simply subtracts noise. It produces a sample that remains uncertain, but whose uncertainty is calibrated to the next level of the forward hierarchy.

## 10.4 Coarse-to-fine generation

At large noise levels, the state contains little information. Early reverse steps mainly determine broad, global structure.

At smaller noise levels, the state already contains substantial signal. Later reverse steps refine local structure and fine detail.

The hierarchy therefore behaves approximately as follows:

$$
\text{pure noise}
\longrightarrow
\text{global arrangement}
\longrightarrow
\text{object-level structure}
\longrightarrow
\text{local texture and detail}.
$$

---

# 11. Why DDPM sampling is slow

## 11.1 Sequential dependence

Each reverse state depends on the preceding result:

$$
x_L
\rightarrow
x_{L-1}
\rightarrow
\cdots
\rightarrow
x_0.
$$

The next network evaluation cannot begin until the previous state has been produced. The sampling process is therefore difficult to parallelize across timesteps.

With a chain of length

$$
L,
$$

generation requires approximately

$$
O(L)
$$

sequential neural-network evaluations.

## 11.2 Why many steps are used

The true marginal reverse transition

$$
p(x_{i-1}\mid x_i)
$$

may be multimodal or strongly non-Gaussian.

The DDPM model in this section approximates it using one Gaussian:

$$
p_\phi(x_{i-1}\mid x_i)
=
\mathcal{N}
\left(
\mu_\phi(x_i,i),
\sigma^2(i)I
\right).
$$

This approximation is most accurate when consecutive noise levels are close.

For small forward steps:

- little information is destroyed at once;
- the local reverse transition is closer to Gaussian;
- mean prediction is easier;
- approximation error is smaller.

For large forward steps:

- much more information is destroyed;
- many clean origins may explain the same noisy state;
- the reverse transition becomes more multimodal;
- a single Gaussian may be inadequate.

This creates the central DDPM tradeoff:

$$
\text{smaller steps}
\Rightarrow
\text{easier and more accurate transitions}
\Rightarrow
\text{more sequential evaluations},
$$

whereas

$$
\text{larger steps}
\Rightarrow
\text{faster sampling}
\Rightarrow
\text{harder and less Gaussian transitions}.
$$

The original DDPM formulation commonly uses roughly one thousand small denoising steps for this reason.

---

# 12. Dependency structure of the argument

The logic of Section 2.2 can be reconstructed as the following hierarchy.

## 12.1 Fixed Gaussian forward chain

The forward chain is chosen so that:

- transitions are easy to sample;
- arbitrary noise levels are available in closed form;
- the final distribution approaches a tractable prior;
- reverse conditionals become analytically manageable after conditioning.

## 12.2 Intractable marginal reversal

The desired reverse transition is unknown because it depends on marginals of the unknown data distribution.

## 12.3 Tractable conditional reversal

Conditioning on the clean training sample converts the target into a known Gaussian posterior.

## 12.4 Equivalence theorem

Averaging the conditional reverse-matching objective over clean samples has the same model-dependent component as matching the true marginal reverse transition.

## 12.5 Gaussian parameterization

Modeling each reverse transition as a Gaussian with fixed variance converts KL minimization into mean regression.

## 12.6 Prediction reparameterization

The reverse mean can be represented by predicting:

- the reverse mean itself;
- the injected noise;
- the original clean sample.

## 12.7 Variational interpretation

The sum of reverse-matching losses is part of an ELBO on the data likelihood.

## 12.8 Generative reversal

After training, Gaussian noise is transported back toward the data distribution through repeated denoise-and-re-noise operations.

---

# 13. Common conceptual mistakes

## 13.1 “The forward process learns how to encode data”

It does not. The forward process is completely fixed by the noise schedule.

## 13.2 “The model observes the clean sample during generation”

It does not. The clean sample is available only during training, where it defines a tractable conditional target.

During generation, the model receives only the current noisy state and the timestep.

## 13.3 “The network exactly recovers the noise”

Under squared-error training, the optimal output is a conditional expectation:

$$
\epsilon^*(x_i,i)
=
\mathbb{E}
\left[
\epsilon\mid x_i
\right].
$$

Exact recovery is impossible whenever the noisy state is compatible with multiple clean origins or noise realizations.

## 13.4 “The simplified noise loss is numerically identical to the ELBO”

It is not generally identical. The simplified loss drops timestep-dependent weighting.

The losses share the same ideal conditional-mean predictor under sufficient model capacity, but finite-capacity optimization can be affected by how timesteps are weighted.

## 13.5 “DDPM only removes noise”

A reverse step also injects controlled randomness. The more accurate interpretation is:

$$
\text{estimate clean data}
+
\text{restore the uncertainty appropriate to the next level}.
$$

## 13.6 “One large denoising step should be equivalent to many small ones”

A large reverse jump can be highly multimodal and non-Gaussian. A sequence of small steps keeps each local transition closer to the Gaussian family assumed by DDPM.

---

# 14. Questions for self-check

1. Why can a noisy state at any timestep be sampled without simulating all earlier timesteps?
2. Which part of the true reverse kernel is intractable?
3. Why does conditioning on the clean source sample turn the reverse target into a Gaussian?
4. Why does conditional reverse-kernel matching learn the marginal reverse kernel?
5. Why does Gaussian KL minimization reduce to weighted mean-squared error?
6. What is the difference between noise prediction and clean-data prediction?
7. Why is the optimal squared-error denoiser a conditional expectation?
8. Why can a high-noise clean prediction be blurry?
9. What roles do the prior, reconstruction, and diffusion terms play in the ELBO?
10. Why does using many small noise steps improve the Gaussian reverse approximation?
11. Why is training easily parallelized across samples while generation remains sequential?
12. In what precise sense is DDPM a hierarchical VAE with a fixed encoder?