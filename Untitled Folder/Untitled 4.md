# Variational Autoencoder

Source: Chieh-Hsin Lai, Yang Song, Dongjun Kim, Yuki Mitsufuji, and Stefano Ermon, *The Principles of Diffusion Models*, Section 2.1, “Variational Autoencoder.”  
https://arxiv.org/abs/2510.21890

> [!info]
> **Guiding question:** How can we turn an autoencoder—which is good at reconstructing known examples—into a probabilistic model that can generate meaningful new examples?
 
A **Variational Autoencoder (VAE)** is a latent-variable generative model. It assumes that each observation $x$ was produced from an unobserved description $z$. It learns both:

- a **decoder**, which tells the generative story from $z$ to $x$;
- an **encoder**, which performs the reverse inference from an observed $x$ back to plausible values of $z$.

The two directions answer different questions:

$$
\underbrace{z\sim p(z)\longrightarrow x\sim p_\phi(x\mid z)}_{
\text{generation: hidden cause to observation}}
$$

$$
\underbrace{x\longrightarrow q_\theta(z\mid x)}_{
\text{inference: observation to plausible hidden causes}}.
$$

This distinction is the key to understanding the chapter. The assumed generative process runs from $z$ to $x$, but the training data contain only $x$. Therefore, learning must also solve the inverse problem: *what hidden code could have produced this observation?*

# From an Autoencoder to a Generative Model

## Ordinary autoencoder

A traditional autoencoder consists of two deterministic functions:

$$
x\xrightarrow{\text{encoder}}z
\xrightarrow{\text{decoder}}x'.
$$

The encoder compresses the input into a latent code, and the decoder reconstructs the input from that code. Training minimizes a reconstruction error such as

$$
\|x-x'\|_2^2.
$$

This can produce excellent reconstructions, but it does not necessarily produce a useful **latent distribution**. The encoder may place different examples in irregular, disconnected regions of latent space. A randomly chosen latent point may fall into an empty region that the decoder never encountered during training, producing a meaningless output.

An ordinary autoencoder therefore learns a compression system, not automatically a generative model.

## What the VAE changes

A VAE makes the latent representation probabilistic:

- the encoder outputs a distribution over $z$, rather than one fixed code;
- latent codes are regularized toward a simple prior, usually $\mathcal N(0,I)$;
- the decoder specifies a conditional probability distribution over possible observations.

The goal is to make latent space smooth and populated enough that a sample drawn from the prior can be decoded into realistic data.

![Figure 2.1 — probabilistic encoder and decoder](assets/vae-figure-2-1.png)

# The Generative Story: Decoder First

It is easiest to understand a VAE by beginning with the direction in which it generates data.
- d

$$

$$


## Observed and latent variables

- $x$ is an **observed variable**: the image, text, audio, or other data that we can see.
- $z$ is a **latent variable**: an unobserved description of factors that help explain $x$.

For an image, $z$ might encode properties such as object identity, pose, shape, color, lighting, or style. These meanings are intuitive examples; the model is not automatically guaranteed to organize individual coordinates of $z$ into human-interpretable concepts.

## Step 1: sample a latent code from the prior

The model begins with a simple distribution

$$
z\sim p(z),
\qquad
p(z)=\mathcal N(0,I)
$$

in the standard formulation.

The **prior** expresses which latent values are plausible before observing any particular $x$. A standard Gaussian is convenient because it is normalized, easy to sample, and has a simple density.

## Step 2: decode the latent code

The decoder defines

$$
p_\phi(x\mid z),
$$

where $\phi$ denotes the decoder-network parameters. This is not merely a deterministic function. It is a conditional distribution describing which observations are likely for a particular latent code.

Generation is therefore:

1. Draw $z\sim p(z)$.
2. Draw $x\sim p_\phi(x\mid z)$.

The decoder handles the difficult move from a compact description to a high-dimensional observation.

## Marginal likelihood of an observation

Because $z$ is hidden, the probability assigned to an observation must include every possible latent explanation:

$$
p_\phi(x)
=\int p_\phi(x\mid z)p(z)\,dz.
$$

Each term $p_\phi(x\mid z)p(z)$ asks:

> How plausible was latent code $z$ before seeing the data, and how well could that code generate this particular $x$?

The integral sums these contributions over all possible $z$.

Ideally, we would train the decoder by maximizing $\log p_\phi(x)$ for real data. For a nonlinear neural decoder, however, the integral over all latent values is normally intractable. This is the computational problem that motivates the encoder and the variational approximation.

# The Inference Story: Reasoning Backward

Training examples give us effects $x$, while their latent causes $z$ are unknown. We therefore ask the reverse question:

> Given this observation, which latent values could have generated it?

## Exact posterior

Bayes’ rule gives the desired posterior:

$$
p_\phi(z\mid x)
=\frac{p_\phi(x\mid z)p(z)}{p_\phi(x)}.
$$

The numerator combines:

- **likelihood** $p_\phi(x\mid z)$: how well $z$ explains $x$;
- **prior** $p(z)$: how plausible $z$ was initially.

The denominator

$$
p_\phi(x)=\int p_\phi(x\mid z)p(z)\,dz
$$

normalizes the posterior. Unfortunately, it is the same intractable integral encountered in maximum-likelihood training. Exact inference is therefore unavailable.

## Approximate posterior and encoder

The VAE introduces a tractable approximation

$$
q_\theta(z\mid x)\approx p_\phi(z\mid x),
$$

parameterized by an encoder network with parameters $\theta$.

The encoder is sometimes called an **inference network** because its purpose is to infer plausible hidden explanations of observed data. It is not necessarily the mathematical inverse of the decoder. It is a separate learned approximation to Bayesian inference.

The encoder outputs a distribution because one observation may have several plausible latent explanations. A blurry image, for example, may be compatible with several shapes, styles, or noise configurations. Returning only one code would hide this uncertainty.

## Why “analyzing from the end” makes sense

There is no contradiction between the two directions:

- The decoder describes how the model believes data are produced: $z\rightarrow x$.
- The encoder uses the produced result to infer its hidden explanation: $x\rightarrow z$.

This is an inverse problem, like observing symptoms and inferring a disease, or observing a finished object and inferring how it was made. The causal story runs forward; evidence-based reasoning runs backward.

During generation, the encoder is not required:

$$
z\sim p(z)\longrightarrow x\sim p_\phi(x\mid z).
$$

During training, it supplies latent explanations for the observations we possess:

$$
x\longrightarrow q_\theta(z\mid x) \longrightarrow z
\longrightarrow p_\phi(x\mid z)\longrightarrow x'.
$$

# Training with the ELBO

The ideal objective $\log p_\phi(x)$ is intractable. A VAE instead maximizes a computable lower bound called the **Evidence Lower Bound (ELBO)**:

$$
\log p_\phi(x)
\geq
\mathcal L_{\mathrm{ELBO}}(\theta,\phi;x).
$$

Its standard form is

$$
\mathcal L_{\mathrm{ELBO}}
=
\underbrace{
\mathbb E_{z\sim q_\theta(z\mid x)}
[\log p_\phi(x\mid z)]
}_{\text{reconstruction term}}
-
\underbrace{
D_{\mathrm{KL}}\!\left(q_\theta(z\mid x)\|p(z)\right)
}_{\text{latent regularization}}.
$$

The name can be decoded as follows:

- **Evidence** means the observed data $x$; $p_\phi(x)$ is also called the model evidence.
- **Lower bound** means the objective never exceeds $\log p_\phi(x)$.
- Maximizing the bound is a tractable substitute for maximizing the unavailable log-likelihood directly.

## Reconstruction term

$$
\mathbb E_{q_\theta(z\mid x)}[\log p_\phi(x\mid z)]
$$

rewards latent codes from which the decoder assigns high probability to the original observation. Informally:

> The code sampled for $x$ must preserve enough information to explain or reconstruct $x$.

Optimizing only this term would resemble an ordinary autoencoder. The encoder could assign every training example to an isolated region, obtaining good reconstruction without producing a sampleable latent space.

## Latent KL regularization

$$
D_{\mathrm{KL}}\!\left(q_\theta(z\mid x)\|p(z)\right)
$$

penalizes an encoded distribution that differs too much from the prior. This encourages encoded regions to remain organized around a common, simple latent distribution.

Informally:

> Encode each observation in a way that preserves its information, but do not place its code in an arbitrary remote corner of latent space.

The two terms create a tension:

- stronger reconstruction encourages $z$ to retain more information about $x$;
- stronger KL regularization makes latent space easier to sample but may remove useful information.

A functioning VAE must balance fidelity with latent-space organization.

## Deriving the ELBO with Jensen’s inequality

Insert the encoder distribution into the marginal likelihood by multiplying and dividing by the same quantity: 

$$
\begin{aligned}
\log p_\phi(x)
&=\log\int p_\phi(x,z)\,dz\\
&=\log\int q_\theta(z\mid x)
\frac{p_\phi(x,z)}{q_\theta(z\mid x)}\,dz\\
&=\log\mathbb E_{q_\theta(z\mid x)}
\left[\frac{p_\phi(x,z)}{q_\theta(z\mid x)}\right].
\end{aligned}
$$

Because $\log$ is concave, Jensen’s inequality gives

$$
\log\mathbb E[Y]\geq\mathbb E[\log Y].
$$

Therefore,

$$
\log p_\phi(x)
\geq
\mathbb E_{q_\theta(z\mid x)}
\left[
\log\frac{p_\phi(x,z)}{q_\theta(z\mid x)}
\right].
$$

Using $p_\phi(x,z)=p(z)p_\phi(x\mid z)$ and rearranging produces the reconstruction-minus-KL form of the ELBO.

## Why the bound becomes tight
The exact relationship is

$$
\log p_\phi(x)
-\mathcal L_{\mathrm{ELBO}}(\theta,\phi;x)
=D_{\mathrm{KL}}\!\left(
q_\theta(z\mid x)\|p_\phi(z\mid x)
\right).
$$

Because KL divergence is non-negative, the ELBO is indeed a lower bound. It equals the true log-likelihood exactly when

$$
q_\theta(z\mid x)=p_\phi(z\mid x)
$$

almost everywhere. The distance between the bound and the true objective is therefore the encoder’s **inference error**.

This identity also explains why the encoder matters even though it is not required for generation: a more accurate encoder gives a tighter training objective for the decoder.

# Joint-Distribution View of the ELBO

The chapter also describes the VAE using two joint distributions.

The **generative joint** is

$$
p_\phi(x,z)=p(z)p_\phi(x\mid z).
$$

It describes how the model generates both latent variables and observations.

The **inference joint** is

$$
q_\theta(x,z)=p_{\mathrm{data}}(x)q_\theta(z\mid x).
$$

It combines real observations with the latent codes assigned by the encoder.

Their divergence decomposes as

$$
\begin{aligned}
D_{\mathrm{KL}}(q_\theta(x,z)\|p_\phi(x,z))
&=D_{\mathrm{KL}}(p_{\mathrm{data}}(x)\|p_\phi(x))\\
&\quad+
\mathbb E_{p_{\mathrm{data}}(x)}
D_{\mathrm{KL}}\!\left(
q_\theta(z\mid x)\|p_\phi(z\mid x)
\right).
\end{aligned}
$$

The right-hand side contains:

1. **Modeling error:** how far the generated data distribution is from the real distribution.
2. **Inference error:** how far the encoder is from the true posterior of the decoder.

Since inference error is non-negative,

$$
D_{\mathrm{KL}}(p_{\mathrm{data}}\|p_\phi)
\leq
D_{\mathrm{KL}}(q_\theta(x,z)\|p_\phi(x,z)).
$$

Matching the full $(x,z)$ joint is a stronger requirement than matching $x$ alone. Two models might produce similar observations while organizing their hidden explanations very differently; the joint comparison exposes that mismatch.

# Gaussian VAE

A standard VAE uses Gaussian encoder and decoder distributions because they make sampling and loss computation tractable.

## Gaussian encoder

The encoder produces a mean vector and a diagonal variance vector:

$$
q_\theta(z\mid x)
=\mathcal N\!\left(
z;\mu_\theta(x),
\operatorname{diag}(\sigma_\theta^2(x))
\right).
$$

For latent dimension $d$:

- $\mu_\theta(x)\in\mathbb R^d$ locates the encoded example;
- $\sigma_\theta(x)\in\mathbb R_+^d$ describes uncertainty or spread along each latent coordinate.

The encoder network is deterministic in the sense that it outputs $\mu_\theta(x)$ and $\sigma_\theta(x)$ deterministically. The latent variable sampled from the resulting distribution is stochastic.

## Gaussian decoder

The decoder is commonly modeled as

$$
p_\phi(x\mid z)
=\mathcal N\!\left(x;\mu_\phi(z),\sigma_x^2I\right),
$$

where $\mu_\phi(z)$ is the decoder-network output and $\sigma_x^2$ is often fixed.

Under this assumption,

$$
\mathbb E_{q_\theta(z\mid x)}[\log p_\phi(x\mid z)]
=-
\frac{1}{2\sigma_x^2}
\mathbb E_{q_\theta(z\mid x)}
\left[\|x-\mu_\phi(z)\|_2^2\right]+C,
$$

where $C$ does not depend on the learnable parameters. Maximizing Gaussian reconstruction likelihood is therefore equivalent to minimizing mean squared reconstruction error, up to scaling and constants.

## Closed-form latent KL

For a standard normal prior $p(z)=\mathcal N(0,I)$ and diagonal Gaussian encoder, the regularization term is

$$
D_{\mathrm{KL}}(q_\theta(z\mid x)\|p(z))
=\frac12\sum_{j=1}^{d}
\left(
\mu_j(x)^2+\sigma_j(x)^2
-\log\sigma_j(x)^2-1
\right).
$$

This expression penalizes means far from zero and variances that differ strongly from one. It gives a direct, differentiable measure of disagreement with the Gaussian prior.

## Reparameterization trick

Sampling $z\sim q_\theta(z\mid x)$ appears to interrupt gradient propagation because sampling is random. In practice, the sample is rewritten as

$$
\epsilon\sim\mathcal N(0,I),
\qquad
z=\mu_\theta(x)+\sigma_\theta(x)\odot\epsilon.
$$

Randomness is isolated in $\epsilon$, while $z$ remains a differentiable function of $\mu_\theta(x)$ and $\sigma_\theta(x)$. This allows reconstruction gradients to train the encoder. This practical mechanism is called the **reparameterization trick**.

The resulting Gaussian-VAE loss can be read as

$$
\text{loss}
=\text{reconstruction error}
+\text{distance from the latent prior}.
$$

# Why Standard VAEs Often Produce Blurry Outputs

Assume a Gaussian decoder with mean $\mu(z)$ and fixed variance:

$$
p_{\mathrm{dec}}(x\mid z)
=\mathcal N(x;\mu(z),\sigma^2I).
$$

Its reconstruction objective is a squared-error problem:

$$
\min_\mu
\mathbb E_{p_{\mathrm{data}}(x)q_{\mathrm{enc}}(z\mid x)}
\left[\|x-\mu(z)\|_2^2\right].
$$

For a fixed $z$, the optimal squared-error prediction is the conditional mean:

$$
\mu^*(z)
=\mathbb E_{q_{\mathrm{enc}}(x\mid z)}[x].
$$


This becomes problematic when several distinct observations are mapped to overlapping regions of latent space. The same $z$ must then explain multiple possible outputs, so the decoder returns their average.

For example, suppose one latent region is compatible with two sharp images in which an edge appears in different positions. Pixel-wise averaging places partial intensity at both positions. The result is not either valid sharp image; it looks blurred.

The problem is therefore not simply that the network lacks capacity. Under a Gaussian likelihood with squared-error training, the mathematically optimal answer to unresolved multimodal uncertainty is the mean of the possibilities.

# Hierarchical Variational Autoencoders

A standard VAE uses a single latent layer. A **Hierarchical VAE (HVAE)** uses a sequence

$$
z_1,z_2,\ldots,z_L
$$

to represent structure at several levels of abstraction.

![Figure 2.2 — hierarchical VAE computation graph](assets/hvae-figure-2-2.png)

## Top-down generative model

Generation begins with the top-level latent $z_L$ and proceeds downward:

$$
z_L\rightarrow z_{L-1}\rightarrow\cdots
\rightarrow z_1\rightarrow x.
$$

The joint model factorizes as

$$
p_\phi(x,z_{1:L})
=p_\phi(x\mid z_1)
\prod_{i=2}^{L}p_\phi(z_{i-1}\mid z_i)
p(z_L).
$$

The intended interpretation is coarse-to-fine generation:

- upper latent levels describe broad, abstract structure;
- lower levels add progressively finer information;
- the final decoder produces the observation.

The marginal data distribution still integrates out every hidden level:

$$
p_{\mathrm{HVAE}}(x)
=\int p_\phi(x,z_{1:L})\,dz_{1:L}.
$$

## Bottom-up inference model

The inference network mirrors this structure in the opposite direction:

$$
x\rightarrow z_1\rightarrow z_2\rightarrow\cdots\rightarrow z_L.
$$

A common factorization is

$$
q_\theta(z_{1:L}\mid x)
=q_\theta(z_1\mid x)
\prod_{i=2}^{L}q_\theta(z_i\mid z_{i-1}).
$$

Again, this is backward inference rather than backward causation. The encoder begins with an observed result and progressively infers its hidden explanations.

## Hierarchical ELBO

Jensen’s inequality gives the same general variational objective:

$$
\mathcal L_{\mathrm{ELBO}}
=\mathbb E_{q_\theta(z_{1:L}\mid x)}
\left[
\log\frac{p_\phi(x,z_{1:L})}
{q_\theta(z_{1:L}\mid x)}
\right].
$$

After inserting the factorizations, the objective contains:

- a reconstruction term at the observation level;
- matching terms between adjacent latent layers;
- a top-level KL term that aligns $q_\theta(z_L\mid z_{L-1})$ with $p(z_L)$.

The important change is structural: several stochastic latent variables cooperate to build the observation progressively.

# Why Deeper Networks Alone Are Not Equivalent to a Hierarchy

Making the encoder and decoder networks deeper does not necessarily solve the limitations of a flat VAE.

## The posterior family may still be too simple

In a standard VAE,

$$
q_\theta(z\mid x)
=\mathcal N\!\left(
z;\mu_\theta(x),\operatorname{diag}(\sigma_\theta^2(x))
\right).
$$

For every fixed $x$, this remains one unimodal, axis-aligned Gaussian regardless of how deep the network producing $\mu_\theta$ and $\sigma_\theta$ becomes.

A deeper network can estimate the parameters of that Gaussian more accurately, but it does not change the family of distributions available. If the true posterior $p_\phi(z\mid x)$ has several separated modes, one diagonal Gaussian cannot represent it. The approximation remains loose, and so does the ELBO.

This is the difference between:

- increasing the complexity of a function that chooses distribution parameters;
- increasing the expressiveness of the distribution family itself.

## Posterior collapse

A powerful decoder may learn to model the data while ignoring $z$. The encoder then gains nothing by storing information about $x$, but it still pays the KL penalty for deviating from the prior. A convenient solution becomes

$$
q_\theta(z\mid x)=p(z).
$$

Now the latent distribution is identical for every observation. Consequently,

$$
I_q(x;z)=0,
$$

meaning that $z$ carries no information about $x$.

The average ELBO can be written as

$$
\begin{aligned}
\mathbb E_{p_{\mathrm{data}}(x)}[\mathcal L_{\mathrm{ELBO}}(x)]
&=\mathbb E_{p_{\mathrm{data}}(x)q_\theta(z\mid x)}
[\log p_\phi(x\mid z)]\\
&\quad-I_q(x;z)
-D_{\mathrm{KL}}(q_\theta(z)\|p(z)),
\end{aligned}
$$

where the **aggregated posterior** is

$$
q_\theta(z)
=\int p_{\mathrm{data}}(x)q_\theta(z\mid x)\,dx.
$$

This decomposition exposes the problem: encoding data-dependent information increases $I_q(x;z)$, which contributes a cost. If the decoder can reconstruct or model data without that information, optimization may prefer to set the information to zero.

Consequences of posterior collapse include:

- the learned code contains no useful data-dependent structure;
- changing $z$ has little or no effect on generated samples;
- controllable generation through latent-space manipulation fails.

Simply making the networks deeper does not remove this solution.

# What the Hierarchy Changes—and What It Does Not Solve

An HVAE introduces stochastic structure between latent levels, not merely more deterministic layers. Neighboring latent variables are explicitly coupled by conditional distributions. This supports progressive, coarse-to-fine generation and can represent richer dependencies.

However, HVAEs remain difficult to train:

- the encoder and decoder must be learned jointly;
- lower latent layers may already provide enough information to reconstruct $x$;
- higher latent variables may receive weak or indirect gradients;
- expressive lower conditionals can suppress the usefulness of upper levels;
- several reconstruction and KL-like terms must be balanced.

These problems motivate the next section’s connection to diffusion models. A diffusion model also uses a long hierarchy of latent states, but it makes one decisive simplification:

> The forward encoder is fixed as a known noising process, and learning focuses on the reverse denoising process.

This avoids jointly discovering both directions of a deep hierarchy. The model is told exactly how data become noise and learns only how to reverse that corruption.

# Jargon Translation

| Term                                | Plain-language meaning                                                  |
| ----------------------------------- | ----------------------------------------------------------------------- |
| **Observed variable $x$**           | The data we possess                                                     |
| **Latent variable $z$**             | An unobserved explanation or compact description                        |
| **Prior $p(asdz)$**                 | Plausible latasdent values before observing $x$                         |
| **Likelihood $p_\phi(x\mid z)$**    | How well a ldasdatent value could generate an observation               |
| **Marginal likelihood $p_\phi(x)$** | Total probability of $x$ after considering every possible $z$d          |
| **Posterior $p_\phi(z\mid x)$**     | Plausible latent explanations after observing $x$                       |
| **Inference**                       | Reasoning from an observation back to hidden variables                  |
| **Encoder $q_\theta(z\mid x)$**     | A learned approximation to posterior inference                          |
| **Decoder $p_\phi(x\mid z)$**       | The generative mechanism from a latent code to data                     |
| **Variational approximation**       | Replacing a difficult distribution with a manageable learned one        |
| **ELBO**                            | A computable lower bound used instead of the intractable log-likelihood |
| **Reconstruction term**             | Reward for preserving enough information to explain $x$                 |
| **KL regularization**               | Pressure to keep encoded distributions compatible with the prior        |
| **Inference gap**                   | Difference between the ELBO and the true log-likelihood                 |
| **Posterior collapse**              | Failure mode in which the decoder ignores $z$                           |
| **Hierarchical VAE**                | A VAE                                                                   |

 that builds data through several stochastic latent levels         |
