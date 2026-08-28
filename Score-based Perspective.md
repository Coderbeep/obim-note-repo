---
task-completed: true
task-priority: low
---

## Shift: From HVAEs to DDPMs
The evolution of deep generative modeling is characterized by a strategic departure from Hierarchical Variational Autoencoders (HVAEs) toward the dasdasdsadasssddcccccCmore robust framework of Denoising Diffusion Probabilidasdassstic Models (DDPMs). While HffVAEs established the principle of latent variable modeling through learned inference, they are historically plagued by optimization instabilities, specifically regarding the high-variance dxdŌgradients associated with deep, stochastic encoders. DDPMs mitigate these pathologies by re-conceptualizing the generative task: rather than attempting to learn a complex mapping from a latent prior to the data distribution in a single operation, the framework learns to incrementally reverse a predefined, non-learnable corruption process. This decomposition transforms a high-dimensional distribution-matching problem into a sequence of tractable, localized denoising subproblems.

The primary architectural differentiator involves the treatment of the "encoder." In HVAE regimes, the encoder $q_\theta(z|x)$ is a learnable neural network, introducing risks such as posterior collapse or disjoint latent manifolds. Conversely, DDPMs utilize a **fixed, non-learnable forward corruption process**, ensuring the trajectory from data to noise is analytically defined and stationary throughout training.

**HVAE Constraints vs. DDPM Solutions**

- **HVAE Constraint (Posterior Collapse):** Learnable encoders often fail to capture meaningful latent structure, causing the decoder to ignore the latent code $z$.
- **DDPM Solution:** The forward process is fixed by a predefined noise schedule, forcing the model to engage with the latent trajectory at every timestep $t$.
- **HVAE Constraint (Gradient Variance):** Backpropagating through multiple stochastic layers in deep hierarchies results in high-variance gradients.
- **DDPM Solution:** The objective is decomposed into independent denoising terms, allowing for more stable, likelihood-based optimization of a single time-conditioned network.

This architectural shift stabilizes the training objective and redefines the generative process as a systematic transport of probability mass, the mechanics of which are governed by the forward noising trajectory.

2. The Forward Noising Process: Markovian Transitions and Perturbation Kernels

The forward noising process provides the "ground truth" for the DDPM training objective. It defines a trajectory that systematically perturbs a sample from the unknown data distribution $p_{data}$ until it converges to a simple, tractable prior—typically a standard normal distribution $\mathcal{N}(0, \mathbf{I})$. This process creates the family of intermediate distributions that the generative (reverse) process must learn to approximate.

---

# EBMs and the Score-Based Perspective 

Energy-Based Models (EBMs) characterize probability distributions by associating a scalar energy value with every possible configuration of the data. Rather than directly modeling probability mass, an EBM learns to assign lower energy values to observed data configurations and higher energy values to unlikely ones.Definition: 

The Energy Function Let $E_\phi: \mathbb{R}^D \rightarrow \mathbb{R}$ be a differentiable scalar-valued function parameterized by a deep neural network with weights $\phi$. This function, known as the energy function, maps a high-dimensional input $x$ to a single real number, representing the "energy" of that state.

Conceptual Intuition The behavior of an EBM is best understood through the "energy landscape." Under the **Manifold Hypothesis**, high-dimensional data is assumed to lie on low-dimensional manifolds within the ambient space. In this context, the EBM effectively "carves" the manifold into the geometry of the function, where regions of low energy—referred to as "energy valleys"—align with the high-probability data manifolds. 

To transform a parameterized energy function into a mathematically valid probability density $p_\phi(x)$, the model must satisfy the requirement that the total volume under the density curve integrates to one. This is achieved by exponentiating the negative energy and normalizing the result.The formal density is defined as: $$p_\phi(x) = \frac{\exp(-E_\phi(x))}{Z_\phi}$$Where the normalizing constant $Z_\phi$, or the **partition function**, is defined as the integral of the unnormalized density over the entire domain $\mathbb{R}^D$: $$Z_\phi = \int_{\mathbb{R}^D} \exp(-E_\phi(x')) dx'$$
# The Intractability of $Z_\phi$

In high-dimensional spaces, $Z_\phi$ represents the total volume under the unnormalized density curve. Calculating this integral is generally intractable as it typically lacks a closed-form solution. Crucially, while $Z_\phi$ is a constant with respect to the input $x$,dadasdasdasd it remains a function of the parameters $\phi$. ConsequentlyŌ, when employing Maximum Likelihood Estimation (MLE), the gradient $\nabla_\phi \log p_\phi(x)$ does not eliminate $\nabla_\phi \log Z_\phi$, which makes is computationally prohibitative.

## Score function

The score-based perspective circumvents the partition function bottleneck by shifting the focus from the probability density itself to the score function. The score function is defined as the gradient of the log-density with respect to the input $x$: $\nabla_x \log p_\phi(x)$.The fundamental advantage of the score function is that it is independent of the partition function, as demonstrated by the following derivation:Express the log-density of the model: $$\log p_\phi(x) = \log \left( \frac{\exp(-E_\phi(x))}{Z_\phi} \right)$$ $$\log p_\phi(x) = -E_\phi(x) - \log Z_\phi$$ $$\nabla_x \log p_\phi(x) = \nabla_x (-E_\phi(x)) - \nabla_x (\log Z_\phi)$$Because the integral defining $Z_\phi$ is taken over the entire domain of $x'$, $Z_\phi$ is independent of the specific evaluation point $x$. Thus, $\nabla_x \log Z_\phi = 0$. Final Result: 
$$\text{Score}(x) = \nabla_x \log p_\phi(x) = -\nabla_x E_\phi(x)$$
By focusing on the score, the model bypasses the need to compute $Z_\phi$ entirely. The training and sampling procedures depend only on the gradient of the energy function, which is efficiently computed via standard backpropagation.


Score Matching replaces traditional probability fitting with a vector field alignment objective. The goal is to minimize the discrepancy between the model's learned score field and the true score field of the data distribution. This discrepancy is quantified by the Fisher Divergence:
$$D_F(p_{data} || p_\phi) = \mathbb{E}_{x \sim p_{data}} [ \|\nabla_x \log p_{data}(x) - \nabla_x \log p_\phi(x)\|_2^2 ]$$
In practice, the true data score $\nabla_x \log p_{data}(x)$ is unknown. To optimize this objective, researchers utilize techniques such as Denoising Score Matching or Hyvärinen’s trick (integration-by-parts) to eliminate the dependence on the unknown data score, resulting in a tractable surrogate loss.

---

Langevin dynamics is a type of Monte Carlo simulation. It uses simplified models and accounts for omitted degrees of freedon by the use of stochastic differential equations.

Following the score alone does not yield proper sampling. This is just optimization, as the idea is very similar to gradient descent. To get proper sampling of the scores, we add some nondeterministic noise - so we are drifting in the direction of high probability data, but at the same time add some random exploration part. 