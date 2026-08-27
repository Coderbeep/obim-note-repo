---
cssclasses:
  - justify
---
The forward process is a Markov chain, so at step $i$ the new state depends only on the immediately previous state $i-1$.

The forward chain is multi-step conceptually, but it can be sampled in one operation during training.

The $\alpha_i  = \sqrt{1 - \beta_i^2}$ is used as the multiplication factor, because otherwise the variance would grow at every step:
$$
x_i = x_{i-1} + \beta_i\epsilon_i
$$
so the $\alpha_i$ is reducing that effect. The coefficients satisfy the $\alpha_i^2 + \beta_i^2 = 1$ (one way to explain this is that thanks to this the lay on unit circle, so the operations only redistibute the budget between them).
Another way to explain is that multiplying random variable by some value makes the coefficient grow with square.


Langevin dynamics is a type of Monte Carlo simulation. It uses simplified models and accounts for omitted degrees of freedon by the use of stochastic differential equations.

Following the score alone does not yield proper sampling. This is just optimization, as the idea is very similar to gradient descent. To get proper sampling of the scores, we add some nondeterministic noise - so we are drifting in the direction of high probability data, but at the same time add some random exploration part. 

again a change

this is again a change