---
date: 2026-08-10
---
dasdasdasdas dasdasd asddjdjdjdjjdjddddddsdasdasdasdasds# Kullback-Leibler divergence
Measures the difference between two probability distributions. 
![](attachments/pasted-image-1786264396420-0-f8a9c943.png)
Here we use commonly called "forward" KL, which is basically $D_{KL}(p_{data}||p_{\phi})$ (standard in machine learning to call this way of the process with "forward").

- Forward KL encourages *mode covering*, so that minimizing forces the model to assign probability wherever the data has support (the other way - reverse KL - would be *mode seeking* concentrates on signel high probability mode). [link](https://hiroakih.me/kl-divergence.html)

In a sense, since the entropy of the data does not depend on the optimized model $\phi$, the formula can be split into two parts. This further indicates that minimizing KL <-> maximizing entropy of the model probabilities.

# Fisher Divergence
Similar concept used for the same purpose. Instead of comparing probability densities as they are, it uses **score functions**. Therefore KL compares $\operatorname{log}p(x)$ and $\operatorname{log}q(x)$ while the Fisher divergence compares their gradients. 

This approach is the basis for score matching, a method that learns the gradient of the log-density for generation.

## Definition

## Mathematical principle after it

- [x] Zrobienie analizy na nowych danych, spisanie wyników
- [x] W drugiej kolejności analiza na danych łączonych

# Other approaches
Family of $\text{f-divergence}$ models, where by changing the function $f$ we obtain many well-known divergences. Different divergences capture different geometric properties and influence the optimization process differently.

1. **Jensen-Shannon divergence**
   Symmetric and bounded relative of Kullback Leibler. The explicit form is the sum of two ways KL. Provides smooth and symmetric measure that balances both distributions and avoids these unbounded penalties of KL.
2. **Total variation**
   Captures the largest possible probability difference between the two given distributions.
   


# Remarks
1. This is the first time I hear about this *normalizing constant* problem. Especially hearing that it is the central problem that motivates the development of many different families of deep generative models.

---

# Deep generative models
1. Energy-Based Models