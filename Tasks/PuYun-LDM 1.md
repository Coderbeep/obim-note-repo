---
type: task
task-due: 2026-08-13
task-priority: medium
tags: [ new, old ]
task-section: In Review
---


# Model

What does the model generate?
PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

The VAE represents this residual in a compressed latent space:

Therefore, the VAE decoder produces a predicted weather increment, which is added to the latest state.

