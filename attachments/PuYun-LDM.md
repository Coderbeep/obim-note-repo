---
type: task
task-due: 2026-08-05
task-priority: low
tags: [ new ]
task-section: In Development
task-status: done
task-closed: 2026-08-27
---


# Model

What does the model generate?
PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

The VAE represents this residual in a compressed latent space:

Therefore, the VAE decoder produces a predicted weather increment, which is added to the latest state.

