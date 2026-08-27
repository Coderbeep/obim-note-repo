---
task-completed: true
tags: []
task-due: 2026-08-05
---

asdPuYun-LDM performs high-resolution ensemble forecasting by generating the **next 6-hour weather change in latent space**. A causal 3D-MAE summarizes a five-state atmospheric history, a VAE represents weather-state differences, and a conditional diffusion transformer generates the next residual latent. The predicted state is appended to the history and the process is repeated autoregressively.

![](attachments/pasted-image-1785834736563-0-d034e50e.png)

The system contains three separately trained components:

```text
3D-MAE        = encodes recent temporal evolution
residual VAE  = compresses and decodes 6-hour weather changes
latent DiT    = generates the next residual latent
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```

## What does the model generate?

PuYun-LDM does not directly generate the complete next state. It generates its change relative to the current state:

$$
\Delta X_{t+1}=X_{t+1}-X_t
$$

The VAE represents this residual in a compressed latent space:

$$
z_{t+1}=E_{\mathrm{VAE}}\left(\Delta X_{t+1}\right)
$$

$$
\widehat X_{t+1}
=
X_t+D_{\mathrm{VAE}}\left(\widehat z_{t+1}\right)
$$

Therefore, the VAE decoder produces a predicted **weather increment**, which is added to the latest state.

## Temporal-conditioning path

PuYun-LDM uses a five-state historical window rather than only one current state:

$$
X_{t-4:t}
=
\left[X_{t-4},X_{t-3},X_{t-2},X_{t-1},X_t\right]
$$

The causal 3D-MAE encoder transforms this sequence into temporal features:

$$
\overline z_{t+1}
=
E_{\mathrm{3D}}\left(X_{t-4:t}\right)
$$

It is pretrained by masking the final state of a five-frame ERA5 sequence and reconstructing it from the preceding states. This prevents the encoder from merely copying individual frames and forces it to represent atmospheric evolution. The latest known residual is also encoded:

$$
z_t
=
E_{\mathrm{VAE}}\left(X_t-X_{t-1}\right)
$$

The diffusion model is conditioned on both sources:

$$
c_t
=
\left[\overline z_{t+1},z_t\right]
$$

Thus, the conditioning contains both a learned summary of the multi-state history and an explicit representation of the most recent 6-hour change.

## Target-diffusion path during training

ERA5 supplies the true next residual. Its VAE latent is corrupted with Gaussian noise:

$$
z'_{t+1}
=
z_{t+1}+\sigma\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I)
$$

The DiT learns to recover the clean next-residual latent:

$$
D_\theta\left(z'_{t+1};c_t,\sigma\right)
\approx
z_{t+1}
$$

The noisy target, temporal condition, and previous-residual latent are concatenated and processed with a 3D DiT using temporal and spatial rotary position embeddings.

## Inference and rollout

At inference, the actual next residual is unknown and its latent is replaced by Gaussian noise:

```text
five known states → 3D-MAE ───────────────┐
latest known change → residual VAE ───────┼→ conditioning
Gaussian noise ───────────────────────────┘
                                ↓
                         25 EDM denoising steps
                                ↓
                    predicted next-residual latent
                                ↓
                 VAE decoder + latest weather state
                                ↓
                       next physical weather state
```

After generating one state, the temporal window moves forward:

$$
\left[X_{t-4},\ldots,X_t\right]
\longrightarrow
\left[X_{t-3},\ldots,X_t,\widehat X_{t+1}\right]
$$

This one-step procedure is repeated 60 times to produce a 15-day forecast at 6-hour resolution. Different latent-noise samples generate different ensemble members.

## VA-MFM

High-resolution reconstruction requires a large latent space, but diffusion models struggle to generate its irregular high-frequency components. **Variable-Aware Masked Frequency Modeling** regularizes the VAE during pretraining.

For each meteorological variable, it selects a different cutoff frequency that retains the same chosen fraction of spectral energy:

$$
r_\gamma^{(v)}
=
\min\left\{r:E^{(v)}(r)\geq\gamma\right\}
$$

The VAE learns to reconstruct the correspondingly low-pass-filtered physical target from a frequency-masked latent. This suppresses difficult latent artifacts without applying the same physical cutoff to variables with very different spectra.

VA-MFM is used to shape the VAE latent space **during training**; it is not a separate forecasting stage during inference.

## Difference from LaDCast

```text
LaDCast:
one current state → jointly generates four complete future-state latents

PuYun-LDM:
five-state history + latest residual → generates one next-residual latent
                                      → repeats every 6 hours
```r