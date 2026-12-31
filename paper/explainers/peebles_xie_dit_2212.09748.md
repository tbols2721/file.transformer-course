# Scalable Diffusion Models with Transformers
**William Peebles, Saining Xie, 2022** · arXiv 2212.09748 · `paper/07_multimodal/peebles_xie_dit_2212.09748.pdf`
**Read this when you reach:** Chapter 26 (Transformers for image generation) · **Difficulty:** 4/5 · **Time:** ~11 min

## The problem (what was broken before)

A **diffusion model** generates an image by repeatedly removing noise from an initially noisy input. Training adds known random noise to real examples and teaches the model how to reverse that corruption. Before DiT, a common prediction network was a **U-Net**, a convolutional architecture that reduces spatial resolution and then increases it while retaining connections between matching scales.

DiT asks whether a Transformer over patches can replace this prediction network and improve predictably as its computation increases. This is a question about the denoising backbone, not a proposal to replace every part of the image-generation pipeline with attention.

## The key idea, in plain words

Work on a compressed image representation, split that representation into patches, and use a Transformer to predict noise. Tell the Transformer which noise level and image class it is handling by changing its normalization and residual gates.

A **latent** is a learned internal representation rather than raw pixels. DiT uses a pretrained variational autoencoder, or VAE, whose encoder compresses images and whose decoder turns sampled latents back into images. The VAE contains convolutional components; the DiT network handles diffusion within its latent space.

## The method, step by step

1. Encode a training image into a latent representation. Section 3.2 describes a 32×32×4 latent for a 256×256 image.
2. Sample a diffusion timestep, which identifies a noise level, and add Gaussian noise. Gaussian noise is random variation drawn from a bell-shaped distribution.
3. Cut the noisy latent into patches, linearly embed each patch, and add position embeddings. The Transformer token width is \(d\), corresponding to the tutorial's \(d_{model}\).
4. Embed the timestep and class label. The preferred block, **adaLN-Zero**, uses these embeddings to produce layer-normalization scales, shifts, and residual gates. “Adaptive” means the normalization parameters depend on the current conditioning inputs.
5. Decode output tokens back into predictions of noise and reverse-process covariance. Covariance describes uncertainty in the predicted reverse step; DiT predicts a diagonal form.
6. At generation time, start with random latent noise, run multiple reverse steps, then use the VAE decoder to obtain pixels.

Section 3.1 gives the forward corruption relation:

\[
x_t=\sqrt{\bar\alpha_t}\,x_0+
\sqrt{1-\bar\alpha_t}\,\epsilon.
\]

- \(x_0\): clean input to diffusion; in DiT's latent setup this is an encoded image.
- \(x_t\): noisy input at timestep \(t\).
- \(\bar\alpha_t\): cumulative retained-signal coefficient from the noise schedule.
- \(\epsilon\): sampled standard Gaussian noise, with independent components in this forward expression.
- \(t\): noise-level index, not a text-token position.

For a constructed scalar example, choose \(x_0=2\), \(\bar\alpha_t=0.64\), and sampled noise \(\epsilon=1\). Then \(x_t=0.8\times2+0.6\times1=2.2\). The sampled noisy value can exceed the clean value; corruption is not simply multiplying the input by a shrinking factor.

The simple noise-prediction loss described in Section 3.1 is:

\[
\mathcal L_{\mathrm{simple}}(\theta)=
\|\epsilon_\theta(x_t)-\epsilon_t\|_2^2.
\]

- \(\epsilon_\theta\): Transformer noise prediction, additionally conditioned on timestep and class in the class-conditional model.
- \(\epsilon_t\): sampled noise used to corrupt the input.
- \(\theta\): learned parameters; \(\|\cdot\|_2^2\): sum of squared component differences.

The paper also trains the covariance prediction with the variational objective. “Predict noise with squared error” therefore explains the main branch, not the entire implemented loss. In the tiny example, predicting 0.5 instead of noise 1 contributes squared error 0.25.

Inside the preferred block, timestep and class embeddings produce normalization parameters and gates. The gates start at zero, making residual blocks initially act as the identity. Ordinary \(Q,K,V\) self-attention then mixes latent patch tokens. This conditioning does not require class tokens to occupy the same sequence as image tokens; those are an alternative the paper tests.

Generation also uses **classifier-free guidance**: combine conditional and unconditional noise predictions to favor the requested class. The unconditional case is learned by sometimes omitting class conditioning during training. Stronger guidance changes generation behavior and its evaluation; it is not a second classifier trained to judge images.

## What they showed (numbers)

**FID**, Fréchet Inception Distance, compares the distributions of generated and real-image features using their means and covariances. Lower is better. It measures a set of samples, not whether a single generated image is correct.

Table 2 evaluates class-conditional ImageNet generation at 256×256:

| Model and condition | FID |
|---|---:|
| ADM-G, ADM-U combined | 3.94 |
| LDM-4-G, guidance 1.50 | 3.60 |
| StyleGAN-XL | 2.30 |
| DiT-XL/2, no guidance | 9.62 |
| DiT-XL/2-G, guidance 1.50 | 2.27 |

Thus the headline 2.27 belongs to guided sampling. Table 3 gives guided DiT-XL/2 FID 3.04 at 512×512, beating the listed ADM combination at 3.85 but not StyleGAN-XL at 2.41. The strongest claim at that resolution is about prior diffusion models, not every image generator.

The key architecture ablation is Figure 5: adaLN-Zero beats ordinary adaptive normalization, cross-attention, and in-context conditioning throughout the plotted training comparison. Figures 6 and 8 relate lower FID to higher model computation. Smaller patches increase token count without meaningfully increasing parameter count, which is why parameter count alone misses an important scaling variable. These results support a measured trend, not a universal scaling-law equation.

## Why it matters and what came after

DiT makes the familiar patch Transformer a denoising network. [ViT](dosovitskiy_vit_2010.11929.md) supplies its patch-processing foundation; [MAE](he_mae_2111.06377.md) is a useful contrast between reconstruction pretraining and generative denoising. [Kaplan scaling laws](kaplan_scaling_laws_2001.08361.md) provides background on studying model, data, and computation together. The conclusion proposes exploring DiT as a backbone for text-to-image models; this paper's benchmarks condition on classes, not text prompts.

## Where it shows up in this tutorial

Chapter 26.11 describes DiT's latent patches and adaLN-Zero. `code/18_vision_transformer.py` provides `patchify`, `unpatchify`, and `ViT` as shape-building ingredients, but no diffusion training loop, VAE, or sampler. This section is a paper pointer rather than an implemented DiT experiment.

## How to read the paper

Read Section 3.1 before Figure 3 and Section 3.2. Then inspect Figure 5, Figure 8, and Tables 2–3, retaining guidance settings. Skip detailed precision/recall comparisons initially. Compute the scalar corruption and loss above, then derive how many tokens a 32-side latent produces with patch side two.

## Common misreadings

DiT predicts noise, not next words. Its patch size refers to the latent grid, not the original image pixels. It replaces the diffusion U-Net while retaining a pretrained VAE. “Zero” refers to initialization of adaptive residual behavior, not zero conditioning. More denoising steps cannot be assumed to substitute for a larger network; Section 5.2 explicitly tests that tradeoff.

## ✅ Check yourself (3 questions, answers in italics)

1. Why predict the sampled noise? *It supplies a known training target for learning the reverse process.*
2. Does 2.27 FID describe unguided generation? *No; it uses classifier-free guidance at scale 1.50.*
3. How many patch tokens result from a 32×32 latent with patch side two? *256, derived as (32/2) squared.*
