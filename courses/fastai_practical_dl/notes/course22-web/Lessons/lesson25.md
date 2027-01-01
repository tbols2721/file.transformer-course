> [from docs] Source: https://github.com/fastai/course22-web/blob/4ed1a845b9089998b9781badfc6741276c9c8082/Lessons/lesson25.qmd. Mirror conversion: front matter removed; local links/images rewritten; video embeds become links. Source prose retained.

# 25: Latent diffusion

In this final lesson of the series, Johno begins by showing us how we can convert sounds into pictures, and then take advantage of what we've learned in this course to generate audio! He builds and demonstrates a very effective bird-song generator using this approach.

Then Jeremy wraps up "Stable diffusion from scratch" by showing how to use the latents in a variational encoder as the "pixels" in a regular diffusion model. He also describes an intriguing new idea for students to follow up: what if you use latents for other purposes, such as a classification model? Perhaps this would open up a whole world of possibilities, such as latents-FID, latents-perceptual-loss, and new approaches to diffusion guidance!

## Video

[Video](https://www.youtube-nocookie.com/embed/8AgZ9jcQ9v8?modestbranding=1)

## Lesson resources

- [Discuss this lesson](https://forums.fast.ai/t/lesson-25-official-topic/104573)
- [02_diffusion for audio.pynb](https://github.com/huggingface/diffusion-models-class/blob/main/unit4/02_diffusion_for_audio.ipynb)
- Riffusion: [demo](https://www.riffusion.com/) | [repo](https://github.com/riffusion/riffusion)
- Notebooks discussed: [nb 29](../../../code/course22p2/nbs/29_vae.ipynb) | [nb 30](../../../code/course22p2/nbs/30_lsun_diffusion-latents.ipynb) | [nb 31](../../../code/course22p2/nbs/31_imgnet_latents-widish.ipynb) | [Johno's Simple Diffusion for audio](https://colab.research.google.com/drive/1b3CeZB2FfRGr5NPYDVvk34hyZFBtgub5?usp=sharing)

