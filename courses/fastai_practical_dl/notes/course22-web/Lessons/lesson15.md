> [from docs] Source: https://github.com/fastai/course22-web/blob/4ed1a845b9089998b9781badfc6741276c9c8082/Lessons/lesson15.qmd. Mirror conversion: front matter removed; local links/images rewritten; video embeds become links. Source prose retained.

# 15: Autoencoders

We start with a dive into convolutional autoencoders and explore the concept of convolutions. Convolutions help neural networks understand the structure of a problem, making it easier to solve. We learn how to apply a convolution to an image using a kernel and discuss techniques like im2col, padding, and stride. We also create a CNN from scratch using a sequential model and train it on the GPU.

We then attempt to build an autoencoder, but face issues with speed and accuracy. To address these issues, we introduce the concept of a `Learner`, which allows for faster experimentation and better understanding of the model's performance. We create a simple `Learner` and demonstrate its use with a multi-layer perceptron (MLP) model.

Finally, we discuss the importance of understanding Python concepts such as try-except blocks, decorators, getattr, and debugging to reduce cognitive load while learning the framework being built.

## Concepts discussed

- Convolutional autoencoders
- Convolutions and kernels
- Im2col technique
- Padding and stride in CNNs
- Receptive field
- Building a CNN from scratch
- Creating a Learner for faster experimentation
- Python concepts: try-except blocks, decorators, getattr, and debugging
- Cognitive load theory in learning

## Video

[Video](https://www.youtube-nocookie.com/embed/0Hi2r4CaHvk?modestbranding=1)

## Lesson resources

- [Discuss this lesson](https://forums.fast.ai/t/lesson-15-official-topic/102322)
- [Excel workbooks](https://github.com/fastai/course22/tree/master/xl)

