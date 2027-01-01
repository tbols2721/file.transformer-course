> [from docs] Source: https://github.com/fastai/course22-web/blob/4ed1a845b9089998b9781badfc6741276c9c8082/Lessons/Summaries/lesson8.qmd. Mirror conversion: front matter removed; local links/images rewritten; video embeds become links. Source prose retained.

# Lesson 8

## Building embeddings from scratch

- What will part 2 feel like? a lot deeper technically? Able to read and implement research papers? Models involve real life situations?
- Review build a neuralnet from scratch. How Pytorch create a neuralnet effortlessly? How Pytorch keep track of model weights through `Module`? How does `Module` store weights with `nn.Parameter`? How to check weights from the model using `parameters()`?

![module-parameter](../../../../assets/web/15c7b05c5e27a5c0.png)

- You can build a layer in Module with `nn.Linear` without `nn.Parameter` and Pytorch can read weights from it too.

![module-layer](../../../../assets/web/049f5b25147659d9.png)

- How to create the `Embedding` function and the entire `DotProductBias` with pytorch using `create_params` from scratch? After it’s trained, the trained `movie_bias` can be checked. You can check the shape of the bias by `model.movie_bias.shape`

![create-embedding](../../../../assets/web/69407b87734e565f.png)

![DotProductBias-pytorch](../../../../assets/web/ad8dcb3a96cabd4c.png)

![movie-bias-trained](../../../../assets/web/9ef2042671c238d4.jpeg)

- Questions: What does `Tensor.normal_` do?

![Tensor.Normal_](../../../../assets/web/29f8e2a11ddae457.png)

![why-no-zeros](../../../../assets/web/0bc3e7fef33c5989.png)

## Interpretation of embeddings

- After training, what can the `movie_bias` tell us about each and all the movies? What does having a low bias mean for a movie? What does having a high bias mean for a movie? Can `user_bias` tell us which user just loves movies even the crapy ones? This is visualizing `movie_bias`

![interpreting-bias](../../../../assets/web/cb9725209cf09368.png)

- What can we interpret or do about the huge matrix with shape `(num_users, 50)`? How to shrink the 50 latent factors into just 3 most important factors with `pca`?

![shrink-by-pca](../../../../assets/web/6ce6eef1edded084.png)

- How to interpret the PCA chart of movies rated with only just two PCA factors of out 3 compressed by 50 factors? How the taste or style of the movies are condensed into two factors and displayed and defined by the location of the two dimensional chart? This is visualizing movie_factors or embeddings.

![compress-movie-taste-by-2-factors](../../../../assets/web/2cc6806ee26c1697.jpeg)

- How fastai makes all the work above easier with just one line of code?

![fastai-make-things-easier](../../../../assets/web/46b556c35001358a.jpeg)

- How fastai construct everything under the hood of `collab_learner`?

![collab_learner](../../../../assets/web/538846fb22c34159.jpeg)


![EmbeddingDotBias](../../../../assets/web/c239ce23e49c6a86.png)

- Questions: is PCA useful in other applications? Where to find more of PCA? Why should you take Rachel’s Computational Linear Algebra?
- How to use Embedding distance to find out movie similarities?

![embedding-distance-similarities](../../../../assets/web/24e86dc4e583af1d.jpeg)

- Go to read the fastbook for boostrapping a collaborative filtering model

## Deep learning for collaborative filtering

- How to do collaborative filtering with deep learning instead of matrix completion with dot product above? How to apply the easist neuralnet model architecture onto this collaborative filtering case?

![deep-learning-colab-filter](../../../../assets/web/d0c30295efcf5c86.jpeg)

- How does fastai use rules of thumb to recommend the number of latent factors for users and movies?

![number-latent-factors](../../../../assets/web/a258067107ec8db7.png)

- How does fastai use deep learning to build collaborative filtering model in two ways?

![dl-way-2](../../../../assets/web/39164abf9e878b4b.jpeg)

 Why the deep learning versions are not as good as DotProduct version? Is it because DotProduct is more tailored to the problem? How do companies combine both versions to do collaborative filtering? When you have lots of metadata, should you apply deep learning to it? How would you use metadata in the model?
- Questions: Can a smaller number of users and movies overwhelm everybody else? e.g., a small group of anime enthusiasts watch a lot of anime movies and give super high ratings. Details of how to deal with them won’t be discussed here
- How to apply embedding matrix into NLP model through a spreadsheet demo? What’s the essense of neuralnet?

![embedding-nlp](../../../../assets/web/e616ce7b80435fa6.jpeg)

- How to apply embeddings to tabular dataset and models? How to understand `TabularModel` and `tabular_learner` source?
- What’s going on inside a neuralnet through a shop sale prediction kaggle competition and a paper published based on it?

## Convolutions

- So far we have looked at what goes in as inputs and what goes out of a model as outputs. We have also looked at the middle as matrix multiplication. What are convolution (a particular kind of matrix multiplication in the middel)? How is it be very useful to CV? Why MNIST is one of the most famous CV dataset? How does Jeremy apply what Fergus and Zeiler’s paper onto MNIST using excel and convolution?
- How to understand convolution? What does a filter do and How does it help to detect horizontal and vertical edges? How to determine the size of the filter or kernel (3x3, or 5x5, or any)? conv1 means the first convolutional layer
- moving onto the second convolutional layer. Two filters give us two channels on the first convolutional layer. On the second convolutional layer, we create one 3D matrix filter which has two matrix filters to filter/process the two channels out of the first conv layer,  and condense the value. And we can also create a second channle for the 2nd conv layer using another 3D filter.
- How to determine the output and use SGD to train the model and optimize the filters?
- What is maxpooling? What’s the problem of maxpooling? How much data do we lose? Why it is a good thing? What is a dense layer and what does it do?
- How we do convolution slightly differently today? What is stride-two convolution and how does it work? (no more maxpooling) Then we do a lot of stride-two convolutions until the size shrinked to 7x7 and then do a `average_pooling` (no more dense layer). What does the 7x7 grid and take an average mean? What is the problem of such approach? When is the good time to use maxpool instead? How fastai made it easy for us to try both pooling by inventing a technique called `concat_pooling` to maxpool and `average_pool` and concat them together?
- How to understand convolution in terms of matrix multiplications?
- What is dropout and how to understand it using excel? What is droput mask? What’s its effect visually on excel? How to understand dropout as data augmentation for the activations? How does it help avoid overfitting? What’s the story of dropout and academia?
- Why Jeremy not spend much time on activation functions? We have seen many functions on metrics, loss and activations.
- What to do next before fastai part2? What Radek’s book meta learning is about? What are the things to do in Write, Help, Gather and Build?
- a fastai community member published mish activation used by many state of art models.

## Jeremy AMA

- How to keep up? To keep up by focusing in subfield of deep learning and focusing on things that don’t change much as the foundations of fastai have not changed much from 5 years ago. Everything else is just tweaks.
- Will huge dataset and GPU computation replace us with small dataset and one gpu? There is always smarter ways of doing things, eg. Fastai team trained on imagenet on standard GPU faster than all companies with huge amount of GPUs. Pick areas of different domains which smaller models can beat the state of the art.
- How Jeremy to teach kids math? all kids can learn algebra with dragonbox5+. Great, Jeremy promised to talk more about teaching kids some point later.
- Plans for walkthrus
- How to turn a model into business? Great news, Jeremy plans to build a course on this! What is the start of a business? What is the first step? How to gradually figure out whether your idea has a real need from people?
- How Jeremy stay so efficient at working? Finish something nicely, tenacity

