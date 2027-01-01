> [from docs] Source: https://github.com/fastai/course22-web/blob/4ed1a845b9089998b9781badfc6741276c9c8082/Lessons/lesson8.qmd. Mirror conversion: front matter removed; local links/images rewritten; video embeds become links. Source prose retained.

# 8: Convolutions (CNNs)



![](../../../assets/course22-web/images/excited_code2.png)

Today we finish off our study of collaborative filtering by looking closely at *embeddings*---a critical building block of many deep learning algorithms. Then we'll dive into *convolutional neural networks* (CNNs) and see how they really work. We've used plenty of CNNs through this course, but we haven't peeked inside them to see what's really going on in there. As well as learning about their most fundamental building block, the *convolution*, we'll also look at pooling, dropout, and more.



## Video

[Video](https://www.youtube-nocookie.com/embed/htiNBPxcXgo?modestbranding=1)

This lesson is based partly on [chapter 13](../../../code/fastbook/13_convolutions.ipynb) of the [book](https://www.amazon.com/Deep-Learning-Coders-fastai-PyTorch/dp/1492045527).

## Resources

- Notebooks for this lesson
  - [Collaborative Filtering Deep Dive](https://www.kaggle.com/code/jhoward/collaborative-filtering-deep-dive/notebook)
- [Spreadsheets](https://github.com/fastai/course22/tree/master/xl) for this lesson
  - [Collaborative filterings and embeddings](https://github.com/fastai/course22/blob/master/xl/collab_filter.xlsx)
  - [Convolutions](https://github.com/fastai/course22/blob/master/xl/conv-example.xlsx)
- Other resources for the lesson
  - Please add any questions you want Jeremy to answer to the [AMA thread](https://forums.fast.ai/t/jeremy-ama/97238) – and upvote any there you’re interested in
  - Special extra: [Data ethics](https://www.youtube.com/krIVOb23EH8) lesson
- [Solutions](https://forums.fast.ai/t/fastbook-chapter-8-questionnaire-solutions-wiki/69926) to chapter 8 questionnaire from the book
