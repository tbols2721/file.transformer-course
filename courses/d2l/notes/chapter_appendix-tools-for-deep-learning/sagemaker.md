> Mirror addition: [from docs] Dive into Deep Learning, Aston Zhang, Zachary C. Lipton, Mu Li, Alexander J. Smola. PyTorch tabs selected; presentation and cross-references converted. CC BY-SA 4.0. [Source](sagemaker.md).

# Using Amazon SageMaker

Deep learning applications
may demand so much computational resource
that easily goes beyond
what your local machine can offer.
Cloud computing services
allow you to 
run GPU-intensive code of this book
more easily
using more powerful computers.
This section will introduce 
how to use Amazon SageMaker
to run the code of this book.

## Signing Up

First, we need to sign up an account at https://aws.amazon.com/.
For additional security,
using two-factor authentication 
is encouraged.
It is also a good idea to
set up detailed billing and spending alerts to
avoid any surprise,
e.g., 
when forgetting to stop running instances.
After logging into your AWS account, 
go to your [console](http://console.aws.amazon.com/) and search for "Amazon SageMaker" (see [fig_sagemaker](sagemaker.md)), 
then click it to open the SageMaker panel.

![Search for and open the SageMaker panel.](../../assets/img/sagemaker.png)
:width:`300px`

## Creating a SageMaker Instance

Next, let's create a notebook instance as described in [fig_sagemaker-create](sagemaker.md).

![Create a SageMaker instance.](../../assets/img/sagemaker-create.png)
:width:`400px`

SageMaker provides multiple [instance types](https://aws.amazon.com/sagemaker/pricing/instance-types/) with varying computational power and prices.
When creating a notebook instance,
we can specify its name and type.
In [fig_sagemaker-create-2](sagemaker.md), we choose `ml.p3.2xlarge`: with one Tesla V100 GPU and an 8-core CPU, this instance is powerful enough for most of the book.

![Choose the instance type.](../../assets/img/sagemaker-create-2.png)
:width:`400px`

The entire book in the ipynb format for running with SageMaker is available at https://github.com/d2l-ai/d2l-pytorch-sagemaker. We can specify this GitHub repository URL ([fig_sagemaker-create-3](sagemaker.md)) to allow SageMaker to clone it when creating the instance.




![Specify the GitHub repository.](../../assets/img/sagemaker-create-3.png)
:width:`400px`

## Running and Stopping an Instance

Creating an instance
may take a few minutes.
When it is ready,
click on the "Open Jupyter" link next to it ([fig_sagemaker-open](sagemaker.md)) so you can
edit and run all the Jupyter notebooks
of this book on this instance
(similar to steps in [sec_jupyter](jupyter.md)).

![Open Jupyter on the created SageMaker instance.](../../assets/img/sagemaker-open.png)
:width:`400px`

After finishing your work,
do not forget to stop the instance to avoid 
being charged further ([fig_sagemaker-stop](sagemaker.md)).

![Stop a SageMaker instance.](../../assets/img/sagemaker-stop.png)
:width:`300px`

## Updating Notebooks




Notebooks of this open-source book will be regularly updated in the [d2l-ai/d2l-pytorch-sagemaker](https://github.com/d2l-ai/d2l-pytorch-sagemaker) repository
on GitHub.
To update to the latest version,
you may open a terminal on the SageMaker instance ([fig_sagemaker-terminal](sagemaker.md)).






![Open a terminal on the SageMaker instance.](../../assets/img/sagemaker-terminal.png)
:width:`300px`

You may wish to commit your local changes before pulling updates from the remote repository. 
Otherwise, simply discard all your local changes
with the following commands in the terminal:





```bash
cd SageMaker/d2l-pytorch-sagemaker/
git reset --hard
git pull
```






## Summary

* We can create a notebook instance using Amazon SageMaker to run GPU-intensive code of this book.
* We can update notebooks via the terminal on the Amazon SageMaker instance.


## Exercises


1. Edit and run any section that requires a GPU using Amazon SageMaker.
1. Open a terminal to access the local directory that hosts all the notebooks of this book.


[Discussions](https://discuss.d2l.ai/t/422)
