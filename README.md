# Optimal Transport applied to GANs 


Implementation of GAN variants that built on optimal transport, using a different approach than the Wasserstein-GAN paper, as proposed in the OT-Gan paper
* [Improving GANs Using Optimal Transport](https://arxiv.org/abs/1803.05573).
* [Learning Generative Models with Sinkhorn Divergences](https://arxiv.org/abs/1706.00292)


**Aknowledgement** This repo is a fork from [OT-GAN](https://github.com/AmineDiro/OT-GAN). We (Juliette Anglade, Mario Massy, Mathias Ollu) adapt it to reflect the implementation described in [Genevay et al. (2017)](https://arxiv.org/abs/1706.00292), and to compare several instantiations of GANs with the Sinkhorn loss. Our full report is in the root of this repo under the name report_sinkhorn_anglade_massy_ollu.pdf

To reproduce the experiment leading to Figure 4 of our report, run the following steps:


## Project Organization
------------

The directory is structured as follows. We changed dataset.py, Generator.py, __main__.py, SinkhornDistance.py, train.py and utils.py for the project:


    ├── OTGAN
    │   ├── dataset.py          <- Loading the two batch datasets : MNIST or CIFAR10
    │   ├── Discriminator.py    <- Critic architecture (1 or 3 input channels)
    │   ├── Generator.py        <- Generator architecture  (1 or 3 output channels)
    │   ├── InceptionScore.py   <- Returns inception score for batchs or for dataset
    │   ├── __init__.py
    │   ├── __main__.py
    │   ├── SinkhornDistance.py <- Computes the OT-GAN or Genevay version of the Sinkhorn loss.
    │   ├── train.py            <- Main training loop
    │   └── utils.py            <- Weight init, plotting and sampling

## Reproduce Figure 4:

To run the training follow these steps :
1. cd to the directory of the repo

2. Create a conda environment and install requirements:

`conda create -n otgan  python=3.9`

Activate the environment
`conda activate otgan`

Install required packages
`pip install -r requirements.txt`

3. reproduce training the 3 models (OT-GAN, OT-GAN with Sinkhorn backpropagation, Genevay instantiation):

**OT-GAN**: `python -m OTGAN -b 100 -e 100 -sk 100 -p "eps_10_bs_100_sk_100_gs_gv/"`

**OT-GAN diff**: `python -m OTGAN -b 100 -e 100 -sk 100 -gs -p "eps_10_bs_100_sk_100_gs_gv_v2/"`

**Genevay**: `python -m OTGAN -b 100 -e 100 -sk 100 -gs -gv -p "eps_10_bs_100_sk_100_gs_gv_v2/"`

4. Plot Figure 4 (in the results folder of the first experiment in the list):

`python -m OTGAN -b 100 -e 100 -sk 100 -a -p "eps_10_bs_100_sk_100_gs_gv_v2/","eps_10_bs_100_sk_100v2/","eps_10_bs_100_gs_sk_100v2/" - na "Genevay","OT-GAN","OT-GAN diff"`

You can of course change the path and experiment names at your convenience. Training takes around 2,5 hours on an NVIDIA RTX A5000.

The training has different arguments, you can run the command `python -m OTGAN` with your own : 

    | Short                | Long         | Description                                                       | Default |
    |----------------------|--------------|-------------------------------------------------------------------|---------|
    | -c                   | --channels   | Nb of channels 1 for MNIST,3 for CIFAR , 3 by default             | 3       |
    | -b                   | --batch_size | Batch size for training (default: 64)                             | 64      |
    | -e                   | --epsilon | Regularization parameter (default: 0.1)                             | 0.1      |
    | -gs                   | --backp_sinkhorn | backpropagate through the Sinkhorn algorithm                             | False      |
    | -gv                   | --genevay | Use the loss from Genevay et al. (not OT-GAN)                             | False      |
    | -se                  | --save_epoch | Saving model every N epoch                                        | 2       |
    | -si                  | --sample_interval| Interval number for sampling image from generator and saving them | 1       |
    | -sk                 | --sink_iter| Max iterations in the Sinkhorn algorithm | 100       |

    | --score / --no-score |              | Boolean args to get Inception score or not                        | True        | 
    | -a / --plot |              | Plot results (no training).                       | False        | 
    | -p / --path |              | Output path (list of strings). Input a list of paths if you want plots to compare results                       | [""]        | 
    | -na / --exp_names |              | Names of experiments (list of strings) you want to plot. These are used in the legends | [""]        | 



