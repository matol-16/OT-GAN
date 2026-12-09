# The loss is a Mini  batch energy based distance
# It is a combination between a skinhorn distance and energy distance
import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import data
from torch.autograd import Variable
from tqdm.auto import tqdm
# import ot
from torchvision.transforms.functional import to_pil_image, resize, to_tensor, normalize

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def weights_init(m):
    """
    Taken from https://github.com/OctoberChang/MMD-GAN/blob/master/base_module.py
    """
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif classname.find("BatchNorm") != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)
    elif classname.find("Linear") != -1:
        m.weight.data.normal_(0.0, 0.1)
        m.bias.data.fill_(0)



def sample_data(n_sample, gmodel):
    """Generate synthetic images from random uniform noise."""
    z_random = (-2 * torch.rand((n_sample, 100)) + 1).to(device)
    samples = gmodel(z_random)
    # samples = samples.detach().cpu().numpy()
    return samples.detach()

def plot_losses(loss):
    G_loss, D_loss = loss
    fig, ax = plt.subplots()
    
import pickle as pickle
import matplotlib.pyplot as plt

    
def plot_inception_scores(paths, batch_size, exp_names=""):
    #first, plot figures for each experiment
    icp, G_loss, D_loss, ratios = [[] for _ in range(len(paths))],[[] for _ in range(len(paths))],[[] for _ in range(len(paths))],[[] for _ in range(len(paths))]
    for i, path in enumerate(paths):
        with open(path+"/pickled_result_{}.pkl".format(batch_size), 'rb') as f:
            data = pickle.load(f)
            if len(data)==2:
                (icp_i,(G_loss_i, D_loss_i)) = data
                ratios_i = [0 for _ in range(len(icp))]
            elif len(data)==3:
                (icp_i,(G_loss_i, D_loss_i), ratios_i) = data
            else: 
                print("data shape wrong")
                return
            icp[i]=icp_i
            G_loss[i]=G_loss_i
            D_loss[i]=D_loss_i
            ratios[i]=ratios_i
        # print(icp)
        # print(icp_i)
        epochs = np.linspace(0,len(icp[i]), len(icp[i]))
        fig, ax = plt.subplots(1, 4, figsize=(10,6))
        print("len of ratios:")
        print(len(ratios))
        ax[0].plot(epochs, icp[i], markeredgewidth=2, label="ICP", c="r")
        ax[1].plot(epochs, G_loss[i], markeredgewidth=2, label="G_loss")
        ax[2].plot(epochs, D_loss[i], markeredgewidth=2, label="D_loss")
        ax[3].plot(epochs, ratios[i], markeredgewidth=2, label="gradient_ratio", c="g")

        titles = ["Inception score", "G_loss", "D_loss", "Gradient_ratio"]
        for i, ax_i in enumerate(ax):
            ax_i.set_title(titles[i])
            # ax_i.legend()
            ax_i.set_xlabel("Epochs")
            

        # ax.set(xlim=(0, 8), xticks=np.arange(1, 8),
        # ylim=(0, 8), yticks=np.arange(1, 8))
        fig.show()
        fig.savefig(path+"/inception_epochs")  
    
    #then plot the comparison figure
    
    epochs = np.linspace(0,len(icp[0]), len(icp[0]))
    colors = ["r", "b", "g"]
    fig_2, ax_2 = plt.subplots(2,1, figsize=(5,6))
    
    for i,path in enumerate(paths):
        ax_2[0].plot(epochs, icp[i], markeredgewidth=2, label=exp_names[i], c=colors[i])
        ax_2[1].plot(epochs, ratios[i], markeredgewidth=2, label=exp_names[i], c=colors[i])
    
    ax_2[1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
    ax_2[0].grid()
    ax_2[1].grid() 
    ax_2[0].set_title("Inception Score")
    ax_2[1].set_title("Gradient Ratios")
    # ax[0].set_xlabel("Epochs")
    ax_2[1].set_xlabel("Epochs")
    ax_2[0].legend()
    fig_2.tight_layout()
    fig_2.show()
    for path in paths:
        fig_2.savefig(path+"/inception_epochs_comparison")  
