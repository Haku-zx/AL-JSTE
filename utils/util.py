import os
import torch
import random
import numpy as np
import logging
from utils.metrics import MAE_torch


def get_device(args):
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu_id)
        device = torch.device("cuda", args.gpu_id)
    else:
        device = torch.device("cpu")
    set_seed(args)
    return device


def set_seed(args):
    torch.cuda.cudnn_enabled = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def print_model_parameters(model, only_num=True):
    print("*****************AL-JSTE Parameter Summary*****************")
    if not only_num:
        for name, parameter in model.named_parameters():
            print(name, parameter.shape, parameter.requires_grad)
    total_parameters = sum([parameter.nelement() for parameter in model.parameters()])
    print("Total params num: {}".format(total_parameters))
    print("*****************End of Parameter Summary*****************")


def get_memory_usage(device):
    allocated_memory = torch.cuda.memory_allocated(device) / (1024 * 1024.0)
    cached_memory = torch.cuda.memory_cached(device) / (1024 * 1024.0)
    print(
        "Allocated Memory: {:.2f} MB, Cached Memory: {:.2f} MB".format(
            allocated_memory,
            cached_memory,
        )
    )
    return allocated_memory, cached_memory


def masked_mae_loss(scaler, mask_value):
    def loss(prediction, target):
        mae = MAE_torch(pred=prediction, true=target, mask_value=mask_value)
        return mae

    return loss
