import numpy as np
import torch




def MAPE_torch(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(target, mask_value)
        prediction = torch.masked_select(prediction, mask)
        target = torch.masked_select(target, mask)
    return torch.mean(torch.abs(torch.div((target - prediction), target)))


def PNBI_torch(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(target, mask_value)
        prediction = torch.masked_select(prediction, mask)
        target = torch.masked_select(target, mask)
    indicator = torch.gt(prediction - target, 0).float()
    return indicator.mean()


def oPNBI_torch(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(target, mask_value)
        prediction = torch.masked_select(prediction, mask)
        target = torch.masked_select(target, mask)
    bias = (target + prediction) / (2 * target)
    return bias.mean()


def MARE_torch(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(target, mask_value)
        prediction = torch.masked_select(prediction, mask)
        target = torch.masked_select(target, mask)
    return torch.div(torch.sum(torch.abs(target - prediction)), torch.sum(target))


def SMAPE_torch(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = torch.gt(target, mask_value)
        prediction = torch.masked_select(prediction, mask)
        target = torch.masked_select(target, mask)
    return torch.mean(torch.abs(target - prediction) / (torch.abs(target) + torch.abs(prediction)))


def MAE_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    return np.mean(np.absolute(prediction - target))


def RMSE_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    return np.sqrt(np.mean(np.square(prediction - target)))


def RRSE_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    target_mean = target.mean()
    return np.divide(
        np.sqrt(np.sum((prediction - target) ** 2)),
        np.sqrt(np.sum((target - target_mean) ** 2)),
    )


def MAPE_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    return np.mean(np.absolute(np.divide((target - prediction), target)))


def PNBI_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    bias = prediction - target
    indicator = np.where(bias > 0, True, False)
    return indicator.mean()


def oPNBI_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    bias = (target + prediction) / (2 * target)
    return bias.mean()


def MARE_np(prediction, target, mask_value=None):
    if mask_value is not None:
        mask = np.where(target > mask_value, True, False)
        target = target[mask]
        prediction = prediction[mask]
    return np.divide(np.sum(np.absolute(target - prediction)), np.sum(target))


def CORR_np(prediction, target, mask_value=None):
    if len(prediction.shape) == 2:
        prediction = np.expand_dims(np.expand_dims(prediction, axis=1), axis=1)
        target = np.expand_dims(np.expand_dims(target, axis=1), axis=1)
    elif len(prediction.shape) == 3:
        prediction = np.expand_dims(prediction.transpose(0, 2, 1), axis=1)
        target = np.expand_dims(target.transpose(0, 2, 1), axis=1)
    elif len(prediction.shape) == 4:
        prediction = prediction.transpose(0, 1, 2, 3)
        target = target.transpose(0, 1, 2, 3)
    else:
        raise ValueError

    reduction_dims = (0, 1, 2)
    prediction_mean = prediction.mean(axis=reduction_dims)
    target_mean = target.mean(axis=reduction_dims)
    prediction_std = prediction.std(axis=reduction_dims)
    target_std = target.std(axis=reduction_dims)
    correlation = ((prediction - prediction_mean) * (target - target_mean)).mean(
        axis=reduction_dims
    ) / (prediction_std * target_std)
    valid_index = target_std != 0
    correlation = correlation[valid_index].mean()
    return correlation