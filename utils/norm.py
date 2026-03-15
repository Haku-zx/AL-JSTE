import torch
import numpy as np


class NScaler(object):
    def transform(self, data):
        return data

    def inverse_transform(self, data):
        return data


class StandardScaler:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        if type(data) == torch.Tensor and type(self.mean) == np.ndarray:
            self.std = torch.from_numpy(self.std).to(data.device).type(data.dtype)
            self.mean = torch.from_numpy(self.mean).to(data.device).type(data.dtype)
        return (data * self.std) + self.mean


class MinMax01Scaler:
    def __init__(self, minimum, maximum):
        self.minimum = minimum
        self.maximum = maximum

    def transform(self, data):
        return (data - self.minimum) / (self.maximum - self.minimum)

    def inverse_transform(self, data):
        if type(data) == torch.Tensor and type(self.minimum) == np.ndarray:
            self.minimum = torch.from_numpy(self.minimum).to(data.device).type(data.dtype)
            self.maximum = torch.from_numpy(self.maximum).to(data.device).type(data.dtype)
        return data * (self.maximum - self.minimum) + self.minimum


class MinMax11Scaler:
    def __init__(self, minimum, maximum):
        self.minimum = minimum
        self.maximum = maximum

    def transform(self, data):
        return ((data - self.minimum) / (self.maximum - self.minimum)) * 2.0 - 1.0

    def inverse_transform(self, data):
        if type(data) == torch.Tensor and type(self.minimum) == np.ndarray:
            self.minimum = torch.from_numpy(self.minimum).to(data.device).type(data.dtype)
            self.maximum = torch.from_numpy(self.maximum).to(data.device).type(data.dtype)
        return ((data + 1.0) / 2.0) * (self.maximum - self.minimum) + self.minimum


class ColumnMinMaxScaler:
    def __init__(self, minimum, maximum):
        self.minimum = minimum
        self.minimum_maximum_gap = maximum - self.minimum
        self.minimum_maximum_gap[self.minimum_maximum_gap == 0] = 1

    def transform(self, data):
        print(data.shape, self.minimum_maximum_gap.shape)
        return (data - self.minimum) / self.minimum_maximum_gap

    def inverse_transform(self, data):
        if type(data) == torch.Tensor and type(self.minimum) == np.ndarray:

        return data * self.minimum_maximum_gap + self.minimum