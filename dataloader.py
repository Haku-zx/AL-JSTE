import os
import numpy as np
import torch
import torch.utils.data
from utils.norm import *


def get_dataloader(args, normalizer="std", tod=False, dow=False, weather=False, single=True):
    traffic_data = load_st_dataset(args.dataset)
    normalized_data, scaler = normalize_dataset(traffic_data, normalizer, args.column_wise)

    if args.test_ratio > 1:
        train_data, val_data, test_data = split_data_by_days(
            normalized_data, args.val_ratio, args.test_ratio
        )
    else:
        train_data, val_data, test_data = split_data_by_ratio(
            normalized_data, args.val_ratio, args.test_ratio
        )

    history_train, future_train = add_window_horizon(train_data, args.lag, args.horizon, single)
    history_val, future_val = add_window_horizon(val_data, args.lag, args.horizon, single)
    history_test, future_test = add_window_horizon(test_data, args.lag, args.horizon, single)

    print("Train: ", history_train.shape, future_train.shape)
    print("Val: ", history_val.shape, future_val.shape)
    print("Test: ", history_test.shape, future_test.shape)

    train_dataloader = build_dataloader(
        history_train, future_train, args.batch_size, shuffle=True, drop_last=True
    )
    if len(history_val) == 0:
        val_dataloader = None
    else:
        val_dataloader = build_dataloader(
            history_val, future_val, args.batch_size, shuffle=False, drop_last=True
        )
    test_dataloader = build_dataloader(
        history_test, future_test, args.batch_size, shuffle=False, drop_last=False
    )

    return train_dataloader, val_dataloader, test_dataloader, scaler


def get_dataloader_meta_la(args, normalizer="std", tod=False, dow=False, weather=False, single=True):
    dataset_splits = {}
    for split_name in ["train", "val", "test"]:
        split_data = np.load(os.path.join("./dataset", args.dataset, split_name + ".npz"))
        dataset_splits["history_" + split_name] = split_data["x"]
        dataset_splits["future_" + split_name] = np.expand_dims(
            split_data["y"][:, :, :, 0], axis=-1
        )

    scaler = StandardScaler(
        mean=dataset_splits["history_train"][..., 0].mean(),
        std=dataset_splits["history_train"][..., 0].std(),
    )

    for split_name in ["train", "val", "test"]:
        dataset_splits["history_" + split_name][:, :, :, 0] = scaler.transform(
            dataset_splits["history_" + split_name][:, :, :, 0]
        )
        if not args.real_value:
            dataset_splits["future_" + split_name][:, :, :, 0] = scaler.transform(
                dataset_splits["future_" + split_name][:, :, :, 0]
            )

    history_train, future_train = dataset_splits["history_train"], dataset_splits["future_train"]
    history_val, future_val = dataset_splits["history_val"], dataset_splits["future_val"]
    history_test, future_test = dataset_splits["history_test"], dataset_splits["future_test"]

    print("Train: ", history_train.shape, future_train.shape)
    print("Val: ", history_val.shape, future_val.shape)
    print("Test: ", history_test.shape, future_test.shape)

    train_dataloader = build_dataloader(
        history_train, future_train, args.batch_size, shuffle=True, drop_last=True
    )
    if len(history_val) == 0:
        val_dataloader = None
    else:
        val_dataloader = build_dataloader(
            history_val, future_val, args.batch_size, shuffle=False, drop_last=True
        )
    test_dataloader = build_dataloader(
        history_test, future_test, args.batch_size, shuffle=False, drop_last=False
    )

    return train_dataloader, val_dataloader, test_dataloader, scaler


def load_st_dataset(dataset_name):
    if dataset_name.lower() == "pems03":


    if len(traffic_data.shape) == 2:
        traffic_data = np.expand_dims(traffic_data, axis=-1)

    print(
        "Load %s Dataset shaped: " % dataset_name,
        traffic_data.shape,
        traffic_data.max(),
        traffic_data.min(),
        traffic_data.mean(),
        np.median(traffic_data),
    )

    return traffic_data


def normalize_dataset(data, normalizer, column_wise=False):
    if normalizer == "max01":
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()

    elif normalizer == "max11":
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()
        scaler = MinMax11Scaler(minimum, maximum)
        normalized_data = scaler.transform(data)
        print("Normalize the dataset by MinMax11 Normalization")
    elif normalizer == "std":
        if column_wise:
            mean = data.mean(axis=0, keepdims=True)
            std = data.std(axis=0, keepdims=True)
        else:
            mean = data.mean()
            std = data.std()
        scaler = StandardScaler(mean, std)
        normalized_data = scaler.transform(data)
        print("Normalize the dataset by Standard Normalization")
    elif normalizer == "None":
        scaler = NScaler()
        normalized_data = scaler.transform(data)
        print("Does not normalize the dataset")
    elif normalizer == "cmax":
        scaler = ColumnMinMaxScaler(data.min(axis=0), data.max(axis=0))
        normalized_data = scaler.transform(data)
        print("Normalize the dataset by Column Min-Max Normalization")
    else:
        raise ValueError

    return normalized_data, scaler


def split_data_by_days(data, val_days, test_days, interval=60):
    steps_per_day = int((24 * 60) / interval)
    test_data = data[-steps_per_day * test_days :]
    val_data = data[]
    train_data = data[: -steps_per_day * (test_days + val_days)]

    return train_data, val_data, test_data


def split_data_by_ratio(data, val_ratio, test_ratio):
    total_steps = data.shape[0]
    test_data = data[-int(total_steps * test_ratio) :]
    val_data = data[

    ]
    train_data = data[: -int(total_steps * (test_ratio + val_ratio))]

    return train_data, val_data, test_data


def add_window_horizon(data, window=3, horizon=1, single=False):
    total_length = len(data)
    end_index = total_length - horizon - window + 1

    history_samples = []
    future_samples = []
    current_index = 0

    if single:
        while current_index < end_index:
            history_samples.append(data[current_index : current_index + window])
            future_samples.append(
                data[
                    current_index + window + horizon - 1 : current_index + window + horizon
                ]
            )
            current_index += 1
    else:
        while current_index < end_index:

            current_index += 1

    history_samples = np.array(history_samples)
    future_samples = np.array(future_samples)

    return history_samples, future_samples


def build_dataloader(history_data, future_data, batch_size, shuffle=True, drop_last=True):
    use_cuda = torch.cuda.is_available()
    tensor_float = torch.cuda.FloatTensor if use_cuda else torch.FloatTensor

    history_data = tensor_float(history_data)
    future_data = tensor_float(future_data)

    dataset = torch.utils.data.TensorDataset(history_data, future_data)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )
    return dataloader
