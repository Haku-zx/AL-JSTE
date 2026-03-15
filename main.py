import os
import torch
import torch.nn as nn
import argparse
import configparser
from datetime import datetime

from model.generator import ALJSTE
from model.discriminator import TrendDiscriminator, CorrelationDiscriminator
from trainer import Trainer
from dataloader import get_dataloader, get_dataloader_meta_la
from utils.util import get_device, print_model_parameters, masked_mae_loss
from utils.adj_dis_matrix import get_adj_dis_matrix, norm_Adj as norm_adj


MODE = "test"
DEBUG = True
DATASET = "PEMS-Bay"
MODEL = "AL-JSTE"
ADJ_MATRIX = f"./dataset/{DATASET}/{DATASET}.csv"

config_file = f"./config/{DATASET}.conf"
print(f"Reading configuration file: {config_file}")
config = configparser.ConfigParser()
config.read(config_file)


def get_arguments():
    parser = argparse.ArgumentParser(description="AL-JSTE")
    parser.add_argument("--dataset", default=DATASET, type=str)
    parser.add_argument("--mode", default=MODE, type=str)
    parser.add_argument("--debug", default=DEBUG, type=eval)
    parser.add_argument("--model", default=MODEL, type=str)
    parser.add_argument("--adj_file", default=ADJ_MATRIX, type=str)
    parser.add_argument("--gpu_id", default=0, type=int)
    parser.add_argument("--val_ratio", default=config["data"]["val_ratio"], type=float)
    parser.add_argument("--test_ratio", default=config["data"]["test_ratio"], type=float)
    parser.add_argument("--lag", default=config["data"]["lag"], type=int)
    parser.add_argument("--horizon", default=config["data"]["horizon"], type=int)
    parser.add_argument("--num_nodes", default=config["data"]["num_nodes"], type=int)
    parser.add_argument("--tod", default=config["data"]["tod"], type=eval)
    parser.add_argument("--normalizer", default=config["data"]["normalizer"], type=str)
    parser.add_argument("--column_wise", default=config["data"]["column_wise"], type=eval)
    parser.add_argument("--default_graph", default=config["data"]["default_graph"], type=eval)
    parser.add_argument("--input_dim", default=config["model"]["input_dim"], type=int)
    parser.add_argument("--output_dim", default=config["model"]["output_dim"], type=int)
    parser.add_argument("--embed_dim", default=config["model"]["embed_dim"], type=int)
    parser.add_argument("--rnn_units", default=config["model"]["rnn_units"], type=int)
    parser.add_argument("--loss_func", default=config["train"]["loss_func"], type=str)
    parser.add_argument("--seed", default=config["train"]["seed"], type=int)
    parser.add_argument("--batch_size", default=config["train"]["batch_size"], type=int)
    parser.add_argument("--epochs", default=config["train"]["epochs"], type=int)
    parser.add_argument("--lr_init", default=config["train"]["lr_init"], type=float)
    parser.add_argument("--lr_decay", default=config["train"]["lr_decay"], type=eval)
    parser.add_argument("--lr_decay_rate", default=config["train"]["lr_decay_rate"], type=float)
    parser.add_argument("--lr_decay_step", default=config["train"]["lr_decay_step"], type=str)
    parser.add_argument("--early_stop", default=config["train"]["early_stop"], type=eval)
    parser.add_argument("--early_stop_patience", default=config["train"]["early_stop_patience"], type=int)
    parser.add_argument("--grad_norm", default=config["train"]["grad_norm"], type=eval)
    parser.add_argument("--log_dir", default="./", type=str)
    parser.add_argument("--log_step", default=config["log"]["log_step"], type=int)
    parser.add_argument("--plot", default=config["log"]["plot"], type=eval)

    args = parser.parse_args()
    for arg, value in sorted(vars(args).items()):
        print(f"{arg}: {value}")
    return args


def init_model(model):
    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
        else:
            nn.init.uniform_(parameter)
    print_model_parameters(model, only_num=False)
    return model


if __name__ == "__main__":
    args = get_arguments()
    args.device = get_device(args)

    aljste = init_model(ALJSTE(args).to(args.device))
    trend_discriminator = init_model(TrendDiscriminator(args).to(args.device))
    correlation_discriminator = init_model(CorrelationDiscriminator(args).to(args.device))

    if args.dataset in ["METR-LA", "PEMS-Bay"]:
        train_loader, val_loader, test_loader, scaler = get_dataloader_meta_la(
            args,
            normalizer=args.normalizer,
            tod=args.tod,
            dow=False,
            weather=False,
            single=False,
        )
    else:
        train_loader, val_loader, test_loader, scaler = get_dataloader(
            args,
            normalizer=args.normalizer,
            tod=args.tod,
            dow=False,
            weather=False,
            single=False,
        )

    use_cuda = torch.cuda.is_available()
    tensor_float = torch.cuda.FloatTensor if use_cuda else torch.FloatTensor


    if args.loss_func == "mask_mae":
        generator_loss = masked_mae_loss(scaler, mask_value=0.0)
    elif args.loss_func == "mae":
        generator_loss = nn.L1Loss().to(args.device)
    elif args.loss_func == "mse":
        generator_loss = nn.MSELoss().to(args.device)
    else:
        raise ValueError("Unsupported loss function")

    discriminator_loss = nn.BCELoss()

    optimizer_aljste = torch.optim.Adam(
        params=aljste.parameters(),
        lr=args.lr_init,
        eps=1.0e-8,
        weight_decay=0,
        amsgrad=False,
    )

    optimizer_trend = torch.optim.Adam(
        params=trend_discriminator.parameters(),
        lr=args.lr_init * 0.1,
        eps=1.0e-8,
        weight_decay=0,
        amsgrad=False,
    )

    optimizer_correlation = torch.optim.Adam(
        params=correlation_discriminator.parameters(),
        lr=args.lr_init * 0.1,
        eps=1.0e-8,
        weight_decay=0,
        amsgrad=False,
    )

    scheduler_aljste = None
    scheduler_trend = None
    scheduler_correlation = None

    if args.lr_decay:
        print("Applying learning rate decay.")
        milestones = [int(step) for step in args.lr_decay_step.split(",")]

        scheduler_aljste = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer_aljste,
            milestones=milestones,
            gamma=args.lr_decay_rate,
        )
        scheduler_trend = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer_trend,
            milestones=milestones,
            gamma=args.lr_decay_rate,
        )
        scheduler_correlation = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer_correlation,
            milestones=milestones,
            gamma=args.lr_decay_rate,
        )

    current_time = datetime.now().strftime("%Y%m%d%H%M%S")
    current_dir = os.path.dirname(os.path.realpath(__file__))
    args.log_dir = os.path.join(current_dir, "log", args.dataset, current_time)
    os.makedirs(args.log_dir, exist_ok=True)

    trainer = Trainer(
        args=args,
        aljste_model=aljste,
        trend_discriminator=trend_discriminator,
        correlation_discriminator=correlation_discriminator,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scaler=scaler,
        norm_dis_matrix=norm_dis_matrix,
        generator_loss=generator_loss,
        discriminator_loss=discriminator_loss,
        optimizer_aljste=optimizer_aljste,
        optimizer_trend=optimizer_trend,
        optimizer_correlation=optimizer_correlation,
        scheduler_aljste=scheduler_aljste,
        scheduler_trend=scheduler_trend,
        scheduler_correlation=scheduler_correlation,
    )

    if args.mode.lower() == "train":
        trainer.train()
    else:
        trainer.test(
            model=aljste,
            norm_dis_matrix=norm_dis_matrix,
            args=args,
            data_loader=test_loader,
            scaler=scaler,
            logger=trainer.logger,
            path=args.log_dir,
        )