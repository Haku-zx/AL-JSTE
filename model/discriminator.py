import torch
import torch.nn as nn


class TrendDiscriminator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.classifier = nn.Sequential(
            nn.Linear(self.num_nodes, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = x.squeeze()
        x = x.view(-1, x.shape[2])
        return self.classifier(x)


class CorrelationDiscriminator(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.classifier = nn.Sequential(
            nn.Linear(self.num_nodes, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x = x.squeeze()
        x = torch.softmax(torch.matmul(x.permute(0, 2, 1), x), dim=-1)
        x = x.reshape(-1, x.shape[2])
        return self.classifier(x)