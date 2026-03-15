import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


class LowFrequencyAttention(nn.Module):
    def __init__(self, channels, num_nodes, temporal_length):
        super().__init__()
        self.channel_projection = nn.Conv2d(channels, 1, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.node_projection = nn.Conv2d(num_nodes, 1, kernel_size=(1, 1), stride=(1, 1), bias=False)
        self.weight = nn.Parameter(torch.rand(num_nodes, channels), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(temporal_length, temporal_length), requires_grad=True)
        self.value = nn.Parameter(torch.rand(temporal_length, temporal_length), requires_grad=True)
        self.norm = nn.BatchNorm1d(temporal_length)
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.value)

    def forward(self, x):
        x = x.transpose(3, 2)
        x = x.permute(0, 1, 3, 2).contiguous()

        channel_feature = x.permute(0, 1, 3, 2)
        channel_feature = self.channel_projection(channel_feature).squeeze()

        node_feature = x.permute(0, 2, 1, 3)
        node_feature = self.node_projection(node_feature).squeeze(axis=1)

        attention = torch.sigmoid(torch.matmul(torch.matmul(channel_feature, self.weight), node_feature) + self.bias)
        attention = torch.matmul(self.value, attention)
        attention = attention.permute(0, 2, 1).contiguous()
        attention = self.norm(attention).permute(0, 2, 1).contiguous()
        attention = torch.softmax(attention, dim=-1)
        attention = attention.transpose(-1, -2)

        return torch.einsum("bcnl,blq->bcnq", x, attention)


class TDL(nn.Module):
    def __init__(self, features=128, layers=4, length=12, num_nodes=170, dropout=0.1):
        super().__init__()
        self.low_frequency_blocks = nn.ModuleList(
            [LowFrequencyAttention(features, num_nodes, length) for _ in range(layers)]
        )

        kernel_size = int(length / layers + 1)
        self.high_frequency_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(features, features, (1, kernel_size)),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
                for _ in range(layers)
            ]
        )

        self.fusion_weight = nn.Parameter(torch.tensor(-5.0))

    def forward(self, low_frequency_input, high_frequency_input):
        low_frequency_residual = low_frequency_input
        high_frequency_residual = high_frequency_input

        for block in self.low_frequency_blocks:
            low_frequency_input = block(low_frequency_input)

        low_frequency_output = (
            low_frequency_residual[..., -1] + low_frequency_input[..., -1]
        ).unsqueeze(-1)

        high_frequency_input = F.pad(high_frequency_input, (1, 0, 0, 0))

        for block in self.high_frequency_blocks:
            high_frequency_input = block(high_frequency_input)

        high_frequency_output = (
            high_frequency_residual[..., -1] + high_frequency_input[..., -1]
        ).unsqueeze(-1)

        fusion_weight = torch.sigmoid(self.fusion_weight)
        return fusion_weight * low_frequency_output + (1 - fusion_weight) * high_frequency_output


class DAGG(nn.Module):
    def __init__(self, dim_in, dim_out, cheb_k, embed_dim, num_nodes):
        super().__init__()
        self.cheb_k = cheb_k
        self.num_nodes = num_nodes
        self.weight_pool = nn.Parameter(torch.FloatTensor(embed_dim, cheb_k, dim_in, dim_out))
        self.bias_pool = nn.Parameter(torch.FloatTensor(embed_dim, dim_out))
        self.embedding_norm = nn.LayerNorm(embed_dim, eps=1e-12)
        self.embedding_dropout = nn.Dropout(0.1)

    def forward(self, x, norm_dis_matrix, node_embeddings, node_flow_embeddings, time_embedding):
        num_nodes = node_embeddings.shape[0]
        dynamic_embeddings = self.embedding_dropout(
            self.embedding_norm(node_embeddings + time_embedding.unsqueeze(0))
        )
        supports = F.softmax(
            torch.mm(dynamic_embeddings, dynamic_embeddings.transpose(0, 1)),
            dim=1,
        )

        support_set = [torch.eye(num_nodes).to(supports.device), supports]
        for _ in range(2, self.cheb_k):
            support_set.append(torch.matmul(2 * supports, support_set[-1]) - support_set[-2])
        support_set = torch.stack(support_set, dim=0)

        weights = torch.einsum("nd,dkio->nkio", dynamic_embeddings, self.weight_pool)
        bias = torch.matmul(dynamic_embeddings, self.bias_pool)

        graph_feature = torch.einsum("knm,bmc->bknc", support_set, x)
        graph_feature = graph_feature.permute(0, 2, 1, 3)
        return torch.einsum("bnki,nkio->bno", graph_feature, weights) + bias


class DGCGRUCell(nn.Module):
    def __init__(self, num_nodes, dim_in, dim_out, cheb_k, embed_dim):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = dim_out
        self.gate = DAGG(dim_in + dim_out, 2 * dim_out, cheb_k, embed_dim, num_nodes)
        self.update = DAGG(dim_in + dim_out, dim_out, cheb_k, embed_dim, num_nodes)

    def forward(self, x, norm_dis_matrix, hidden_state, node_embeddings, node_flow_embeddings, time_embedding):
        hidden_state = hidden_state.to(x.device)
        joint_state = torch.cat((x, hidden_state), dim=-1)
        gate_state = torch.sigmoid(
            self.gate(joint_state, norm_dis_matrix, node_embeddings, node_flow_embeddings, time_embedding)
        )
        update_gate, reset_gate = torch.split(gate_state, self.hidden_dim, dim=-1)
        candidate_input = torch.cat((x, update_gate * hidden_state), dim=-1)
        candidate_state = torch.tanh(
            self.update(candidate_input, norm_dis_matrix, node_embeddings, node_flow_embeddings, time_embedding)
        )
        return reset_gate * hidden_state + (1 - reset_gate) * candidate_state

    def init_hidden_state(self, batch_size):
        return torch.zeros(batch_size, self.num_nodes, self.hidden_dim)


class DGCGRUEncoder(nn.Module):
    def __init__(self, num_nodes, dim_in, dim_out, cheb_k, embed_dim, num_layers=1):
        super().__init__()
        self.num_nodes = num_nodes
        self.input_dim = dim_in
        self.num_layers = num_layers
        self.cells = nn.ModuleList()
        self.cells.append(DGCGRUCell(num_nodes, dim_in, dim_out, cheb_k, embed_dim))
        for _ in range(1, num_layers):
            self.cells.append(DGCGRUCell(num_nodes, dim_out, dim_out, cheb_k, embed_dim))

    def forward(self, x, norm_dis_matrix, init_state, node_embeddings, node_flow_embeddings, time_embeddings):
        assert x.shape[2] == self.num_nodes and x.shape[3] == self.input_dim
        sequence_length = x.shape[1]
        current_input = x
        output_states = []

        for layer_idx in range(self.num_layers):
            hidden_state = init_state[layer_idx]
            inner_states = []
            for time_idx in range(sequence_length):
                hidden_state = self.cells[layer_idx](
                    current_input[:, time_idx, :, :],
                    norm_dis_matrix,
                    hidden_state,
                    node_embeddings,
                    node_flow_embeddings,
                    time_embeddings[time_idx],
                )
                inner_states.append(hidden_state)
            output_states.append(hidden_state)
            current_input = torch.stack(inner_states, dim=1)

        return current_input, output_states

    def init_hidden(self, batch_size):
        init_states = [cell.init_hidden_state(batch_size) for cell in self.cells]
        return torch.stack(init_states, dim=0)


class ALJSTE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.num_nodes = args.num_nodes
        self.input_dim = args.input_dim
        self.hidden_dim = args.rnn_units
        self.output_dim = args.output_dim
        self.lag = args.lag
        self.horizon = args.horizon
        self.num_layers = args.num_layers
        self.default_graph = args.default_graph

        self.node_embeddings = nn.Parameter(
            torch.randn(self.num_nodes, args.embed_dim),
            requires_grad=True,
        )
        self.time_embeddings = nn.Parameter(
            torch.randn(self.lag, args.embed_dim),
            requires_grad=True,
        )
        self.node_flow_embeddings = nn.Parameter(
            torch.randn(args.embed_dim, args.embed_dim),
            requires_grad=True,
        )

        self.encoder = DGCGRUEncoder(
            args.num_nodes,
            args.input_dim,
            args.rnn_units,
            args.cheb_k,
            args.embed_dim,
            args.num_layers,
        )

        self.output_norm = nn.LayerNorm(self.hidden_dim, eps=1e-12)
        self.output_dropout = nn.Dropout(0.1)
        self.output_projection = nn.Conv2d(
            1,
            args.horizon * self.output_dim,
            kernel_size=(1, self.hidden_dim),
            bias=True,
        )

        hidden_channels = 128
        self.low_frequency_projection = nn.Conv2d(self.input_dim, hidden_channels, kernel_size=(1, 1))
        self.high_frequency_projection = nn.Conv2d(self.input_dim, hidden_channels, kernel_size=(1, 1))
        self.temporal_projection = nn.Conv2d(hidden_channels, self.lag, kernel_size=(1, 1))
        self.tdl = TDL(
            features=hidden_channels,
            layers=2,
            length=self.horizon,
            num_nodes=self.num_nodes,
            dropout=0.1,
        )

    def forward(self, source, norm_dis_matrix):
        device = source.device
        wavelet_input = source.permute(0, 3, 2, 1).detach().cpu().numpy()

        wavelet_coefficients = pywt.wavedec(wavelet_input, "db1", level=2)
        low_frequency_coefficients = [wavelet_coefficients[0]] + [None] * (len(wavelet_coefficients) - 1)
        high_frequency_coefficients = [None] + wavelet_coefficients[1:]

        low_frequency = pywt.waverec(low_frequency_coefficients, "db1")
        high_frequency = pywt.waverec(high_frequency_coefficients, "db1")

        low_frequency = torch.from_numpy(low_frequency).to(device)
        high_frequency = torch.from_numpy(high_frequency).to(device)

        low_frequency = self.low_frequency_projection(low_frequency)
        high_frequency = self.high_frequency_projection(high_frequency)

        decoupled_representation = self.tdl(low_frequency, high_frequency)
        decoupled_representation = self.temporal_projection(decoupled_representation)

        init_state = self.encoder.init_hidden(decoupled_representation.shape[0]).to(device)
        encoded_sequence, _ = self.encoder(
            source,
            norm_dis_matrix,
            init_state,
            self.node_embeddings,
            self.node_flow_embeddings,
            self.time_embeddings,
        )

        output = self.output_dropout(self.output_norm(encoded_sequence[:, -1:, :, :]))
        output = self.output_projection(output)
        output = output.squeeze(-1).reshape(-1, self.horizon, self.output_dim, self.num_nodes)
        output = output.permute(0, 1, 3, 2)

        return output