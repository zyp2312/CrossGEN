"""Plain ST-FiT backbone shared by the archived baseline and window-only transfer."""
# Adapted from ST-FiT: https://github.com/LzyFischer/InductiveST
# Upstream component: src/model/stgcn_n/stgcn.py; see README for license status.
import torch
from torch import nn
import torch.nn.functional as F

from models.backbone import STConv
from models.graph_generator import SimLearner
from models.window_generator import VAE


class STFiT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        spec = cfg["model"]
        self.train_num_nodes = int(cfg["train_node_ratio"] * spec["num_nodes"])
        nodes = [self.train_num_nodes] * 2 + [spec["num_nodes"]]
        args = (spec["hidden_channels"], spec["hidden_channels"], spec["kernel_size"],
                spec["K"], cfg, spec["normalization"], spec["bias"])
        self.st_block_1 = STConv(nodes, spec["in_channels"], *args)
        self.st_block_2 = STConv(nodes, spec["hidden_channels"], *args)
        self.output_layer = nn.Linear(spec["hidden_channels"] * 4, spec["out_channels"])
        self.vae = VAE(cfg)
        self.graph_learner = SimLearner(cfg)

    def forward(self, history_data, future_data=None):
        """Consume [B,N,C,P] histories and return [B,N,Q] forecasts."""
        # Preserve CPU parent sampling in both training and evaluation for RNG compatibility.
        self.mix_pair = torch.stack([
            torch.multinomial(torch.ones(self.train_num_nodes), self.train_num_nodes,
                              replacement=True) for _ in range(2)
        ]).to(history_data.device)
        embedding = None
        vae_loss = history_data.new_zeros(())
        if self.cfg["aug_node"] and self.training:
            if future_data is None:
                raise ValueError("Training augmentation requires future windows")
            full = torch.cat((history_data, future_data), dim=-1)
            batch, nodes, channels, window = full.shape
            if nodes != self.train_num_nodes:
                raise ValueError("Training input does not match the fixed training-node set")
            mu, logvar = self.vae.encoder(full.transpose(-1, -2).reshape(-1, window, channels))
            embedding = self.vae.reparameterize(mu, logvar)
            vae_loss = (-self.cfg["vae_loss_weight"]
                        * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)).mean()
            lam = self.cfg["anchor_lambda"]
            mixed = (lam * embedding.reshape(batch, nodes, -1)[:, self.mix_pair[0]]
                     + (1 - lam) * embedding.reshape(batch, nodes, -1)[:, self.mix_pair[1]])
            virtual = self.vae.decoder(mixed.reshape(-1, mixed.shape[-1]))
            virtual = virtual.transpose(-1, -2).reshape(batch, nodes, channels, window)
            if self.cfg["sim_loss"]:
                vae_loss = vae_loss + F.mse_loss(full[:, self.mix_pair[0]], virtual)
                vae_loss = vae_loss + F.mse_loss(full[:, self.mix_pair[1]], virtual)
            history = history_data.shape[-1]
            history_data = torch.cat((history_data, virtual[..., :history]), dim=1)
            future_data = torch.cat((future_data, virtual[..., history:]), dim=1)
        graph = self.graph_learner(history_data)
        sample, row, col = (graph > 0).nonzero().t()
        nodes = history_data.shape[1]
        # Node offsets prevent edges between independent samples.
        edges = torch.stack((row + sample * nodes, col + sample * nodes))
        weights = graph[sample, row, col]
        x = history_data.permute(0, 3, 1, 2).contiguous()
        x = self.st_block_1(x, edges, weights)
        x = self.st_block_2(x, edges, weights)
        prediction = self.output_layer(x.permute(0, 2, 1, 3).reshape(x.shape[0], nodes, -1))
        return prediction, future_data, embedding, vae_loss

