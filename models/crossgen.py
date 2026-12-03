"""CrossGEN with histories [B,N,C,P] and forecasts [B,N,Q]."""
from __future__ import annotations
import torch
from torch import Tensor, nn
from models.backbone import FewNodeSTConv
from models.graph_generator import SimLearner
from models.residual import sparse_relation, build_provenance
from models.window_generator import VAE

class FewNodeSTFiT(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        spec = cfg['model']
        nodes = [int(cfg['train_node_ratio'] * spec['num_nodes'])] * 2 + [spec['num_nodes']]
        args = (spec['hidden_channels'], spec['hidden_channels'], spec['kernel_size'], spec['K'], cfg, spec['normalization'], spec['bias'])
        self.st_block_1 = FewNodeSTConv(nodes, spec['in_channels'], *args)
        self.st_block_2 = FewNodeSTConv(nodes, spec['hidden_channels'], *args)
        self.output_layer = nn.Linear(spec['hidden_channels'] * 4, spec['out_channels'])
        self.graph_learner = SimLearner(cfg)

    def forward(self, history: Tensor, provenance=None, *, return_aux=False):
        b, n, _, _ = history.shape
        graph = self.graph_learner(history)
        sample, row, col = (graph > 0).nonzero().t()
        # Offset each sample to keep its graph disjoint in the flattened batch.
        edges = torch.stack((row + sample * n, col + sample * n))
        weights = graph[sample, row, col]
        q = sparse_relation(history, self.graph_learner.fc, provenance)
        x = history.permute(0, 3, 1, 2).contiguous()
        x = self.st_block_1(x, edges, weights, q)
        x = self.st_block_2(x, edges, weights, q)
        prediction = self.output_layer(x.permute(0, 2, 1, 3).reshape(b, n, -1))
        return (prediction, q) if return_aux else prediction

class CrossGEN(FewNodeSTFiT):

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg
        self.train_num_nodes = int(cfg['train_node_ratio'] * cfg['model']['num_nodes'])
        self.vae = VAE(cfg)

    def forward(self, history_data: Tensor, future_data: Tensor | None=None, **kwargs):
        embedding = None
        vae_loss = history_data.new_zeros(())
        provenance = None
        # Virtual nodes use complete training windows; evaluation uses real histories only.
        if self.cfg.get('aug_node', False) and self.training:
            if future_data is None:
                raise ValueError('VAE augmentation requires training future_data')
            full_data = torch.cat((history_data, future_data), dim=-1)
            batch, n_real, channels, window = full_data.shape
            if window != int(self.cfg['window_size']):
                raise ValueError('VAE input window does not match configured window_size')
            sampling_weights = torch.ones(n_real, device=history_data.device)
            # Reuse the sampled parent indices across all windows in this batch.
            mix_pair = torch.stack((torch.multinomial(sampling_weights, n_real, replacement=True), torch.multinomial(sampling_weights, n_real, replacement=True)), dim=0)
            self.mix_pair = mix_pair
            transformed = full_data.transpose(-1, -2).reshape(-1, window, channels)
            mu, logvar = self.vae.encoder(transformed)
            embedding = self.vae.reparameterize(mu, logvar)
            vae_loss = torch.mean(-self.cfg.get('vae_loss_weight', 2) * torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1))
            lam = float(self.cfg['anchor_lambda'])
            mixed = lam * embedding.reshape(batch, n_real, -1)[:, mix_pair[0]] + (1.0 - lam) * embedding.reshape(batch, n_real, -1)[:, mix_pair[1]]
            decoded = self.vae.decoder(mixed.reshape(-1, mixed.shape[-1]))
            virtual = decoded.transpose(-1, -2).reshape(batch, n_real, channels, window)
            history_data = torch.cat((history_data, virtual[..., :history_data.shape[-1]]), dim=1)
            future_data = torch.cat((future_data, virtual[..., history_data.shape[-1]:]), dim=1)
            provenance = build_provenance(n_real, mix_pair.transpose(0, 1), lam).to(history_data.device)
            if self.cfg.get('sim_loss', False):
                left = full_data[:, mix_pair[0]]
                right = full_data[:, mix_pair[1]]
                if self.cfg.get('aug_loss', 'MSE') == 'MSE':
                    vae_loss = vae_loss + torch.nn.functional.mse_loss(left, virtual)
                    vae_loss = vae_loss + torch.nn.functional.mse_loss(right, virtual)
                elif self.cfg.get('aug_loss') == 'Contrastive':
                    vae_loss = vae_loss + torch.nn.functional.cosine_similarity(left, virtual).sum()
                    vae_loss = vae_loss + torch.nn.functional.cosine_similarity(right, virtual).sum()
        prediction = super().forward(history_data, provenance=provenance)
        return (prediction, future_data, embedding, vae_loss)
