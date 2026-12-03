"""History-dependent stochastic graph generation."""
# Adapted from ST-FiT: https://github.com/LzyFischer/InductiveST
# Upstream component: src/model/graph_learner/simlearner.py; see README for license status.
import torch
from torch import nn
import torch.nn.functional as F

def normalize_similarity(similarity):
    lower = similarity.amin(dim=(-2, -1), keepdim=True)
    upper = similarity.amax(dim=(-2, -1), keepdim=True)
    span = (upper - lower).clamp_min(torch.finfo(similarity.dtype).eps)
    return (similarity - lower) / span

class SimLearner(nn.Module):

    def __init__(self, cfg):
        super(SimLearner, self).__init__()
        self.cfg = cfg
        self.fc = nn.Linear(cfg['input_size'] * (cfg['window_size'] - cfg['horizon']), cfg['graph']['hidden_dim'])
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        # Keep optional-mode parameters and initialization order for checkpoint/RNG compatibility.
        self.cat_linear = nn.Linear(cfg['graph']['hidden_dim'] * 2, 1)

    def forward(self, x):
        """Map history [batch,nodes,channels,time] to adjacency scores."""
        x = x.reshape(x.shape[0], x.shape[1], x.shape[-1] * x.shape[-2])
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=2)
        if self.cfg['graph']['node2edge_type'] == 'cat':
            x_expand = x.unsqueeze(1).expand(-1, x.shape[1], -1, -1)
            x_expand_t = x_expand.transpose(1, 2)
            pre_similarity_matrix = torch.cat([x_expand, x_expand_t], dim=-1)
            similarity_matrix = self.tanh(self.cat_linear(pre_similarity_matrix)).squeeze(-1)
        elif self.cfg['graph']['node2edge_type'] == 'cosine':
            similarity_matrix = torch.bmm(x, x.transpose(1, 2))
        if not self.cfg['dynamic_graph']:
            similarity_matrix = torch.mean(similarity_matrix, dim=0)
            if self.cfg['random_graph']:
                similarity_matrix = torch.randn(similarity_matrix.shape).to(similarity_matrix.device)
        if self.cfg['gumbel_softmax']:
            if self.cfg['sparse_threshold'] != 0:
                if self.cfg['aug_node'] == True:
                    similarity_matrix = similarity_matrix - self.cfg['sparse_threshold']
                if self.cfg.get('graph_normalization', 'sample') == 'batch':
                    similarity_matrix = (similarity_matrix - similarity_matrix.min()) / (similarity_matrix.max() - similarity_matrix.min())
                else:
                    similarity_matrix = normalize_similarity(similarity_matrix)
                similarity_matrix = similarity_matrix - self.cfg['sparse_threshold']
            tmp_matrix = -similarity_matrix
            # Preserve ST-FiT's exponentiated scores as logits, including stochastic evaluation.
            similarity_matrix = torch.exp(torch.stack([similarity_matrix, tmp_matrix], dim=-1) * 10)
            similarity_matrix = F.gumbel_softmax(similarity_matrix, tau=self.cfg['gumbel_tau'], hard=True)[..., 0]
        if self.cfg.get('no_graph', False):
            similarity_matrix = torch.zeros_like(similarity_matrix)
        return similarity_matrix
