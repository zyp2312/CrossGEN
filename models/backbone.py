"""Temporal and Chebyshev graph convolutions derived from the archived ST-FiT implementation."""
# ST-FiT source: https://github.com/LzyFischer/InductiveST
# Original STGCN: https://github.com/VeritasYin/STGCN_IJCAI-18
# Align and CausalConv2d match hazdzz/STGCN model/layers.py at 5cfa82c.
# Those upstream portions use LGPL-2.1; see LICENSE.txt.
# CrossGEN refactors the surrounding code; this is not an unmodified upstream file.
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv

class TemporalConv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, act_func='glu'):
        super(TemporalConv, self).__init__()
        self.Kt = kernel_size
        self.c_in = in_channels
        self.c_out = out_channels
        self.align = Align(in_channels, out_channels)
        if act_func == 'glu' or act_func == 'gtu':
            self.causal_conv = CausalConv2d(in_channels=in_channels, out_channels=2 * out_channels, kernel_size=(kernel_size, 1), enable_padding=False, dilation=1)
        else:
            self.causal_conv = CausalConv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=(kernel_size, 1), enable_padding=False, dilation=1)
        self.act_func = act_func
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU()
        self.silu = nn.SiLU()

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        x_in = self.align(x)[:, :, self.Kt - 1:, :]
        x_causal_conv = self.causal_conv(x)
        if self.act_func == 'glu' or self.act_func == 'gtu':
            x_p = x_causal_conv[:, :self.c_out, :, :]
            x_q = x_causal_conv[:, -self.c_out:, :, :]
            if self.act_func == 'glu':
                x = torch.mul(x_p + x_in, self.sigmoid(x_q))
            else:
                x = torch.mul(self.tanh(x_p + x_in), self.sigmoid(x_q))
        elif self.act_func == 'relu':
            x = self.relu(x_causal_conv + x_in)
        elif self.act_func == 'leaky_relu':
            x = self.leaky_relu(x_causal_conv + x_in)
        elif self.act_func == 'silu':
            x = self.silu(x_causal_conv + x_in)
        else:
            raise NotImplementedError(f'ERROR: The activation function {self.act_func} is not implemented.')
        x = x.permute(0, 2, 3, 1)
        return x

class Align(nn.Module):

    def __init__(self, c_in, c_out):
        super(Align, self).__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.align_conv = nn.Conv2d(in_channels=c_in, out_channels=c_out, kernel_size=(1, 1))

    def forward(self, x):
        if self.c_in > self.c_out:
            x = self.align_conv(x)
        elif self.c_in < self.c_out:
            batch_size, _, timestep, n_vertex = x.shape
            x = torch.cat([x, torch.zeros([batch_size, self.c_out - self.c_in, timestep, n_vertex]).to(x)], dim=1)
        else:
            x = x
        return x

class CausalConv2d(nn.Conv2d):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, enable_padding=False, dilation=1, groups=1, bias=True):
        kernel_size = nn.modules.utils._pair(kernel_size)
        stride = nn.modules.utils._pair(stride)
        dilation = nn.modules.utils._pair(dilation)
        if enable_padding == True:
            self.__padding = [int((kernel_size[i] - 1) * dilation[i]) for i in range(len(kernel_size))]
        else:
            self.__padding = 0
        self.left_padding = nn.modules.utils._pair(self.__padding)
        super(CausalConv2d, self).__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0, dilation=dilation, groups=groups, bias=bias)

    def forward(self, input):
        if self.__padding != 0:
            input = F.pad(input, (self.left_padding[1], 0, self.left_padding[0], 0))
        result = super(CausalConv2d, self).forward(input)
        return result

class STConv(nn.Module):
    """Temporal/graph block operating on [batch,time,nodes,features]."""

    def __init__(self, num_nodes_list: list, in_channels: int, hidden_channels: int, out_channels: int, kernel_size: int, K: int, cfg: dict, normalization: str='sym', bias: bool=True):
        super(STConv, self).__init__()
        self.cfg = cfg
        self.num_nodes = num_nodes_list[-1]
        self.train_num_nodes = num_nodes_list[0]
        self.val_num_nodes = num_nodes_list[1]
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.K = K
        self.normalization = normalization
        self.bias = bias
        self._temporal_conv1 = TemporalConv(in_channels=in_channels, out_channels=hidden_channels, kernel_size=kernel_size)
        self._graph_conv = ChebConv(in_channels=hidden_channels, out_channels=hidden_channels, K=K, normalization=normalization, bias=bias)
        self._temporal_conv2 = TemporalConv(in_channels=hidden_channels, out_channels=out_channels, kernel_size=kernel_size)
        # Retain registered normalization parameters for source-checkpoint compatibility.
        self._layer_norm = nn.LayerNorm(hidden_channels)
        self._batch_norm = nn.BatchNorm2d(hidden_channels)
        self.dropout = nn.Dropout(cfg['dropout'])

    def forward(self, X: torch.FloatTensor, edge_index: torch.LongTensor, edge_weight: torch.FloatTensor=None) -> torch.FloatTensor:
        T_0 = self._temporal_conv1(X)
        if self.cfg['dynamic_graph']:
            T_0 = T_0.permute(1, 0, 2, 3).reshape(T_0.size(1), -1, T_0.size(3))
        else:
            T_0 = T_0.reshape(-1, T_0.size(2), T_0.size(3))
        T = self._graph_conv(T_0, edge_index, edge_weight)
        if self.cfg['dynamic_graph']:
            T = T.reshape(T.size(0), X.size(0), -1, T.size(-1)).permute(1, 0, 2, 3)
        else:
            T = T.reshape(X.size(0), -1, T.size(1), T.size(2))
        T = F.relu(T)
        T = self._temporal_conv2(T)
        T = T.permute(0, 2, 1, 3)
        if self.cfg['batch_norm']:
            T = self._batch_norm(T.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        T = self.dropout(T)
        T = T.permute(0, 2, 1, 3)
        return T

class FewNodeSTConv(STConv):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.residual_map = nn.Linear(self.hidden_channels, self.hidden_channels, bias=False)
        nn.init.xavier_uniform_(self.residual_map.weight, gain=0.1)
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x, edge_index, edge_weight, q):
        t0 = self._temporal_conv1(x)
        b, t, n, f = t0.shape
        flat = t0.permute(1, 0, 2, 3).reshape(t, b * n, f)
        base = self._graph_conv(flat, edge_index, edge_weight)
        base = base.reshape(t, b, n, f).permute(1, 0, 2, 3)
        contrast = torch.einsum('bij,btjf->btif', q, t0) - t0
        spatial = base + torch.tanh(self.residual_scale) * self.residual_map(contrast)
        result = self._temporal_conv2(F.relu(spatial))
        if self.cfg['batch_norm']:
            result = self._batch_norm(result.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        return self.dropout(result)
