"""ST-FiT window generator with one-shot encoding and decoding.

Recurrent layers remain registered for checkpoint and RNG compatibility:
removing their initialization changes later weights even with the same seed.
"""
# Adapted from ST-FiT: https://github.com/LzyFischer/InductiveST
# Upstream components: src/model/vae/; see README for license status.
import torch
from torch import nn

class Encoder(nn.Module):

    def __init__(self, cfg):
        super(Encoder, self).__init__()
        self.input_length = cfg['window_size']
        cfg = cfg['vae']
        self.input_dim = cfg['input_dim']
        self.hidden_dim = cfg['hidden_dim']
        self.latent_dim = cfg['latent_dim']
        self.num_layers = cfg['num_layers']
        self.dropout = cfg['dropout']
        self.lstm = nn.LSTM(input_size=self.input_dim, hidden_size=self.hidden_dim, num_layers=self.num_layers, dropout=self.dropout, batch_first=True)
        self.fc_mu = nn.Linear(self.hidden_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(self.hidden_dim, self.latent_dim)
        self.oneshot_fc_mu = nn.Linear(self.input_dim * self.input_length, self.latent_dim)
        self.oneshot_fc_logvar = nn.Linear(self.input_dim * self.input_length, self.latent_dim)

    def forward(self, x):
        x = x.reshape(-1, self.input_length * self.input_dim)
        mu = self.oneshot_fc_mu(x)
        logvar = self.oneshot_fc_logvar(x)
        return (mu, logvar)

class Decoder(nn.Module):

    def __init__(self, cfg):
        super(Decoder, self).__init__()
        self.window_size = cfg['window_size']
        self.input_length = cfg['window_size']
        cfg = cfg['vae']
        self.input_dim = cfg['input_dim']
        self.hidden_dim = cfg['hidden_dim']
        self.latent_dim = cfg['latent_dim']
        self.num_layers = cfg['num_layers']
        self.dropout = cfg['dropout']
        self.lstmcell = nn.LSTMCell(input_size=self.latent_dim, hidden_size=self.hidden_dim)
        self.output_fc = nn.Linear(self.hidden_dim, self.latent_dim)
        self.final_fc = nn.Linear(self.hidden_dim, self.input_dim)
        self.oneshot_fc = nn.Linear(self.latent_dim, self.input_dim * self.input_length)

    def forward(self, x):
        output = self.oneshot_fc(x)
        output = output.view(-1, self.input_length, self.input_dim)
        return output

class VAE(nn.Module):

    def __init__(self, cfg):
        super(VAE, self).__init__()
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)
        self.cfg = cfg

    def forward(self, x):
        B, N, C, L = x.shape
        x = x.transpose(-1, -2).reshape(-1, L, C)
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        z = self.decoder(z)
        z = z.transpose(-1, -2).reshape(B, N, C, L)
        return (z, mu, logvar)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std * self.cfg['vae'].get('variance', 0.1)

