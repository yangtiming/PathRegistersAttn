import torch
import torch.nn as nn


class RegisterAttention(nn.Module):
    """Register attention: pools the R registers of a tile into one tile embedding.

        h_i   = ReLU(W1 r_i + b1)
        s_i   = w^T (tanh(V h_i) * sigmoid(U h_i))
        alpha = softmax_i(s_i)
        p     = sum_i alpha_i r_i
        z     = lambda * mean_i(r_i) + (1 - lambda) * p

    Input:  registers (N, R, D).  Output: z (N, D).
    The module is placed in front of the downstream head and trained with it.
    """

    def __init__(self, dim, hidden=512, att=256, dropout=0.25, mix_lambda=0.75):
        super().__init__()
        self.mix_lambda = mix_lambda
        self.fc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.att_a = nn.Sequential(nn.Linear(hidden, att), nn.Tanh(), nn.Dropout(dropout))
        self.att_b = nn.Sequential(nn.Linear(hidden, att), nn.Sigmoid(), nn.Dropout(dropout))
        self.att_c = nn.Linear(att, 1)

    def forward(self, regs, return_weights=False):
        regs = regs.float()
        h = self.fc(regs)
        s = self.att_c(self.att_a(h) * self.att_b(h)).squeeze(-1)    # (N, R)
        alpha = torch.softmax(s, dim=1)
        p = (alpha.unsqueeze(-1) * regs).sum(1)                       # (N, D)
        z = self.mix_lambda * regs.mean(1) + (1 - self.mix_lambda) * p
        return (z, alpha) if return_weights else z


class FMRegisterAttention(nn.Module):
    """Frozen foundation model -> registers -> register attention -> tile embedding z (B, D).
    `name` is one of fm.FMS. Only the register attention is trained."""

    def __init__(self, name, device="cuda", **kwargs):
        super().__init__()
        from fm import load_fm
        self.registers, self.dim, self.n_registers, self.norm = load_fm(name, device)
        self.attn = RegisterAttention(self.dim, **kwargs).to(device)

    def forward(self, x):
        with torch.no_grad():
            regs = self.registers(x)
        return self.attn(regs)
