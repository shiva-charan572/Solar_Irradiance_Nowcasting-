import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super().__init__()

        padding = kernel_size // 2
        self.hidden_dim = hidden_dim

        self.conv = nn.Conv2d(
            input_dim + hidden_dim,
            4 * hidden_dim,
            kernel_size,
            padding=padding
        )

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)

        gates = self.conv(combined)

        i, f, o, g = torch.chunk(gates, 4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


class ConvLSTMNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.cell = ConvLSTMCell(
            input_dim=3,
            hidden_dim=32,
            kernel_size=3
        )

        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        b, t, c, h, w = x.shape

        h_state = torch.zeros(b, 32, h, w, device=x.device)
        c_state = torch.zeros(b, 32, h, w, device=x.device)

        for step in range(t):
            h_state, c_state = self.cell(
                x[:, step],
                h_state,
                c_state
            )

        out = torch.sigmoid(self.out(h_state))

        return out