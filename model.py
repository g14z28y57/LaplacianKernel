import torch.nn as nn


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, num_layer=2, hidden_dim=64):
        super(DQN, self).__init__()
        self.layers = nn.ModuleList([nn.Linear(state_dim, hidden_dim), nn.ReLU()])
        for _ in range(num_layer):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.layers.append(nn.ReLU())
        self.layers.append(nn.Linear(hidden_dim, action_dim))
        # self.layers.append(nn.Softmax(dim=-1))

    def forward(self, x):
        x = x.float()
        for layer in self.layers:
            x = layer(x)
        return x
