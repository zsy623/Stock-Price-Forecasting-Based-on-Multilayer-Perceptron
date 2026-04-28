import torch
import torch.nn as nn

class Linear(nn.Module):
    def __init__(self, time_steps, channels):
        super(Linear, self).__init__()
        # 将时间步和特征维度展平，直接映射到输出
        self.flatten_dim = time_steps * channels
        self.linear = nn.Linear(self.flatten_dim, 1)

    def forward(self, x):
        # x shape: (batch_size, time_steps, channels)
        # 展平输入: (batch_size, time_steps * channels)
        x = x.reshape(x.size(0), -1)
        return self.linear(x)