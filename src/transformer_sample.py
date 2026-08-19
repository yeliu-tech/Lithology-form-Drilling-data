import torch
import torch.nn as nn


class SimpleTransformerClassifier(nn.Module):
    """
    一个简化版的 Transformer 分类模型，用于二维输入（如 CWT 特征 + 缩放特征矩阵）。

    参数说明:
    ----------
    input_dim : int
        每个时间步的特征维度（通常等于输入的宽度或展平后的维度）。
    num_classes : int
        分类任务的类别数。
    num_layers : int
        Transformer Encoder 堆叠的层数。
    num_heads : int
        多头注意力的头数。
    hidden_dim : int
        Transformer 中前馈网络的隐藏层维度。
    dropout : float
        Dropout 概率。
    """
    def __init__(self, input_dim, num_classes, num_layers=2, num_heads=4, hidden_dim=128, dropout=0.1):
        super(SimpleTransformerClassifier, self).__init__()

        # 线性投影，把输入特征映射到 hidden_dim
        self.embedding = nn.Linear(input_dim, hidden_dim)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 分类头
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        """
        前向传播

        输入:
        ----------
        x : torch.Tensor
            输入张量，形状 (batch_size, channels, height, width)

        输出:
        ----------
        out : torch.Tensor
            分类结果，形状 (batch_size, num_classes)
        """

        if x.dim() == 3:
            x = x.unsqueeze(1)

        batch_size, channels, height, width = x.shape

        # 展平 (channels, height) 作为序列长度，width 作为特征维度
        # seq_len = channels * height
        x = x.view(batch_size, channels * height, width)

        # 映射到 hidden_dim
        x = self.embedding(x)  # (batch, seq_len, hidden_dim)

        # Transformer 编码
        x = self.transformer_encoder(x)  # (batch, seq_len, hidden_dim)

        # 取序列平均池化作为整体特征
        x = x.mean(dim=1)  # (batch, hidden_dim)

        # 分类输出
        out = self.fc(x)  # (batch, num_classes)
        return out

# class SimpleTransformerClassifier(nn.Module):
#     def __init__(self, input_dim, num_classes, num_layers=1, num_heads=2, hidden_dim=64, dropout=0.2):
#         super().__init__()
#         self.embedding = nn.Linear(input_dim, hidden_dim)
#         self.layernorm = nn.LayerNorm(hidden_dim)
#         self.dropout = nn.Dropout(dropout)
#
#         encoder_layer = nn.TransformerEncoderLayer(
#             d_model=hidden_dim,
#             nhead=num_heads,
#             dim_feedforward=hidden_dim * 2,
#             dropout=dropout,
#             batch_first=True
#         )
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#         self.fc = nn.Linear(hidden_dim, num_classes)
#
#     def forward(self, x):
#         # x: (batch_size, seq_len, feature_dim)
#         x = self.embedding(x)
#         x = self.layernorm(x)
#         x = self.dropout(x)
#         x = self.transformer_encoder(x)
#         # 平均 + 最大池化
#         x = (x.mean(dim=1) + x.max(dim=1).values) / 2
#         out = self.fc(x)
#         return out
