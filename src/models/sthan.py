import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv

class Attention(nn.Module):
    def __init__(self, num_stocks, dimensions, attention_type='general'):
        super(Attention, self).__init__()
        self.num_stocks = num_stocks
        
        if attention_type not in ['dot', 'general']:
            raise ValueError('Invalid attention type selected.')

        self.attention_type = attention_type
        if self.attention_type == 'general':
            self.linear_in = nn.Linear(dimensions, dimensions, bias=False)

        self.linear_out = nn.Linear(dimensions * 2, dimensions, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.tanh = nn.Tanh()
        
        # 将原代码中写死的 1026/1737 替换为动态的 num_stocks
        self.ae = nn.Parameter(torch.FloatTensor(num_stocks, 1, 1))
        self.ab = nn.Parameter(torch.FloatTensor(num_stocks, 1, 1))

    def forward(self, query, context):
        batch_size, output_len, dimensions = query.size()
        query_len = context.size(1)

        if self.attention_type == "general":
            query = query.reshape(batch_size * output_len, dimensions)
            query = self.linear_in(query)
            query = query.reshape(batch_size, output_len, dimensions)

        attention_scores = torch.bmm(query, context.transpose(1, 2).contiguous())

        attention_scores = attention_scores.view(batch_size * output_len, query_len)
        attention_weights = self.softmax(attention_scores)
        attention_weights = attention_weights.view(batch_size, output_len, query_len)

        mix = attention_weights * (context.permute(0, 2, 1))

        # 确保 tensor 在当前设备上
        delta_t = torch.flip(torch.arange(0, query_len), [0]).type(torch.float32).to(query.device)
        delta_t = delta_t.repeat(self.num_stocks, 1).reshape(self.num_stocks, 1, query_len)
        
        bt = torch.exp(-1 * self.ab * delta_t)
        term_2 = F.relu(self.ae * mix * bt)
        mix = torch.sum(term_2 + mix, -1).unsqueeze(1)
        combined = torch.cat((mix, query), dim=2)
        combined = combined.view(batch_size * output_len, 2 * dimensions)

        output = self.linear_out(combined).view(batch_size, output_len, dimensions)
        output = self.tanh(output)

        return output, attention_weights


class gru(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(gru, self).__init__()
        self.gru1 = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        
    def forward(self, inputs):
        full, last = self.gru1(inputs)
        return full, last


class STHAN_SR(nn.Module):
    def __init__(self, num_stocks, fea_dim, hidden_dim=32):
        super(STHAN_SR, self).__init__()
        self.num_stocks = num_stocks
        
        self.grup = gru(fea_dim, hidden_dim)
        self.attention = Attention(num_stocks, hidden_dim)
        
        # 超图卷积层 (PyG)
        self.hatt1 = HypergraphConv(hidden_dim, hidden_dim, use_attention=True, heads=4, concat=False, negative_slope=0.2, dropout=0.5, bias=True)
        self.hatt2 = HypergraphConv(hidden_dim, hidden_dim, use_attention=True, heads=1, concat=False, negative_slope=0.2, dropout=0.5, bias=True)
        
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, price_input, e):
        # price_input shape: [num_stocks, seq_len, fea_dim]
        context, query = self.grup(price_input)
        
        # 将 query resize，原作者使用 [num_stocks, 1, hidden_dim] 
        query = query.reshape(self.num_stocks, 1, -1)
        
        output, weights = self.attention(query, context)
        output = output.reshape(self.num_stocks, -1)
        
        # ================= 修复 AttributeError 的新增代码 =================
        # 引入 PyG 自带的 scatter 工具
        from torch_geometric.utils import scatter
        
        # e 的形状是 [2, num_connections]，e[0] 是节点(股票)索引，e[1] 是超边(行业)索引
        # 根据超边索引 e[1]，把属于同一超边的节点特征 output[e[0]] 聚合并求平均，得到超边特征
        hyperedge_attr = scatter(output[e[0]], e[1], dim=0, reduce='mean')
        
        # 将 hyperedge_attr 显式传入
        x = F.leaky_relu(self.hatt1(output, e, hyperedge_attr=hyperedge_attr), 0.2)
        
        # 第二层超图卷积同样需要传入最新的超边特征
        hyperedge_attr2 = scatter(x[e[0]], e[1], dim=0, reduce='mean')
        x = F.leaky_relu(self.hatt2(x, e, hyperedge_attr=hyperedge_attr2), 0.2)
        # ==============================================================
        
        return F.leaky_relu(self.linear(x))