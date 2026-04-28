import torch
import torch.nn as nn
import torch.nn.functional as F

class TGC(nn.Module):
    """
    Temporal Graph Convolution (TGC) implementation based on RSR paper.
    Corresponds to Equation 11 & 12 in the paper.
    """
    def __init__(self, relation_dim, hidden_dim):
        super(TGC, self).__init__()
        # Eq 12: phi(w^T * a_ji + b)
        # We assume relation_encoding is (N, N, K)
        self.relation_linear = nn.Linear(relation_dim, 1)
        self.activation = nn.LeakyReLU(0.2)

    def forward(self, sequential_emb, relation_encoding):
        """
        Args:
            sequential_emb: (N, hidden_dim) - embeddings from LSTM
            relation_encoding: (N, N, relation_dim) - multi-hot relation tensor
        Returns:
            revised_emb: (N, hidden_dim)
        """
        N, H = sequential_emb.shape
        device = sequential_emb.device

        # 1. Similarity Term: e_i^t * e_j^t (Eq 12)
        # Shape: (N, N)
        similarity = torch.mm(sequential_emb, sequential_emb.t())

        # 2. Relation Importance Term: phi(w^T a_ji + b) (Eq 12)
        # Input: (N, N, K) -> Linear -> (N, N, 1) -> Squeeze -> (N, N)
        relation_strength_raw = self.relation_linear(relation_encoding).squeeze(-1)
        relation_importance = self.activation(relation_strength_raw)

        # 3. Combined Strength: g(a_ji, e_i, e_j)
        # Shape: (N, N)
        g = similarity * relation_importance

        # 4. Masking & Normalization (Eq 11)
        # Calculate binary adjacency for normalization term d_j
        # Sum over K relations to see if ANY relation exists between i and j
        # Shape: (N, N)
        has_relation = (torch.sum(relation_encoding, dim=2) > 0).float()
        
        # Apply mask: Only keep strength where relations exist
        g_masked = g * has_relation

        # Calculate degree d_j (number of stocks j relates to)
        # Note: In Eq 11, the sum is over j. "d_j is the number of stocks satisfying the condition".
        # This usually means the out-degree of j (if directed) or degree (if undirected).
        # We calculate column sum for d_j (fixing j, summing over valid i? 
        # Actually Eq 9 says sum_{j} (1/d_j) * e_j. 
        # It implies normalizing the source node's contribution.
        d_j = torch.sum(has_relation, dim=0, keepdim=True) + 1e-6 # (1, N)
        
        # Weight matrix for propagation
        # W_ji = g_ji / d_j
        propagation_weight = g_masked / d_j

        # 5. Propagation
        # \bar{e}_i = sum_j (W_ji * e_j)
        # Matrix multiplication: (N, N) @ (N, H) -> (N, H)
        revised_emb = torch.mm(propagation_weight, sequential_emb)

        return revised_emb

class RSR(nn.Module):
    def __init__(self, num_stocks, input_dim, hidden_dim, relation_dim, dropout=0.0):
        super(RSR, self).__init__()
        self.hidden_dim = hidden_dim
        
        # Sequential Embedding Layer: LSTM
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        
        # Relational Embedding Layer: TGC
        self.tgc = TGC(relation_dim, hidden_dim)
        
        # Prediction Layer
        # Concatenate sequential and relational embeddings: 2 * hidden_dim
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)

        # Placeholders for relation data (to be set during training/inference)
        self.relation_encoding = None

    def set_relation_data(self, relation_encoding):
        """
        Set the static relation graph data.
        Args:
            relation_encoding: Tensor (N, N, K)
        """
        self.relation_encoding = relation_encoding

    def forward(self, x):
        """
        Args:
            x: (N, T, D) - Batch of time series features for ALL stocks
        Returns:
            prediction: (N, 1)
        """
        # 1. Sequential Embedding
        # LSTM output: (N, T, H), (h_n, c_n)
        # We take the last hidden state: (N, H)
        lstm_out, _ = self.lstm(x)
        sequential_emb = lstm_out[:, -1, :] 
        
        # 2. Relational Embedding
        if self.relation_encoding is None:
            raise ValueError("Relation encoding not set. Call set_relation_data() first.")
        
        # Ensure relation encoding is on the same device
        if self.relation_encoding.device != x.device:
            self.relation_encoding = self.relation_encoding.to(x.device)

        relational_emb = self.tgc(sequential_emb, self.relation_encoding)

        # 3. Prediction
        # Concat: (N, 2*H)
        combined = torch.cat([sequential_emb, relational_emb], dim=1)
        combined = self.dropout(combined)
        combined = self.leaky_relu(combined)
        
        # Output score
        prediction = self.fc(combined) # (N, 1)
        
        return prediction