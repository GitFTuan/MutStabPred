"""Pair-biased residue attention with a gated residual connection."""
import torch
from torch import nn

class TrunkPairStateEnhancer(nn.Module):
    def __init__(self, hidden_dim=256, heads=8, dropout=0.1, pair_dim=128, pair_feature_dim=16, gate_logit=-2.0):
        super().__init__()
        if hidden_dim % heads: raise ValueError("hidden_dim must be divisible by attention heads")
        self.heads=heads
        self.input_norm=nn.LayerNorm(hidden_dim)
        self.attention=nn.MultiheadAttention(hidden_dim,heads,dropout=dropout,batch_first=True)
        self.pair_adapter=nn.Linear(pair_dim,pair_feature_dim,bias=False)
        self.pair_bias=nn.Linear(pair_feature_dim,heads,bias=False)
        self.gate_logit=nn.Parameter(torch.tensor(float(gate_logit)))
        self.output_norm=nn.LayerNorm(hidden_dim)

    def attention_bias(self,residues,mask,structures):
        batch,length,_=residues.shape
        if not structures or structures.get("pair_state") is None:
            raise ValueError("trunk pair-state enhancer requires ESMFold pair_state")
        pair=structures["pair_state"][:,:length,:length].to(device=residues.device,dtype=residues.dtype)
        bias=self.pair_bias(self.pair_adapter(pair)).permute(0,3,1,2)
        valid=mask.bool().unsqueeze(1)&mask.bool().unsqueeze(2)
        blocked=~valid
        diagonal=torch.eye(length,dtype=torch.bool,device=residues.device).unsqueeze(0)
        blocked=blocked&~diagonal
        bias=bias.masked_fill(blocked.unsqueeze(1),float("-inf"))
        return bias.reshape(batch*self.heads,length,length)

    def forward(self,residues,mask,structures):
        normalized=self.input_norm(residues)
        bias=self.attention_bias(normalized,mask,structures)
        padding=torch.zeros_like(mask,dtype=normalized.dtype).masked_fill(~mask.bool(),float("-inf"))
        enhanced,_=self.attention(normalized,normalized,normalized,key_padding_mask=padding,attn_mask=bias,need_weights=False)
        return self.output_norm(residues+torch.sigmoid(self.gate_logit)*enhanced)*mask.unsqueeze(-1)