"""Amino-acid scoring with wild-type reference subtraction."""
import torch
from torch import nn

AMINO_ACIDS="ACDEFGHIKLMNPQRSTVWY"
AA_INDEX={aa:i for i,aa in enumerate(AMINO_ACIDS)}

class WTReferenceMutationHead(nn.Module):
    def __init__(self,hidden_dim=256,dropout=0.1):
        super().__init__()
        self.amino_acid=nn.Embedding(20,hidden_dim)
        self.score=nn.Sequential(nn.Linear(hidden_dim*3,hidden_dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,1))

    def absolute_scores(self,residues,mask):
        batch,length,hidden=residues.shape
        global_state=(residues*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        global_expanded=global_state[:,None].expand(-1,length,-1)
        target=self.amino_acid.weight.view(1,1,20,hidden).expand(batch,length,-1,-1)
        local=residues.unsqueeze(2).expand(-1,-1,20,-1)
        global_context=global_expanded.unsqueeze(2).expand(-1,-1,20,-1)
        score_input=torch.cat([local,target,global_context],-1)
        return self.score(score_input).squeeze(-1)

    def forward(self,residues,sequences,mask):
        batch,length,_=residues.shape
        absolute=self.absolute_scores(residues,mask)
        wt_index=torch.zeros((batch,length),dtype=torch.long,device=residues.device)
        for row,sequence in enumerate(sequences):
            if len(sequence)>length: raise ValueError("sequence length exceeds encoded residue length")
            wt_index[row,:len(sequence)]=torch.tensor([AA_INDEX.get(a,0) for a in sequence.upper()],device=residues.device)
        reference=absolute.gather(2,wt_index.unsqueeze(-1))
        return (absolute-reference)*mask.unsqueeze(-1)