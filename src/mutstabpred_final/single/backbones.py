"""ESMFold and ProteinMPNN residue encoders."""
from pathlib import Path
import torch
from torch import nn
from .lora import inject_matching_lora, inject_all_lora
from .protein_mpnn import ProteinMPNNCore, load_official_checkpoint

ALPHABET="ACDEFGHIKLMNPQRSTVWY"
PROTEIN_ALPHABET=frozenset(ALPHABET+"X")

def validate_sequences(sequences):
    if not sequences: raise ValueError("at least one protein sequence is required")
    for i,sequence in enumerate(sequences):
        if not isinstance(sequence,str) or not sequence: raise ValueError(f"protein sequence {i} is empty or is not a string")
        invalid=sorted(set(sequence.upper())-PROTEIN_ALPHABET)
        if invalid: raise ValueError(f"protein sequence {i} contains unsupported residues: {''.join(invalid)}")

class FoldingBackbone(nn.Module):
    output_dim=1024
    def encode(self,sequences): raise NotImplementedError

class InverseFoldingBackbone(nn.Module):
    output_dim=128
    def encode(self,sequences,structures): raise NotImplementedError

class HuggingFaceESMFold(FoldingBackbone):
    """ESMFold trunk features with LoRA and a weighted layer mixture."""
    def __init__(self,weights="weights/esmfold",trunk_layers=(0,7,35,47),gradient_checkpointing=True,
                 lora_rank=16,lora_alpha=16,lora_dropout=.1,
                 lora_targets=("proj","o_proj","g_proj","mlp","linear_q","linear_k","linear_v","linear_o","linear_g"),
                 lora_location="all",tuning="lora"):
        super().__init__()
        if tuning!="lora" or lora_location!="all": raise ValueError("Single ESMFold supports only LoRA over all trunk blocks")
        if int(lora_rank)!=16 or float(lora_alpha)!=16.0: raise ValueError("ESMFold LoRA must use rank 16 and alpha 16")
        try:
            from transformers import AutoTokenizer,EsmForProteinFolding
        except ImportError as exc:
            raise ImportError("ESMFold requires transformers and locally installed model dependencies") from exc
        path=Path(weights)
        if not path.exists(): raise FileNotFoundError(f"ESMFold local weights not found: {path}")
        self.tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        self.model=EsmForProteinFolding.from_pretrained(str(path),local_files_only=True)
        self.trunk_layers=tuple(int(i) for i in trunk_layers)
        self.gradient_checkpointing=bool(gradient_checkpointing)
        self.layer_logits=nn.Parameter(torch.zeros(len(self.trunk_layers)),requires_grad=len(self.trunk_layers)>1)
        self.model.requires_grad_(False)
        blocks=self.model.trunk.blocks
        replaced=sum(inject_matching_lora(block,tuple(lora_targets),16,16,float(lora_dropout)) for block in blocks)
        if not replaced: raise ValueError("no selected ESMFold LoRA targets matched the local trunk")
        if gradient_checkpointing and hasattr(self.model,"gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

    def train(self,mode=True):
        super().train(mode)
        self.model.eval()
        self.model.trunk.blocks.train(mode)
        return self

    def _indices(self):
        count=len(self.model.trunk.blocks)
        values=tuple(i if i>=0 else count+i for i in self.trunk_layers)
        if any(i<0 or i>=count for i in values): raise ValueError(f"invalid selected ESMFold trunk layers {values} for {count} blocks")
        return values

    def encode(self,sequences):
        validate_sequences(sequences)
        sequences=[s.upper() for s in sequences]
        device=next(self.model.parameters()).device
        tokens=self.tokenizer(sequences,return_tensors="pt",padding=True,add_special_tokens=False).to(device)
        captured={}
        hooks=[]
        for index in self._indices():
            def capture(_module,_inputs,result,layer_index=index): captured[layer_index]=result[0] if isinstance(result,tuple) else result
            hooks.append(self.model.trunk.blocks[index].register_forward_hook(capture))
        try:
            with torch.autocast(device_type=device.type,enabled=False): output=self.model(**tokens)
        except IndexError as exc:
            raise RuntimeError(f"ESMFold structure output failed for lengths {[len(s) for s in sequences]}") from exc
        finally:
            for hook in hooks: hook.remove()
        indices=self._indices()
        if all(i in captured for i in indices):
            weights=torch.softmax(self.layer_logits,dim=0)
            states=sum(weights[j]*captured[i] for j,i in enumerate(indices))
        else: states=output.s_s
        mask=tokens["attention_mask"].bool(); plddt=output.plddt
        confidence=plddt[:,:,1 if plddt.shape[-1]>1 else 0] if plddt.ndim==3 else plddt
        structures={"positions":output.positions,"atom_mask":output.atom37_atom_exists,"plddt":plddt,
          "residue_confidence":(confidence.float()/100.0).clamp(0.0,1.0),"esm_state":states,
          "trunk_state":states,"pair_state":getattr(output,"s_z",None)}
        return states,mask,structures

class ProteinMPNNEncoder(InverseFoldingBackbone):
    """ProteinMPNN decoder hidden states with all encoder/decoder linears LoRA-tuned."""
    def __init__(self,checkpoint="weights/protein_mpnn/v_48_020.pt",hidden_dim=128,layers=3,neighbors=48,dropout=.1,
                 lora_rank=16,lora_alpha=16,lora_dropout=.1,lora_scope="all",lora_location="encoder_decoder",
                 output_state="decoder",decoding_strategy="current",decoding_ensemble_size=4,decoding_seed=42,
                 readout="hidden",confidence_aware=False,tuning="lora"):
        super().__init__()
        selected=(tuning=="lora" and int(lora_rank)==16 and float(lora_alpha)==16.0 and lora_scope=="all" and
                  lora_location=="encoder_decoder" and output_state=="decoder" and decoding_strategy=="current" and
                  readout=="hidden" and not confidence_aware)
        if not selected: raise ValueError("ProteinMPNN settings must match the selected encoder/decoder hidden-state LoRA path")
        if decoding_ensemble_size<1: raise ValueError("decoding_ensemble_size must be positive")
        self.decoding_ensemble_size=int(decoding_ensemble_size)
        self.decoding_seed=int(decoding_seed)
        path=Path(checkpoint)
        if not path.is_file(): raise FileNotFoundError(f"ProteinMPNN local checkpoint not found: {path}; downloads are disabled")
        self.model=ProteinMPNNCore(node_features=hidden_dim,edge_features=hidden_dim,hidden_dim=hidden_dim,
          num_encoder_layers=layers,num_decoder_layers=layers,k_neighbors=neighbors,augment_eps=0.0,dropout=dropout)
        load_official_checkpoint(self.model,path)
        self.model.requires_grad_(False)
        for layer in self.model.encoder_layers: inject_all_lora(layer,16,16,float(lora_dropout))
        for layer in self.model.decoder_layers: inject_all_lora(layer,16,16,float(lora_dropout))
        self.alphabet={aa:i for i,aa in enumerate(ALPHABET+"X")}

    def _confidence(self,structures,length,device):
        normalized=structures.get("residue_confidence")
        if normalized is not None: return normalized.to(device=device,dtype=torch.float32)[:,:length].clamp(0.0,1.0)
        plddt=structures.get("plddt")
        if plddt is None: return None
        plddt=plddt.to(device=device,dtype=torch.float32)
        if plddt.ndim==3: plddt=plddt[:,:,1 if plddt.shape[-1]>1 else 0]
        if plddt.ndim!=2: raise ValueError(f"unexpected pLDDT shape: {tuple(plddt.shape)}")
        return (plddt[:,:length]/100.0).clamp(0.0,1.0)

    def encode(self,sequences,structures):
        positions=structures["positions"]
        if positions.ndim==5: positions=positions[-1] if positions.shape[0]<=8 else positions[:,-1]
        if positions.shape[-2]<4: raise ValueError("ESMFold structure lacks N, CA, C and O coordinates")
        backbone=positions[:,:,:4].float(); batch,length=backbone.shape[:2]
        mask=torch.zeros((batch,length),dtype=torch.float32,device=backbone.device)
        tokens=torch.full((batch,length),20,dtype=torch.long,device=backbone.device)
        for row,sequence in enumerate(sequences):
            usable=min(length,len(sequence)); mask[row,:usable]=1
            tokens[row,:usable]=torch.tensor([self.alphabet.get(a,20) for a in sequence[:usable]],device=backbone.device)
        mask=mask*torch.isfinite(backbone).all(dim=(-1,-2)).float()
        backbone=torch.nan_to_num(backbone)
        residue_index=torch.arange(length,device=backbone.device).unsqueeze(0).expand(batch,-1)
        chain_labels=torch.ones((batch,length),dtype=torch.long,device=backbone.device)
        states=self.model.encode(backbone,tokens,mask,residue_index,chain_labels)
        return states*mask.unsqueeze(-1),mask.bool()