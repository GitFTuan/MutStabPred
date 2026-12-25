"""Single mutation model with Fold and Inverse scoring heads."""
import torch
from torch import nn
from ..config import load_config
from .backbones import HuggingFaceESMFold, ProteinMPNNEncoder
from .enhancer import TrunkPairStateEnhancer
from .head import WTReferenceMutationHead, AA_INDEX

class SingleMutationModel(nn.Module):
    def __init__(self, fold=None, inverse=None, config=None):
        super().__init__()
        config=load_config() if config is None else config
        model_config=config.get("model",config)
        fold_cfg=model_config.get("protein_backbone",{})
        inverse_cfg=model_config.get("inverse_folding_backbone",{})
        rep=model_config.get("representation",{})
        fusion=model_config.get("fusion",{})
        enhancer=model_config.get("structural_enhancer",{})
        head=model_config.get("prediction_head",{})
        if rep.get("type")!="joint_fold_inverse" or rep.get("normalization")!="layer_norm" or rep.get("rewiring_enabled") is not False:
            raise ValueError("Single representation must be joint fold/inverse with LayerNorm and no rewiring")
        if fusion.get("type")!="prediction_level_residual_sum" or float(fusion.get("fold_weight",1.0))!=1.0 or float(fusion.get("fold_dropout",0.0))!=0.0 or float(fusion.get("inverse_dropout",0.0))!=0.0:
            raise ValueError("Single fusion must use the selected prediction-level residual sum without branch dropout")
        if (enhancer.get("type")!="trunk_pair_state_attention_bias" or enhancer.get("mask_padded_residues") is not True or
            int(enhancer.get("pair_state_dim",128))!=128 or int(enhancer.get("pair_adapter_dim",16))!=16 or
            int(enhancer.get("attention_bias_heads",8))!=int(enhancer.get("attention_heads",8)) or
            int(enhancer.get("hidden_dim",256))!=int(rep.get("hidden_dim",256)) or
            enhancer.get("normalization")!="layer_norm_pre_and_post" or enhancer.get("residual_gate")!="sigmoid_scalar" or
            float(enhancer.get("residual_gate_initial_logit",-2.0))!=-2.0):
            raise ValueError("Single enhancer must use masked ESMFold trunk pair-state attention bias")
        if (head.get("type")!="wt_reference_context_conditioned_single_substitution_score" or head.get("wt_reference_subtraction") is not True or head.get("output_masking") is not True or head.get("local_context") is not True or head.get("global_context")!="masked_mean" or head.get("context_order")!=["local_residue","mutant_amino_acid_embedding","global_context"] or int(head.get("mutant_amino_acid_embedding_size",20))!=20 or int(head.get("mutant_amino_acid_embedding_dim",256))!=256 or head.get("score_mlp")!=[768,256,"gelu","dropout_0.1",1]):
            raise ValueError("Single prediction head must use WT-reference subtraction and output masking")
        if int(inverse_cfg.get("encoder_layers",3))!=int(inverse_cfg.get("decoder_layers",3)):
            raise ValueError("selected ProteinMPNN encoder and decoder layer counts must match")
        self.fold=fold or HuggingFaceESMFold(
            weights=fold_cfg.get("weights","weights/esmfold"),
            trunk_layers=tuple(fold_cfg.get("trunk_layers",(0,7,35,47))),
            gradient_checkpointing=fold_cfg.get("gradient_checkpointing",True),
            lora_rank=fold_cfg.get("lora_rank",16),lora_alpha=fold_cfg.get("lora_alpha",16),
            lora_dropout=fold_cfg.get("lora_dropout",.1),lora_targets=tuple(fold_cfg.get("lora_targets",())),
            lora_location=fold_cfg.get("lora_location","all"),tuning=fold_cfg.get("tuning","lora"))
        self.inverse=inverse or ProteinMPNNEncoder(
            checkpoint=inverse_cfg.get("weights","weights/protein_mpnn/v_48_020.pt"),
            hidden_dim=int(inverse_cfg.get("hidden_dim",128)),layers=int(inverse_cfg.get("encoder_layers",3)),
            neighbors=int(inverse_cfg.get("neighbors",48)),dropout=float(inverse_cfg.get("dropout",0.1)),
            lora_rank=int(inverse_cfg.get("lora_rank",16)),lora_alpha=float(inverse_cfg.get("lora_alpha",16)),
            lora_dropout=float(inverse_cfg.get("lora_dropout",.1)),lora_scope=inverse_cfg.get("lora_scope","all"),
            lora_location=inverse_cfg.get("lora_location","encoder_decoder"),output_state=inverse_cfg.get("output_state","decoder"),
            decoding_strategy=inverse_cfg.get("decoding_strategy","current"),
            decoding_ensemble_size=int(inverse_cfg.get("decoding_ensemble_size",4)),
            decoding_seed=int(inverse_cfg.get("decoding_seed",42)),readout=inverse_cfg.get("readout","hidden"),
            confidence_aware=bool(inverse_cfg.get("confidence_aware",False)),tuning=inverse_cfg.get("tuning","lora"))
        projection_dim=int(rep.get("branch_projection_dim",128)); hidden_dim=int(rep.get("hidden_dim",256))
        if int(rep.get("fold_output_dim",1024))!=int(self.fold.output_dim) or int(rep.get("inverse_output_dim",128))!=int(self.inverse.output_dim):
            raise ValueError("backbone representation widths differ from single.yaml")
        self.fold_branch_project=nn.Linear(int(self.fold.output_dim),projection_dim)
        self.inverse_branch_project=nn.Linear(int(self.inverse.output_dim),projection_dim)
        self.fold_branch_norm=nn.LayerNorm(projection_dim)
        self.inverse_branch_norm=nn.LayerNorm(projection_dim)
        # Keep this projection to preserve checkpoint parameter names.
        self.project=nn.Sequential(nn.Linear(projection_dim,hidden_dim),nn.LayerNorm(hidden_dim),nn.GELU())
        self.fold_branch_to_hidden=nn.Sequential(nn.Linear(projection_dim,hidden_dim),nn.LayerNorm(hidden_dim),nn.GELU())
        self.inverse_branch_to_hidden=nn.Sequential(nn.Linear(projection_dim,hidden_dim),nn.LayerNorm(hidden_dim),nn.GELU())
        self.structural_enhancer=TrunkPairStateEnhancer(
            hidden_dim,int(enhancer.get("attention_heads",8)),float(enhancer.get("dropout",0.1)),
            int(enhancer.get("pair_state_dim",128)),int(enhancer.get("pair_adapter_dim",16)),
            float(enhancer.get("residual_gate_initial_logit",-2.0)))
        head_dropout=float(head.get("dropout",enhancer.get("dropout",0.1)))
        self.fold_head=WTReferenceMutationHead(hidden_dim,head_dropout)
        self.inverse_head=WTReferenceMutationHead(hidden_dim,head_dropout)
        if fusion.get("inverse_residual_scale_trainable") is not True: raise ValueError("selected residual scale must be trainable")
        self.inverse_residual_scale=nn.Parameter(torch.tensor(float(fusion.get("inverse_residual_scale_initial",1.0))))
        # Freeze the trunk layer mixture used by Single.
        if hasattr(self.fold,"layer_logits"):
            self.fold.layer_logits.requires_grad_(False)

    def _encode_intermediates(self,sequences):
        fold_state,fold_mask,structures=self.fold.encode(sequences)
        inverse_state,inverse_mask=self.inverse.encode(sequences,structures)
        length=min(fold_state.shape[1],inverse_state.shape[1])
        fold_state,inverse_state=fold_state[:,:length],inverse_state[:,:length]
        mask=fold_mask[:,:length]&inverse_mask[:,:length]
        fold_projected=self.fold_branch_norm(self.fold_branch_project(fold_state))
        inverse_projected=self.inverse_branch_norm(self.inverse_branch_project(inverse_state))
        fold_hidden=self.fold_branch_to_hidden(fold_projected)
        inverse_hidden=self.inverse_branch_to_hidden(inverse_projected)
        fused_hidden=self.project((fold_projected+inverse_projected)*0.5)*mask.unsqueeze(-1)
        fold_enhanced=self.structural_enhancer(fold_hidden,mask,structures)
        inverse_enhanced=self.structural_enhancer(inverse_hidden,mask,structures)
        return {"fold_state":fold_state,"inverse_state":inverse_state,
                "fold_projected":fold_projected,"inverse_projected":inverse_projected,
                "fold_residues":fold_enhanced,"inverse_residues":inverse_enhanced,
                "fused_residues":fused_hidden,"mask":mask,"structures":structures}

    def landscape(self,sequences):
        values=self._encode_intermediates(sequences)
        fold_score=self.fold_head(values["fold_residues"],sequences,values["mask"])
        inverse_score=self.inverse_head(values["inverse_residues"],sequences,values["mask"])
        values["prediction_landscape"]=fold_score+self.inverse_residual_scale*inverse_score
        return values

    def forward(self,batch):
        sequences=[str(s).upper() for s in batch["wt_sequence"]]
        values=self.landscape(sequences)
        predictions=[]
        for index,mutation in enumerate(batch["mutations"]):
            protein_index=0
            if len(sequences)>1:
                protein_index=batch["protein_index"][index]
            position=int(mutation["position"])
            mutant=str(mutation["mt"]).upper()
            if position<0 or position>=len(sequences[protein_index]):
                raise ValueError(f"mutation position {position} is outside its WT sequence")
            if sequences[protein_index][position] != str(mutation["wt"]).upper():
                raise ValueError(f"wild-type mismatch at zero-based position {position}")
            if mutant not in AA_INDEX: raise ValueError(f"unsupported mutant amino acid: {mutant}")
            predictions.append(values["prediction_landscape"][protein_index,position,AA_INDEX[mutant]])
        prediction=torch.stack(predictions) if predictions else values["prediction_landscape"].new_empty((0,))
        return prediction

    def trainable_manifest(self):
        return [{"parameter_pattern":name,"trainable":bool(parameter.requires_grad),
                 "source_behavior":"selected Single contract parameter" if parameter.requires_grad else "frozen base or unused branch",
                 "parameter_count":parameter.numel()} for name,parameter in self.named_parameters()]
