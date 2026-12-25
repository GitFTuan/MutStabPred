"""Explicit, fail-closed key mapping from the reference Single checkpoint."""
DROP_PREFIXES=("single_head.","pair_head.")
RENAMES=(("stage4_fold_to_hidden.","fold_branch_to_hidden."),
         ("stage4_inverse_to_hidden.","inverse_branch_to_hidden."),
         ("stage4_fold_head.","fold_head."),
         ("stage4_inverse_head.","inverse_head."))

def map_key(key):
    if key.startswith(DROP_PREFIXES): return None
    for old,new in RENAMES:
        if key.startswith(old): return new+key[len(old):]
    return key

def convert_state_dict(source,target_state):
    converted={}
    dropped=[]
    unknown=[]
    for old_key,value in source.items():
        key=map_key(old_key)
        if key is None:
            dropped.append(old_key)
            continue
        if key not in target_state:
            unknown.append(old_key)
            continue
        if tuple(value.shape)!=tuple(target_state[key].shape):
            raise ValueError(f"checkpoint shape mismatch for {old_key} -> {key}: {tuple(value.shape)} != {tuple(target_state[key].shape)}")
        if key in converted: raise ValueError(f"duplicate mapped checkpoint key: {key}")
        converted[key]=value
    missing=sorted(set(target_state)-set(converted))
    if unknown or missing:
        raise ValueError(f"checkpoint mapping is incomplete; unknown source keys={unknown[:20]}, missing target keys={missing[:20]}")
    return converted