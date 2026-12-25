"""Load Single model and training settings."""
from pathlib import Path
import yaml

CONFIG_PATH=Path(__file__).resolve().parents[2]/"configs"/"single.yaml"

def load_config():
    config=yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    if config.get("task",{}).get("mutation_type")!="single" or config.get("task",{}).get("target")!="ddg":
        raise ValueError("single runtime config must define the single DDG task")
    optimization=config.get("optimization",{})
    if optimization.get("bootstrap_samples",0)!=0:
        raise ValueError("runtime bootstrap_samples must remain 0")
    if (config.get("seed")!=42 or optimization.get("epochs")!=100 or
        optimization.get("run_full_epochs") is not False or optimization.get("loss")!="mse" or
        optimization.get("optimizer")!="AdamW" or optimization.get("save_last_checkpoint") is not False):
        raise ValueError("optimization settings differ from the frozen Single contract")
    if optimization.get("early_stopping_enabled") is not True or optimization.get("early_stopping_patience") != 20:
        raise ValueError("Early stopping must be enabled with patience 20")
    if optimization["scheduler"]["monitor"] != "spearman":
        raise ValueError("Scheduler must monitor validation SCC")
    selection=optimization.get("checkpoint_selection",{})
    expected={"metric":"spearman","direction":"max","split":"validation","strict_improvement":True}
    if selection!=expected:
        raise ValueError("checkpoint selection must maximize validation SCC with strict improvement")
    return config