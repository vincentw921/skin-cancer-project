import json
import os


def save_run_config(save_dir, config):
    """Writes a run's hyperparameters to save_dir/config.json before training starts."""
    path = os.path.join(save_dir, "config.json")
    with open(path, "w") as f:
        json.dump(config, f, indent=2, default=str)
    return path


def load_run_config(save_dir):
    """Reads save_dir/config.json, or returns None if it doesn't exist (e.g. runs from before save_run_config was added)."""
    path = os.path.join(save_dir, "config.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def optimizer_config(optimizer):
    return {
        "class": type(optimizer).__name__,
        "param_groups": [
            {k: v for k, v in group.items() if k != "params"}
            for group in optimizer.param_groups
        ],
    }


def scheduler_config(scheduler):
    if scheduler is None:
        return None
    return {"class": type(scheduler).__name__, **scheduler.state_dict()}


def model_config(model):
    fields = [
        "model_ckpt", "num_classes", "image_size", "dropout", "use_dw", "lora_rank",
        "adapter_placement", "adapter_scale_mode", "adapter_scale_init",
    ]
    config = {"class": type(model).__name__}
    for field in fields:
        if hasattr(model, field):
            config[field] = getattr(model, field)
    if hasattr(model, "dw_config"):
        config["dw_config"] = model.dw_config
    return config
