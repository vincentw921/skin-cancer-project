"""Real-data, real-GPU checks for a prepared comparison job (no full training)."""
import gc
import json
import os
from pathlib import Path
import random
import sys

JOB = Path(__file__).resolve().parent
config = json.loads((JOB / "launch.json").read_text())
os.environ.update(config["environment"])
from training_queue import idle_gpus
free = idle_gpus()
if not free:
    raise RuntimeError("No idle GPU for preflight")
# Prefer GPU 4, outside the current five-GPU allocation, when available.
gpu = next((g for g in free if g["index"] == 4), free[0])
os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
sys.path.insert(0, str(JOB / "source_snapshot/src"))
import numpy as np
import torch
import main_avg as avg
from utils.low_data import stratified_indices, subset_training_loader, training_labels


def main():
    manifest = json.loads((JOB / "experiments/manifest.json").read_text())
    runs = manifest["runs"]
    assert len(runs) == 92 and len({r["id"] for r in runs}) == 92
    assert sum("cross_dataset" in r["studies"] for r in runs) == 20
    assert sum("low_data" in r["studies"] for r in runs) == 80
    for run in runs:
        args = avg.parse_args(run["command"][2:])
        worker = avg.parse_args(avg.worker_command(args, 3, 2)[2:])
        assert avg.model_kwargs(args) == run["model_settings"] == avg.model_kwargs(worker)
        assert worker.train_fraction == run["train_fraction"]
        assert worker.lora_lr == args.lora_lr
    audit = JOB / "subset_audit"
    audit.mkdir(exist_ok=True)
    results = []
    for dataset in dict.fromkeys(r["dataset"] for r in runs):
        candidates = [r for r in runs if r["dataset"] == dataset]
        # Test each method once per dataset. Fractions affect only data selection.
        methods = {r["display_method"]: r for r in candidates}
        sample = candidates[0]
        args = avg.parse_args(sample["command"][2:])
        module, classes, multilabel = avg.load_dataset_module(args)
        kwargs = {"image_size": args.image_size, "batch_size": args.batch_size, "num_workers": 0}
        if args.dataset == "medmnistv2":
            kwargs["dataset_name"] = args.medmnist_dataset
        loaded = module.get_datasets(**kwargs)
        train, val, test = loaded[:3]
        if dataset in ("gi", "brain"):
            assert list(loaded[3]) == list(classes)
        sizes = [len(loader.dataset) for loader in (train, val, test)]
        subsets = []
        if any("low_data" in r["studies"] for r in candidates):
            labels = training_labels(train.dataset)
            for seed in range(5):
                previous = set()
                for fraction in (.1, .25, .5, 1.):
                    indices = stratified_indices(labels, fraction, seed)
                    assert previous <= set(indices) and len(indices) == len(set(indices))
                    previous = set(indices)
                    selected, metadata = subset_training_loader(
                        train, fraction, seed, audit / f"{dataset}_p{round(100*fraction):03d}_seed{seed}.json")
                    assert metadata["indices"] == indices.tolist()
                    subsets.append({k: v for k, v in metadata.items() if k != "indices"})
                assert previous == set(range(len(train.dataset)))
            train, _ = subset_training_loader(train, .1, 0, audit / f"{dataset}_gpu_batch.json")
        batch = next(iter(train))
        val_batch = next(iter(val))
        method_results = []
        for name, run in methods.items():
            random.seed(0); np.random.seed(0); torch.manual_seed(0)
            args = avg.parse_args(run["command"][2:])
            device = torch.device("cuda:0")
            model = avg.build_model(args, len(classes), device)
            backbone_params = [(n, p) for n, p in model.backbone.named_parameters() if p.requires_grad]
            if args.lora_rank:
                assert backbone_params and all("lora_" in n for n, _ in backbone_params)
                assert sum(p.numel() for _, p in backbone_params) == 12 * 2 * 2 * 384 * 16
            elif args.full_finetune:
                assert all(p.requires_grad for p in model.backbone.parameters())
            else:
                assert not backbone_params
            groups = avg.optimizer_groups(model, args)
            assert sum(len(g["params"]) for g in groups) == sum(p.requires_grad for p in model.parameters())
            optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
            criterion = (torch.nn.BCEWithLogitsLoss(pos_weight=loaded[7].to(device)) if multilabel
                         else torch.nn.CrossEntropyLoss(label_smoothing=.05))
            epoch_kwargs = {"multi_label": multilabel} if args.dataset == "medmnistv2" else {}
            torch.cuda.reset_peak_memory_stats()
            loss, _ = module.train_one_epoch(model, [batch], optimizer, criterion, device,
                                             torch.amp.GradScaler("cuda"), **epoch_kwargs)
            validation = ({"auroc": module.validate_one_epoch(model, [val_batch], criterion, device, **epoch_kwargs)[1]}
                          if multilabel else avg.validation_selection_metrics(model, [val_batch], device))
            assert np.isfinite([loss, *validation.values()]).all()
            assert all(torch.isfinite(p).all() for p in model.parameters())
            if args.lora_rank:
                assert any(p.detach().abs().sum() > 0 for n, p in backbone_params if "lora_B" in n)
            record = {"method": name, "loss": loss, "validation": validation,
                      "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                      "peak_allocated_MiB": torch.cuda.max_memory_allocated() // 2**20}
            method_results.append(record)
            print(json.dumps({"dataset": dataset, **record}), flush=True)
            del model, optimizer, criterion, groups, backbone_params
            gc.collect(); torch.cuda.empty_cache()
        results.append({"dataset": dataset, "classes": classes, "split_sizes": sizes,
                        "subsets": subsets, "methods": method_results})
        del loaded, train, val, test, batch, val_batch
        gc.collect()
    (JOB / "preflight.json").write_text(json.dumps({"passed": True, "physical_gpu": gpu["index"],
        "unique_experiments": len(runs), "datasets": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
