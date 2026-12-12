"""Check every prepared backbone/method/dataset combination on one idle GPU."""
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
gpu = free[0]
os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
sys.path.insert(0, str(JOB / "source_snapshot/src"))
import numpy as np
import torch
import main_avg as avg


def main():
    runs = json.loads((JOB / "experiments/manifest.json").read_text())["runs"]
    assert len(runs) == len(config["datasets"]) * 6
    assert len({r["id"] for r in runs}) == len(runs)
    results = []
    cached_key, loaded = None, None
    for run in runs:
        args = avg.parse_args(run["command"][2:])
        worker = avg.parse_args(avg.worker_command(args, 3, 2)[2:])
        assert avg.model_kwargs(worker) == run["model_settings"]
        module, classes, multilabel = avg.load_dataset_module(args)
        key = (run["dataset"], args.image_size)
        if cached_key != key:
            loaded = None; gc.collect()
            kwargs = {"image_size": args.image_size, "batch_size": args.batch_size, "num_workers": 0}
            if args.dataset == "medmnistv2":
                kwargs["dataset_name"] = args.medmnist_dataset
            loaded = module.get_datasets(**kwargs)
            if run["dataset"] in ("gi", "brain"):
                assert list(loaded[3]) == list(classes)
            batch, val_batch = next(iter(loaded[0])), next(iter(loaded[1]))
            cached_key = key
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        device = torch.device("cuda:0")
        model = avg.build_model(args, len(classes), device)
        assert not any(p.requires_grad for p in model.backbone.parameters())
        groups = avg.optimizer_groups(model, args)
        assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in model.parameters() if p.requires_grad}
        if args.method == "convpass":
            # Zero-initialized adapters must reproduce the real pretrained backbone.
            model.eval()
            with torch.no_grad():
                images = batch[0][:2].to(device)
                if args.model == "ibot":
                    features = model.backbone(images)["latent"]
                else:
                    features = model.backbone(pixel_values=images, interpolate_pos_encoding=True).last_hidden_state
                    features = features.mean(dim=1) if args.model == "swinv2" else features[:, 0]
                torch.testing.assert_close(model(images), model.head(features), rtol=1e-4, atol=1e-5)
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        criterion = (torch.nn.BCEWithLogitsLoss(pos_weight=loaded[7].to(device)) if multilabel
                     else torch.nn.CrossEntropyLoss(label_smoothing=.05))
        epoch_kwargs = {"multi_label": multilabel} if args.dataset == "medmnistv2" else {}
        before = model.baseline_adapters[0][-1].up.weight.detach().clone()
        torch.cuda.reset_peak_memory_stats()
        scaler = torch.amp.GradScaler("cuda")
        scale_history = [scaler.get_scale()]
        for attempt in range(8):
            loss, _ = module.train_one_epoch(model, [batch], optimizer, criterion, device, scaler, **epoch_kwargs)
            scale_history.append(scaler.get_scale())
            if not torch.equal(before, model.baseline_adapters[0][-1].up.weight):
                break
            # GradScaler may skip an initial overflowing scaled-gradient update.
            # Only accept retries when its scale actually decreases; zero gradients
            # or disconnected adapters must still fail this check.
            assert scale_history[-1] < scale_history[-2], (run['id'], 'Adapter did not update without AMP backoff')
        else:
            raise RuntimeError(f"{run['id']}: no adapter update after eight AMP scaling attempts: {scale_history}")
        assert all(p.grad is None for p in model.backbone.parameters())
        validation = ({"auroc": module.validate_one_epoch(model, [val_batch], criterion, device, **epoch_kwargs)[1]}
                      if multilabel else avg.validation_selection_metrics(model, [val_batch], device))
        assert np.isfinite([loss, *validation.values()]).all()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        record = {"id": run["id"], "passed": True, "model_ckpt": args.model_ckpt,
                  "split_sizes": [len(loader.dataset) for loader in loaded[:3]],
                  "classes": classes, "loss": loss, "validation": validation,
                  "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "optimizer_step_attempts": attempt + 1, "amp_scale_history": scale_history,
                  "peak_allocated_MiB": torch.cuda.max_memory_allocated() // 2**20}
        results.append(record)
        print(json.dumps(record), flush=True)
        del model, optimizer, criterion, groups, before
        gc.collect(); torch.cuda.empty_cache()
    (JOB / "preflight.json").write_text(json.dumps({"passed": True, "physical_gpu": gpu["index"],
        "checks": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
