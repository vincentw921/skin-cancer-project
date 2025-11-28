import torch

import models.resnet50 as resnet50
import models.resnet50sa as resnet50sa
import models.vit as vit
import models.dinov2 as dinov2
import models.dinov3 as dinov3

import engine

import os
import datetime

def main():
    
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    # model = resnet50.ResNet50Classifier(num_classes=7, dropout_rate=0.5)
    # model = resnet50sa.ResNet50WithSelfAttention(num_classes=7, dropout_rate=0.5)
    # model = vit.TorchVisionViTClassifier(num_classes=7, dropout=0.5)
    # model = dinov2.DinoV2ViTB16Classifier(num_classes=7, freeze_backbone=False, dropout=0.1, image_size=504)
    # model = dinov2.DinoV2ViTL16Classifier(num_classes=7, dropout=0.1, image_size=504, unfreeze_layers=16)
    # model = dinov3.DinoV3ViTB16Classifier(num_classes=7, freeze_backbone=False, dropout=0.1, image_size=504)
    model = dinov3.DinoV3ViTL16Classifier(num_classes=7, dropout=0.1, image_size=504, unfreeze_last_n=8)
    model = model.to(device)
    
    
    optimizer, lr_scheduler = model.get_optimizer_scheduler()
    training_params = model.get_train_parameters()
    batch_size = training_params["batch_size"]
    accumulate_steps = training_params.get("accumulate_steps", 1)
    epochs = training_params["epochs"]
    ema_decay = training_params["ema_decay"]
    image_size = training_params["image_size"]
    
    run_dir = "runs/"
    save_dir = run_dir + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    train_engine = engine.Engine(model, epochs=epochs, batch_size=batch_size, grad_clip=1.0, ema_decay=ema_decay, image_size=image_size, accumulate_steps=accumulate_steps)
    print(f"Logging to {save_dir + 'training.log'}")
    best_model, _ = train_engine.train(device, optimizer, lr_scheduler, log_file=save_dir + "training.log")
    print("Training complete. Saving model to " + save_dir + "best_model.pth")
    model.save_model(save_dir + "best_model.pth")


if __name__ == "__main__":
    import os, traceback
    try:
        main()
    except Exception:
        rank = int(os.environ.get("RANK", -1))
        print(f"\n[!!!] Rank {rank} crashed\n", flush=True)
        traceback.print_exc()
        raise