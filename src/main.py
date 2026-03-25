import torch

from models.resnet50 import ResNet50Classifier, ResNet50WithSelfAttention
import models.vit as vit
import models.dinov2 as dinov2
from models.dinov3 import DinoV3ViTB16Classifier

import engine
import ham10000_dataset.dataset as dataset

import os
import datetime

def main():
    
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    # model = resnet50.ResNet50Classifier(num_classes=7, dropout_rate=0.5)
    # saved_file = "/scr2/vincew/skin-cancer-project/runs/2025-09-17_22-03-14_ResNet50Classifier/best_model.pth"
    
    # model = ResNet50WithSelfAttention(num_classes=7, dropout_rate=0.5)
    # saved_file = "/scr2/vincew/skin-cancer-project/runs/2026-03-11_13-11-29_ResNet50WithSelfAttention/best_model.pth"
    # model.load_model(saved_file)
    
    # model = vit.TorchVisionViTClassifier(num_classes=7, dropout=0.5)
    # saved_file = "/scr2/vincew/skin-cancer-project/runs/2025-09-19_08-09-00_TorchVisionViTClassifier/best_model.pth"
    # model = dinov2.DinoV2ViTB16Classifier(num_classes=7, freeze_backbone=False, dropout=0.1, image_size=512)
    # saved_file = "/scr2/vincew/skin-cancer-project/runs/2025-09-22_02-57-03_DinoV2ViTB16Classifier/best_model.pth"
    model = DinoV3ViTB16Classifier(model_ckpt="facebook/dinov3-vits16-pretrain-lvd1689m", num_classes=7, freeze_backbone=False, dropout=0.0, image_size=512)
    # model = vit.ViTBasePatch32_384Classifier(
    #     num_classes=7,
    #     freeze_backbone=False,
    #     dropout=0.1,
    #     image_size=384,
    # )
    # saved_file = "/scr2/vincew/skin-cancer-project/runs/2025-09-29_14-03-22_DinoV3ViTB16Classifier/best_model.pth"
    # model = dinov3.DinoV3ViTL16Classifier(num_classes=7, dropout=0.1, image_size=504, unfreeze_last_n=8)
    # model = dinov2.DinoV2ViTB16Classifier.load_model(saved_file)
    
    model = model.to(device)
    
    optimizer, lr_scheduler = model.get_optimizer_scheduler()
    training_params = model.get_train_parameters()
    batch_size = training_params["batch_size"]
    accumulate_steps = training_params.get("accumulate_steps", 1)
    epochs = training_params["epochs"]
    ema_decay = training_params["ema_decay"]
    image_size = training_params["image_size"]
    
    # Evaluate model
    
    # model.eval()
    # _, test_loader, _ = model.get_datasets()
    # print(engine.generate_classification_report(device, model, test_loader))
    
    run_dir = "runs/"
    save_dir = run_dir + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    train_engine = engine.Engine(model, epochs=epochs, batch_size=batch_size, grad_clip=1.0, ema_decay=ema_decay, image_size=image_size, accumulate_steps=accumulate_steps)
    print(f"Logging to {save_dir + 'training.log'}")
    train_engine.train(device, optimizer, lr_scheduler, log_file=save_dir + "training.log")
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