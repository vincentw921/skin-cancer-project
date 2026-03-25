import torch

# from models.dinov3 import DinoV3ViTB16Classifier
from models.unet2dconditional import UNet2DConditionalDiffuser, train_main

import os
import datetime

def main():
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    model = UNet2DConditionalDiffuser(512)
    
    model = model.to(device)
    
    run_dir = "runs/"
    save_dir = run_dir + datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{model.__class__.__name__}/"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Logging to {save_dir + 'training.log'}")
    train_main(model, save_dir=save_dir, log_file=save_dir + "training.log")
    print("Training complete.")


if __name__ == "__main__":
    import os, traceback
    try:
        main()
    except Exception:
        rank = int(os.environ.get("RANK", -1))
        print(f"\n[!!!] Rank {rank} crashed\n", flush=True)
        traceback.print_exc()
        raise