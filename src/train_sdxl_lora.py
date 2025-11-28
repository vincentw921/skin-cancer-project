# train_sdxl_lora.py
import math
import torch
import torch.nn as nn

# from models.diffusion import ClassConditionedUnet
from diffusers import UNet2DModel

from diffusers import DDPMScheduler

from accelerate import Accelerator

from datasets.dataset import HAMDataset

accelerator = Accelerator(mixed_precision="no")

num_classes = 7

def get_datasets(batch_size=16, image_size=512):
    import pandas as pd
    from torchvision import transforms
    from torch.utils.data import DataLoader
    training_image_dir = "/scr2/vincew/skin-cancer-project/data/images/ISIC2018_Task3_Training_Input/"
    training_metadata_path = "/scr2/vincew/skin-cancer-project/data/ISIC2018_Task3_Training_GroundTruth.csv"
    class_names = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    train_df = pd.read_csv(training_metadata_path)
    train_df["label"] = train_df[class_names].idxmax(axis=1)
    label_mapping = {name: idx for idx, name in enumerate(class_names)}
    train_df["label"] = train_df["label"].map(label_mapping)
    
    train_transform = transforms.Compose([
            transforms.RandomResizedCrop((image_size, image_size), scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
    ])
    
    train_dataset = HAMDataset(train_df, training_image_dir, transform=train_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=4)
    return train_loader

train_loader = get_datasets(4, 64)

model = UNet2DModel(
            sample_size=64,
            in_channels=3,   # concat class embedding planes
            out_channels=3,                   # predict noise for RGB
            layers_per_block=2,
            block_out_channels=(224, 448, 672, 896),
            num_class_embeds=num_classes
        )

noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

model, optimizer, train_loader = accelerator.prepare(
    model, optimizer, train_loader
)

accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

n_epochs = 5000

loss_fn = nn.MSELoss()

for epoch in range(n_epochs):
    for x, y in train_loader:
        
        x = (x.to(accelerator.device, non_blocking=True))
        y = y.to(accelerator.device, non_blocking=True, dtype=torch.long)
        
        noise = torch.randn_like(x)
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps, (x.shape[0],), dtype=torch.long, device=accelerator.device
        )
        noisy_x = noise_scheduler.add_noise(x, noise, timesteps)
        # timesteps = timesteps.to(accelerator.device, non_blocking=True, dtype=torch.float32)
        noisy_x = noisy_x.to(accelerator.device, non_blocking=True)

        # Get the model prediction
        pred = model(noisy_x, timesteps, y)  # Note that we pass in the labels y

        pred = pred.sample
        # Calculate the loss
        loss = loss_fn(pred, noise)  # How close is the output to the noise
        
        if torch.isnan(loss) or torch.isinf(loss):
            accelerator.print("Encountered NaN/Inf loss, breaking")
            accelerator.print(f"pred min/max: {pred.min().item()}, {pred.max().item()}")
            accelerator.print(f"noise min/max: {noise.min().item()}, {noise.max().item()}")
            raise RuntimeError("NaN loss")
        # loss.backward()
        
        accelerator.backward(loss)
        
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        
    accelerator.print(f"[epoch {epoch}] done: loss {loss.item():.4f}")

# Save the model checkpoint
if accelerator.is_main_process:
    unwrapped = accelerator.unwrap_model(model)

    if hasattr(unwrapped, "_orig_mod"):
        unwrapped = unwrapped._orig_mod

    torch.save(unwrapped.state_dict(), "classcond_unet_epoch_last-5000epochs.pth")