# train_sdxl_lora.py
import torch
import torch.nn as nn

import pandas as pd
from torchvision import transforms
from torch.utils.data import DataLoader

from diffusers import UNet2DModel, UNet2DConditionModel, DDPMScheduler

from accelerate import Accelerator

from peft import LoraConfig, get_peft_model

from datasets.dataset import HAMDataset, class_names, training_image_dir, training_metadata_path

accelerator = Accelerator(mixed_precision="no")

num_classes = len(class_names) + 1  # +1 for 'unknown' class

null_class = num_classes - 1
cond_drop_prob = 0.1 # Hyperparameter: Probability of dropping condition for Classifier Free Guidance

def get_datasets(batch_size, image_size):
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

def get_unet_2d_model():
    model = UNet2DModel(
                sample_size=64,
                in_channels=4,   # predict on latents
                out_channels=4,
                layers_per_block=2,
                block_out_channels=(224, 448, 672, 896),
                num_class_embeds=num_classes
            )

    # Use pretrained openai/diffusers-ct_imagenet64 as base
    # model = UNet2DModel.from_pretrained("openai/diffusers-ct_imagenet64", subfolder="unet")
    # Replace the class embedding layer to match our number of classes
    # model.class_embedding = nn.Embedding(num_classes, model.class_embedding.embedding_dim)

    # # Print all trainable module names
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         accelerator.print(f"Trainable module: {name}")
        
    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # LoRA parameters
    unet_target_modules = [
        "class_embedding.weight",
        "conv_in",
        "conv_out",
        "conv1",
        "conv2",
        "conv_shortcut",
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
    ]

    unet_lora_config = LoraConfig(
        r=8, # Hyperparameter: Rank of LoRA
        target_modules=unet_target_modules,
    )

    model = get_peft_model(model, unet_lora_config)

    # Print all trainable module names
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         accelerator.print(f"Trainable module: {name}")
    return model

def get_unet_2d_conditional_model():
    model = UNet2DConditionModel.from_pretrained("stabilityai/sd-turbo", subfolder="unet")

    # # Print all trainable module names
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         accelerator.print(f"Trainable module: {name}")
        
    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    # LoRA parameters
    unet_target_modules = [
        "class_embedding.weight",
        "conv_in",
        "conv_out",
        "conv1",
        "conv2",
        "conv_shortcut",
        "to_q",
        "to_k",
        "to_v",
        "to_out.0",
    ]

    unet_lora_config = LoraConfig(
        r=8, # Hyperparameter: Rank of LoRA
        target_modules=unet_target_modules,
    )
    
    model.add_adapter(unet_lora_config)
    model.set_adapter("default")

    # Print all trainable module names
    for name, param in model.named_parameters():
        if param.requires_grad:
            accelerator.print(f"Trainable module: {name}")
    return model

def main():
    model = get_unet_2d_model()
    train_loader = get_datasets(2, 64)

    n_epochs = 5000 # Total number of epochs for training
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")

    initial_lr = 1e-4 # Hyperparameter: Initial learning rate
    optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    model, optimizer, train_loader = accelerator.prepare(
        model, optimizer, train_loader
    )

    accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

    loss_fn = nn.MSELoss()

    for epoch in range(n_epochs):
        for x, y in train_loader:
            
            x = (x.to(accelerator.device, non_blocking=True))
            y = y.to(accelerator.device, non_blocking=True, dtype=torch.long)
            
            # Classifier Free Guidance: Randomly replace some labels with 'unknown' class
            mask = torch.rand(y.shape, device=accelerator.device) < cond_drop_prob
            y = torch.where(mask, torch.full_like(y, null_class), y)
            
            noise = torch.randn_like(x)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (x.shape[0],), dtype=torch.long, device=accelerator.device
            )
            noisy_x = noise_scheduler.add_noise(x, noise, timesteps)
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
            
            accelerator.backward(loss)
            accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0) # Gradient clipping

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            
        lr_scheduler.step()
            
        accelerator.print(f"[epoch {epoch}] done: loss {loss.item():.4f}")
        accelerator.print(f"[epoch {epoch}] done: lr {lr_scheduler.get_last_lr()[0]:.6f}")

        # Save every 1000 epochs
        if (epoch + 1) % 1000 == 0:
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)

                if hasattr(unwrapped, "_orig_mod"):
                    unwrapped = unwrapped._orig_mod

                torch.save(unwrapped.state_dict(), f"classcond_unet_epoch_{epoch+1}-5000epochs.pth")

    # Save the model checkpoint
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)

        if hasattr(unwrapped, "_orig_mod"):
            unwrapped = unwrapped._orig_mod
        
        merged = unwrapped.merge_and_unload() # Merge LoRA weights into base model

        # Save final model without LoRA adapters
        torch.save(merged.state_dict(), "classcond_unet_epoch_last-5000epochs.pth")
        
if __name__ == "__main__":
    main()