# Training script for fine-tuning Latent diffusion model with LoRA
import torch

from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler, UNet2DModel
from diffusers.optimization import get_scheduler
from torch import nn

from accelerate import Accelerator

from peft import LoraConfig, get_peft_model

from train_sdxl_lora import get_datasets, get_unet_2d_model, cond_drop_prob, null_class

accelerator = Accelerator(mixed_precision="no")

train_loader = get_datasets(2, 512)
model = get_unet_2d_model()

vae = AutoencoderKL.from_pretrained("stabilityai/sd-turbo", subfolder="vae")
vae.requires_grad_(False)
vae.train()

vae_lora_target_modules = ["conv1","conv2","conv_in", "conv_shortcut",
        "conv", "conv_out", "to_k", "to_q", "to_v", "to_out.0"]

vae_lora_config = LoraConfig(
    r=8, # Hyperparameter: Rank of LoRA
    target_modules=vae_lora_target_modules,
)

vae.add_adapter(vae_lora_config, adapter_name="ltd_vae_lora")

n_epochs = 5000 # Total number of epochs for training

# noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
noise_scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")

initial_lr = 1e-4 # Hyperparameter: Initial learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=initial_lr)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

model, optimizer, train_loader = accelerator.prepare(
    model, optimizer, train_loader
)
vae.to(accelerator.device)
# vae = accelerator.prepare(vae)

accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)

loss_fn = nn.MSELoss()

for epoch in range(n_epochs):
    model.train()
    for x, y in train_loader:
        
        x = (x.to(accelerator.device, non_blocking=True))
        y = y.to(accelerator.device, non_blocking=True, dtype=torch.long)
        
        # Classifier free guidance
        mask = torch.rand(y.shape, device=accelerator.device) < cond_drop_prob
        y = torch.where(mask, torch.full_like(y, null_class), y)
        
        optimizer.zero_grad()

        latents = vae.encode(x).latent_dist.sample()
        latents = latents * vae.config.scaling_factor

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        
        noisy_latents = noisy_latents.to(accelerator.device)

        noise_pred = model(noisy_latents, timesteps, y).sample

        loss = loss_fn(noise_pred, noise)
        accelerator.backward(loss)
        accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0) # Gradient clipping

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    lr_scheduler.step()

    if (epoch + 1) % 500 == 0:
        if accelerator.is_main_process:
            unet_save_path = f"ltd_lora_unet_epoch_{epoch+1}"
            accelerator.print(f"Saving LoRA UNet model to {unet_save_path}")
            unwrapped = accelerator.unwrap_model(model)
            if hasattr(unwrapped, "_orig_mod"):
                unwrapped = unwrapped._orig_mod
            torch.save(unwrapped.state_dict(), unet_save_path)
            
            vae_save_path = f"ltd_lora_vae_epoch_{epoch+1}"
            if hasattr(vae, "_orig_mod"):
                vae = vae._orig_mod
            accelerator.print(f"Saving VAE model to {vae_save_path}")
            torch.save(vae.state_dict(), vae_save_path)

    accelerator.print(f"[epoch {epoch}] done: loss {loss.item():.4f}")
    accelerator.print(f"[epoch {epoch}] Learning rate: {lr_scheduler.get_last_lr()[0]:.6f}")

# Save the final model
unet_save_path = "ltd_lora_unet_final"
accelerator.print(f"Saving final LoRA UNet model to {unet_save_path}")
model.save_pretrained(unet_save_path)
vae_save_path = "ltd_lora_vae_final"
accelerator.print(f"Saving final VAE model to {vae_save_path}")
vae.save_pretrained(vae_save_path)

# uv run accelerate launch src/train_ltd_lora.py > unet_ltd_diffusion_log.txt