# Training script for fine-tuning Latent diffusion model with LoRA
import torch

from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler, UNet2DModel
from torch import nn

from accelerate import Accelerator

from peft import LoraConfig, get_peft_model

from train_sdxl_lora import get_datasets, get_unet_2d_conditional_model, num_classes, cond_drop_prob, null_class

"""
Model Process:

Trained with
- UNetConditionalModel with LoRA adapters
- VAE with LoRA adapters (encoder and decoder weights are updated, but only the encoder is used during training)
- Class embedding layer for conditioning (updated during training)

1. Input image x is encoded to latent space using a pretrained VAE encoder.
2. Random noise is added to the latent representation according to a noise scheduler (e.g. DDPM or DDIM).
3. The noisy latent, along with the corresponding class label (with some probability of being dropped for classifier-free guidance), is fed into the UNet model to predict the noise.
4. The UNet model is trained to minimize the MSE loss between the predicted noise and the actual noise added to the latent representation.
5. The UNet model and the class embedding layer are updated during training. The VAE decoder is not used during training.

"""

accelerator = Accelerator(mixed_precision="no")

train_loader = get_datasets(2, 512)

#### MODEL #### --- UNet with LoRA ---
model = get_unet_2d_conditional_model()

assert model.config.in_channels == 4
assert model.config.out_channels == 4
assert model.sample_size == 64

#### Class embedding layer for conditioning ####

D = model.config.cross_attention_dim  # e.g. 1024
class_embed = nn.Embedding(num_classes, D).to(accelerator.device)

# Get class token embeddings for a batch of class IDs
def class_encoder_hidden_states(class_ids: torch.LongTensor):
    # class_ids: [B]
    x = class_embed(class_ids)        # [B, D]
    x = x.unsqueeze(1)               # [B, 1, D]
    return x

#### VAE ####

vae = AutoencoderKL.from_pretrained("stabilityai/sd-turbo", subfolder="vae")
vae.requires_grad_(False)
vae.eval()

#### Training setup ####

n_epochs = 5000 # Total number of epochs for training

# noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
noise_scheduler = DDIMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2")

initial_lr = 1e-4 # Hyperparameter: Initial learning rate
optimizer = torch.optim.Adam(
    list(model.parameters()) + list(class_embed.parameters()), lr=initial_lr)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

model, class_embed, optimizer, train_loader = accelerator.prepare(
    model, class_embed, optimizer, train_loader
)
vae.to(accelerator.device)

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

        # Encode images to latents using the VAE encoder
        with torch.no_grad():
            latents = vae.encode(x).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

        # Add noise to the latents
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
        noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
        
        noisy_latents = noisy_latents.to(accelerator.device)

        # Encode class labels to get conditioning embeddings
        encoder_hidden_states = class_encoder_hidden_states(y).to(noisy_latents.dtype)  # [B,K,D] in fp16

        # Predict the noise using the UNet model
        noise_pred = model(noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states).sample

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
            
            class_embed_save_path = f"ltd_lora_class_embed_epoch_{epoch+1}"
            accelerator.print(f"Saving class embedding layer to {class_embed_save_path}")
            torch.save(class_embed.state_dict(), class_embed_save_path)

    accelerator.print(f"[epoch {epoch}] done: loss {loss.item():.4f}")
    accelerator.print(f"[epoch {epoch}] Learning rate: {lr_scheduler.get_last_lr()[0]:.6f}")

# Save the final model
unet_save_path = "ltd_lora_unet_final"
accelerator.print(f"Saving final LoRA UNet model to {unet_save_path}")
model.save_pretrained(unet_save_path)
class_embed_save_path = "ltd_lora_class_embed_final"
accelerator.print(f"Saving final class embedding layer to {class_embed_save_path}")
torch.save(class_embed.state_dict(), class_embed_save_path)

# uv run accelerate launch src/train_ltd_lora.py > unet_ltd_diffusion_log.txt