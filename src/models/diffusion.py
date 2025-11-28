import torch
import torch.nn as nn
from diffusers import UNet2DModel

HAM10000_LABELS = ["akiec","bcc","bkl","df","mel","nv","vasc"]
LABEL_TO_ID = {lab: i for i, lab in enumerate(HAM10000_LABELS)}

class ClassConditionedUnet(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,          # HAM10000
        class_emb_size: int = 16,      # more capacity than 4
        image_size: int = 64,
        in_channels: int = 3,          # RGB
        unet_widths=(64, 128, 128), # 128, 256, 256, 128
        use_attn=(False, True, True, True) # attention in deeper blocks
    ):
        super().__init__()
        self.num_classes = num_classes
        self.class_emb_size = class_emb_size
        self.image_size = image_size
        self.in_channels = in_channels

        # Optional: add a "null" class for classifier-free guidance (drop labels sometimes)
        self.use_null_class = True
        emb_classes = num_classes + (1 if self.use_null_class else 0)

        self.class_emb = nn.Embedding(emb_classes, class_emb_size)

        # Build down/up block types based on use_attn flags
        down_block_types = tuple("AttnDownBlock2D" if use_attn[i] else "DownBlock2D"
                                 for i in range(len(unet_widths)))
        up_block_types   = tuple("AttnUpBlock2D" if use_attn[-i-1] else "UpBlock2D"
                                 for i in range(len(unet_widths)))

        self.model = UNet2DModel(
            sample_size=image_size,
            in_channels=in_channels + class_emb_size,   # concat class embedding planes
            out_channels=in_channels,                   # predict noise for RGB
            layers_per_block=2,
            block_out_channels=tuple(unet_widths),
            down_block_types=down_block_types,
            up_block_types=up_block_types,
            num_class_embeds=num_classes
        )

    @torch.no_grad()
    def label_str_to_id(self, labels):
        """Helper: convert list[str] of HAM10000 labels to tensor ids."""
        if isinstance(labels, (list, tuple)) and isinstance(labels[0], str):
            ids = [LABEL_TO_ID[l] for l in labels]
            return torch.tensor(ids, dtype=torch.long)
        return labels  # already ids

    def forward(
        self,
        x: torch.Tensor,                 # (B,3,H,W) in [0,1] or [-1,1]
        t: torch.Tensor,                 # (B,) diffusion timesteps (long or int)
        labels: torch.Tensor,            # (B,) int64 ids OR (B,num_classes) soft labels OR list[str]
        *,
        cf_guidance_drop_p: float = 0.0  # e.g., 0.1 to drop labels 10% of the time
    ) -> torch.Tensor:
        """
        Returns predicted noise (same shape as x): (B, 3, H, W)
        """
        B, C, H, W = x.shape
        device = x.device
        assert C == self.in_channels, f"expected {self.in_channels} channels, got {C}"
        assert H == self.image_size and W == self.image_size, \
            f"resize/crop inputs to ({self.image_size},{self.image_size}), got {H}x{W}"

        # Convert string labels to ids if needed
        if isinstance(labels, (list, tuple)) and len(labels) > 0 and isinstance(labels[0], str):
            labels = self.label_str_to_id(labels).to(device)

        labels = labels.to(device)

        # === CASE 1: soft / mixup labels: labels is 2-D float [B, num_classes] ===
        if labels.dim() == 2 and labels.dtype.is_floating_point:
            # Optional sanity check
            assert labels.shape[0] == B, f"batch mismatch: x {B}, labels {labels.shape[0]}"
            # If mixup produces slight numerical drift, renormalize per row
            denom = labels.sum(dim=1, keepdim=True).clamp_min(1e-8)   # (B,1)
            weights = labels / denom                                   # (B,num_classes)

            # (Optional) classifier-free guidance for soft labels:
            # Replace some rows with a "null" distribution.
            if cf_guidance_drop_p > 0 and self.use_null_class and self.training:
                # keep mask: (B,1) so it broadcasts over classes
                keep = (torch.rand(B, 1, device=device) > cf_guidance_drop_p).float()
                # null distribution: uniform over the real classes (ignore null embedding)
                null_dist = torch.full_like(weights, 1.0 / self.num_classes)
                weights = keep * weights + (1.0 - keep) * null_dist

            # Use only the first `num_classes` embeddings as class prototypes
            emb_table = self.class_emb.weight[:self.num_classes, :]    # (num_classes, E)
            # Weighted average of class embeddings
            class_cond = weights @ emb_table                           # (B, E)

        # === CASE 2: hard class IDs: labels is 1-D (or 2-D with a singleton last dim) ===
        else:
            # Squeeze any trailing singleton dim: [B,1] -> [B]
            if labels.dim() == 2 and labels.shape[1] == 1:
                labels = labels.squeeze(1)

            assert labels.dim() == 1, f"Expected labels as [B] or [B,num_classes], got {labels.shape}"

            # Classifier-free guidance: replace some ids with "null" token
            if cf_guidance_drop_p > 0 and self.use_null_class and self.training:
                keep = torch.rand(B, device=device) > cf_guidance_drop_p
                null_id = self.num_classes  # last index = null
                labels = torch.where(keep, labels, torch.full_like(labels, null_id))

            class_ids = labels.to(torch.long)                 # (B,)
            class_cond = self.class_emb(class_ids)            # (B, E)

        # === reshape & concat with image ===
        class_cond = class_cond.view(B, self.class_emb_size, 1, 1)        # (B, E, 1, 1)
        class_cond = class_cond.expand(B, self.class_emb_size, H, W)      # (B, E, H, W)

        # Concat along channel dim: (B, 3+E, H, W)
        net_input = torch.cat([x, class_cond], dim=1)

        # Diffusers UNet2DModel expects timesteps as long ints or floats
        return self.model(net_input, t).sample  # (B, 3, H, W)
