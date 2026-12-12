# models/deit_classifier.py
from models.google_vit_classifier import GoogleViTClassifier


class DeiTClassifier(GoogleViTClassifier):
    """
    Facebook's `facebook/deit-*-patch16-224` checkpoints (the plain,
    non-"-distilled-" variants -- e.g. `facebook/deit-small-patch16-224`,
    `facebook/deit-base-patch16-224`) are uploaded to the HF Hub in plain
    ViT architecture/weight format: their `config.json` has
    `model_type: "vit"` / `architectures: ["ViTForImageClassification"]`,
    with no separate distillation token. Loading them via HF's
    `DeiTModel`/`DeiTConfig` classes finds no matching keys at all and
    silently falls back to a randomly-initialized backbone (confirmed by
    trying it: every single backbone weight came back "MISSING" from
    `from_pretrained`). Since these checkpoints *are*, in HF's own terms,
    ViT checkpoints (DeiT's contribution was the distillation training
    recipe, not a different weight format for this variant),
    `GoogleViTClassifier` already loads them correctly -- this is a thin,
    discoverable alias for that, defaulting `model_ckpt` to a DeiT
    checkpoint instead of a Google one. (The separate `-distilled-`
    checkpoint variants, e.g. `facebook/deit-base-distilled-patch16-224`,
    *do* use the real `deit` model_type with a distillation token, and
    would need `DeiTModel`/`DeiTConfig` -- but those weren't requested here.)
    """

    def __init__(
        self,
        num_classes: int,
        image_size: int = 224,
        model_ckpt: str = "facebook/deit-base-patch16-224",
        dropout: float = 0.0,
        use_dw: bool = False,
        dw_config: dict = None,
        lora_rank: int = 0,
    ):
        super().__init__(
            num_classes=num_classes,
            image_size=image_size,
            model_ckpt=model_ckpt,
            dropout=dropout,
            use_dw=use_dw,
            dw_config=dw_config,
            lora_rank=lora_rank,
        )
