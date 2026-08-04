"""Centralized pretrained checkpoint paths for all backbone models."""

from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

resnet_checkpoint_paths = {
    "resnet50": str(PATH_MNG.pretrained_backbone_root / "resnet50-0676ba61.pth")
}

hrnet_checkpoint_paths = {
    "hrnetv2_w32": str(
        PATH_MNG.pretrained_backbone_root / "hrnetv2_w32_imagenet_pretrained.pth"
    )
}

convnext_checkpoint_paths = {
    "convnextv2_tiny": str(
        PATH_MNG.pretrained_backbone_root / "convnextv2_tiny_1k_224_fcmae.pt"
    ),
    "convnextv2_base": str(
        PATH_MNG.pretrained_backbone_root / "convnextv2_base_1k_224_fcmae.pt"
    ),
}

vit_checkpoint_paths = {
    "dinov3": {
        "vit_small_16": str(
            PATH_MNG.dinov3_checkpoint_root
            / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
        ),
        "vit_small_16_plus": str(
            PATH_MNG.dinov3_checkpoint_root
            / "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth"
        ),
        "vit_base_16": str(
            PATH_MNG.dinov3_checkpoint_root
            / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        ),
        "vit_large_16": str(
            PATH_MNG.dinov3_checkpoint_root
            / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
        ),
        "vit_huge_16_plus": str(
            PATH_MNG.dinov3_checkpoint_root
            / "dinov3_vith16plus_pretrain_lvd1689m-7c1da9a5.pth"
        ),
    },
    "lingbotvision": {
        "vit_small_16": str(PATH_MNG.dinov3_checkpoint_root / "lbotv_vit_small.pt"),
        "vit_base_16": str(PATH_MNG.dinov3_checkpoint_root / "lbotv_vit_base.pt"),
        "vit_large_16": str(PATH_MNG.dinov3_checkpoint_root / "lbotv_vit_large.pt"),
    },
}
