from torchvision import transforms


IMAGE_SIZE = 224

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms() -> transforms.Compose:
    """
    Transformations used for the training set.

    Random augmentation is applied only during training to improve
    generalisation and reduce overfitting.
    """

    return transforms.Compose(
        [
            # 所有图片统一为 ResNet18 使用的 224 × 224
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

            # Keep geometric augmentation mild so lung findings remain visible.
            transforms.RandomRotation(
                degrees=5,
                fill=0,
            ),

            # Small translation and scale changes only.
            transforms.RandomAffine(
                degrees=0,
                translate=(0.02, 0.02),
                scale=(0.98, 1.02),
                fill=0,
            ),

            # 将 PIL 图片转换成 PyTorch Tensor
            transforms.ToTensor(),

            # 使用 ImageNet 预训练模型对应的标准化参数
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )


def get_eval_transforms() -> transforms.Compose:
    """
    Transformations used for validation and test sets.

    No random augmentation is used, so evaluation remains reproducible.
    """

    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ]
    )