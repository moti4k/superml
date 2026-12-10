"""Recognized vision transforms and the order guaranteed by their containers."""

PREFIXES = ("albumentations.", "torchvision.transforms.")
ROOTS = {"albumentations", "torchvision", "PIL", "cv2"}
READERS = {"PIL.Image.open", "cv2.imread"}
ORDERED = {
    "albumentations.Compose", "albumentations.Sequential", "albumentations.ReplayCompose",
    "torchvision.transforms.Compose", "torchvision.transforms.RandomApply",
    "torchvision.transforms.v2.Compose", "torchvision.transforms.v2.RandomApply",
}
CHOICES = {
    "albumentations.OneOf", "albumentations.SomeOf", "albumentations.RandomOrder",
    "torchvision.transforms.RandomChoice", "torchvision.transforms.RandomOrder",
    "torchvision.transforms.v2.RandomChoice", "torchvision.transforms.v2.RandomOrder",
}
METHODS = {
    "Resize": "image-resizing",
    "LongestMaxSize": "image-resizing",
    "SmallestMaxSize": "image-resizing",
    "CenterCrop": "image-cropping",
    "RandomCrop": "image-cropping",
    "RandomResizedCrop": "random-resized-crop",
    "RandomSizedCrop": "random-resized-crop",
    "RandomSizedBBoxSafeCrop": "random-resized-crop",
    "Pad": "image-padding",
    "PadIfNeeded": "image-padding",
    "HorizontalFlip": "image-reflection",
    "VerticalFlip": "image-reflection",
    "RandomHorizontalFlip": "image-reflection",
    "RandomVerticalFlip": "image-reflection",
    "Transpose": "image-axis-transpose",
    "RandomAffine": "image-affine-augmentation",
    "Affine": "image-affine-augmentation",
    "ShiftScaleRotate": "image-affine-augmentation",
    "RandomRotate90": "image-rotation",
    "RandomRotation": "image-rotation",
    "Rotate": "image-rotation",
    "ColorJitter": "image-color-augmentation",
    "RandomBrightnessContrast": "image-color-augmentation",
    "HueSaturationValue": "image-color-augmentation",
    "RandomGamma": "image-color-augmentation",
    "RGBShift": "image-color-augmentation",
    "GaussianBlur": "image-blur-augmentation",
    "Blur": "image-blur-augmentation",
    "MotionBlur": "image-blur-augmentation",
    "GaussNoise": "image-noise-augmentation",
    "ISONoise": "image-noise-augmentation",
    "CoarseDropout": "image-region-erasing",
    "Cutout": "image-region-erasing",
    "RandomErasing": "image-region-erasing",
    "GridDropout": "image-region-erasing",
    "Normalize": "image-channel-normalization",
    "ToTensor": "image-to-tensor",
    "PILToTensor": "image-to-tensor",
    "ToTensorV2": "image-to-tensor",
    "ToImage": "image-to-tensor",
    "ToDtype": "image-dtype-conversion",
    "ConvertImageDtype": "image-dtype-conversion",
}


def method(api):
    if api.startswith(PREFIXES):
        name = METHODS.get(api.rsplit(".", 1)[-1])
        if name:
            return "preprocessing:" + name
    return None
