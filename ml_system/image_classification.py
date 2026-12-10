"""Small CPU classifiers and pixel-preserving augmentation for the image adapter."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn


RECIPES = ("color-logistic", "compact-cnn", "compact-cnn-d4")


def color_features(images):
    values = images.astype(np.float32) / 255
    gray = values.mean(axis=-1)
    result = [values.mean(axis=(1, 2)), values.std(axis=(1, 2))]
    for size in (2, 4):
        blocks = values.reshape(len(images), size, values.shape[1] // size,
                                size, values.shape[2] // size, 3)
        result.append(blocks.mean(axis=(2, 4)).reshape(len(images), -1))
    result.extend(np.mean(np.abs(np.diff(gray, axis=axis)), axis=(1, 2))[:, None] for axis in (1, 2))
    return np.column_stack(result)


def convnet():
    return nn.Sequential(
        nn.Conv2d(3, 12, 5, stride=2, padding=2, bias=False), nn.BatchNorm2d(12), nn.ReLU(),
        nn.Conv2d(12, 24, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(24), nn.ReLU(),
        nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
        nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(128, 1),
    )


def orient(images, transform):
    if transform >= 4:
        images = torch.flip(images, (-1,))
    return torch.rot90(images, transform % 4, (-2, -1))


def tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2).to(torch.float32).div(255).sub(.5).contiguous()


def fit(recipe, images, targets, config):
    if recipe == "color-logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
        return {"recipe": recipe, "model": model.fit(color_features(images), targets)}
    torch.manual_seed(config["seed"])
    order = torch.Generator().manual_seed(config["seed"] + 1)
    transforms = torch.Generator().manual_seed(config["seed"] + 2)
    model = convnet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    loss = nn.BCEWithLogitsLoss()
    x, y = tensor(images), torch.from_numpy(targets.astype(np.float32))
    for _ in range(config["epochs"]):
        for rows in torch.randperm(len(x), generator=order).split(config["batch_size"]):
            batch = x[rows]
            if recipe == "compact-cnn-d4":
                batch = orient(batch, int(torch.randint(8, (), generator=transforms)))
            optimizer.zero_grad(set_to_none=True)
            loss(model(batch).squeeze(1), y[rows]).backward()
            optimizer.step()
    weights = {key: value.detach().numpy().copy() for key, value in model.state_dict().items()}
    return {"recipe": recipe, "weights": weights}


def predict(bundle, images, batch_size=256):
    if bundle["recipe"] == "color-logistic":
        return bundle["model"].predict_proba(color_features(images))[:, 1]
    model = convnet()
    model.load_state_dict({key: torch.from_numpy(value) for key, value in bundle["weights"].items()})
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(data).sigmoid().numpy().ravel() for data in tensor(images).split(batch_size)])
