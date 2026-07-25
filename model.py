"""
Model architecture definitions — same classes used in training (Day 3),
extracted into their own module so both the training notebook and the
FastAPI app can import from a single source of truth.
"""

import torch
import torch.nn as nn
from torchvision import models


class TabularHead(nn.Module):
    def __init__(self, input_dim, output_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Linear(64, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class VisionHead(nn.Module):
    def __init__(self, output_dim=128):
        super().__init__()
        resnet = models.resnet50(weights=None)  # weights loaded from our checkpoint, not ImageNet, at inference time

        for name, param in resnet.named_parameters():
            if "layer4" not in name:
                param.requires_grad = False

        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(resnet.fc.in_features, output_dim)

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return torch.relu(x)


class FusionModel(nn.Module):
    def __init__(self, tabular_input_dim, num_classes=2):
        super().__init__()
        self.tabular_head = TabularHead(tabular_input_dim)
        self.vision_head = VisionHead()

        self.classifier = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, tabular_x, image_x):
        tab_features = self.tabular_head(tabular_x)
        img_features = self.vision_head(image_x)
        fused = torch.cat([tab_features, img_features], dim=1)
        return self.classifier(fused)


class GradCAM:
    """Same Grad-CAM implementation from Day 6, reused at inference time."""

    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, tab_input, img_input, class_idx):
        self.model.eval()
        output = self.model(tab_input, img_input)
        self.model.zero_grad()
        output[0, class_idx].backward()

        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations.squeeze(0)

        for i in range(activations.shape[0]):
            activations[i] *= pooled_gradients[i]

        heatmap = torch.mean(activations, dim=0).cpu().detach().numpy()
        heatmap = heatmap.clip(min=0)
        heatmap /= (heatmap.max() + 1e-8)
        return heatmap
