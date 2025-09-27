# src/model.py
import torch
import torch.nn as nn
import timm

class HybridDeiTResNet(nn.Module):
    def __init__(self, num_classes=3, deit_name='deit_tiny_patch16_224',
                 cnn_name='resnet18', pretrained=True):
        super().__init__()

        # DeiT backbone (feature extractor)
        self.deit = timm.create_model(
            deit_name, pretrained=pretrained, num_classes=0, global_pool='avg'
        )

        # CNN backbone (ResNet)
        self.cnn = timm.create_model(
            cnn_name, pretrained=pretrained, num_classes=0, global_pool='avg'
        )

        deit_features = self.deit.num_features
        cnn_features = self.cnn.num_features

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(deit_features + cnn_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # Extract features
        f_deit = self.deit(x)   # feature vector from DeiT
        f_cnn  = self.cnn(x)    # feature vector from CNN

        # Concatenate features
        f = torch.cat([f_deit, f_cnn], dim=1)

        # Classification
        out = self.classifier(f)
        return out
