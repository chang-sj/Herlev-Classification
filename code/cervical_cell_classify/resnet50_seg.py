"""
ResNet50 分类器，支持多通道输入（RGB + 分割区域通道）
"""
import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50MitosisClassifier(nn.Module):
    """ResNet50 分类器，可处理任意输入通道数"""

    def __init__(self, num_classes=2, in_channels=3, pretrained=True):
        super().__init__()
        if pretrained:
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.resnet50(weights=None)

        old_conv = self.backbone.conv1
        new_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

        with torch.no_grad():
            if in_channels >= 3:
                new_conv.weight[:, :3] = old_conv.weight
                if in_channels > 3:
                    nn.init.kaiming_normal_(new_conv.weight[:, 3:], mode="fan_out", nonlinearity="relu")
            else:
                nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")

        new_conv.weight.requires_grad = True
        self.backbone.conv1 = new_conv

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"ResNet50 参数统计: 总参数={total:,}, 可训练={trainable:,}")
        print(f"模型第一层卷积输入通道数: {self.backbone.conv1.in_channels}")

    def forward(self, x, return_features=False):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        features = x
        logits = self.backbone.fc(x)

        if return_features:
            return {"logits": logits, "features": features}
        return logits
