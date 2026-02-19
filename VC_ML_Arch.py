import torch
import torch.nn as nn

class SimpleCleaningCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3,  3, padding=1, bias=True), nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

# ---- show the architecture ----
model = SimpleCleaningCNN()
print(model)  # or use torchinfo summary if you installed it
