import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.detection import fasterrcnn_resnet50_fpn

from models.cnn14.cnn14 import Cnn14

# Optional: Install additional required packages
# pip install panns-inference

def resnet18_features():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model = torch.nn.Sequential(*(list(model.children())[:-2]))  # Remove final fc layer
    model.eval()
    return model

def deeplabv3_features():
    model = deeplabv3_resnet50(weights='DEFAULT').eval()
    backbone = model.backbone
    backbone.eval()
    return backbone

def fasterrcnn_features():
    model = fasterrcnn_resnet50_fpn(weights='DEFAULT').eval()
    backbone = model.backbone
    backbone.eval()
    return backbone

# Define a class for image processing tasks
class ImageFeatureExtractor(nn.Module):
    def __init__(self, name):
        super().__init__()
        # self.decoder = decoder(embed_dim=512, num_classes=512, depth=2, num_heads=8, mlp_ratio=2, vector_num=40)
        if name == "ic":
            self.model = resnet18_features()
            self.fc_out = nn.Linear(512,512)
        elif name == "is":
            self.model = deeplabv3_features()
            self.fc_out = nn.Linear(2048,512)
        elif name =="od":
            self.model = fasterrcnn_features()
            self.fc_out = nn.Linear(256,512)

        self.name = name
    
    def forward(self, input_image):
        with torch.no_grad():
            if self.name == "ic":
                features = self.model(input_image).squeeze() #(B, 512, 7, 7)
            elif self.name == "is":
                features = self.model(input_image)['out'] #(B, 2048, 28, 28)
            elif self.name =="od":
                features = self.model(input_image)['0'] #(B, 256, 56, 56)
        features = features.flatten(2).permute(0,2,1)
        features = self.fc_out(features)
        # features = self.decoder(features)
        return features


def cnn14_features():
    model = Cnn14()
    model_state = torch.load("./models/cnn14/Cnn14_16k_mAP=0.438.pth")
    info = model.load_state_dict(model_state['model'], strict=False)
    model.eval()
    return model


# Define a class for audio processing tasks
class AudioFeatureExtractor(nn.Module):
    def __init__(self, name):
        super().__init__()
        # self.decoder = decoder(embed_dim=512, num_classes=512, depth=2, num_heads=8, mlp_ratio=2, vector_num=15)
        if name == "ac":
            self.model = cnn14_features()
            self.fc_out = nn.Linear(512,512)
        self.name = name
    def forward(self, audio):
        with torch.no_grad():
            if self.name == "ac":
                features = self.model(audio)
        features = self.fc_out(features)
        features = features.permute(0,3,1,2).flatten(2).permute(0,2,1)
        # features = self.decoder(features)
        return features


# Example usage
if __name__ == "__main__":
    # Initialize feature extractors
    image_extractor = ImageFeatureExtractor("od")
    audio_extractor = AudioFeatureExtractor("ac")

    # Example inputs
    image_input = torch.randn(2, 3, 224, 224)
    audio_input_32k = torch.randn(1, 32000)
    audio_input_16k = torch.randn(1, 16000)

    # Extract image features
    image_features = image_extractor(image_input)
    print("image_features:", image_features.shape)

    # Extract image features
    audio_features = audio_extractor(audio_input_32k)
    print("audio_features:", audio_features.shape)
