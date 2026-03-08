# asl_model.py

import torch
from PIL import Image
import matplotlib.pyplot as plt
import torchvision.models as models
import torchvision.transforms as transforms
import os

class ASLModel:
    def __init__(self, model_path: str, dataset_path: str):
        self.model = models.resnet18(pretrained=False)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 36)  # 26 letters + 10 numbers
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()  # Set to evaluation mode
        self.dataset_path = dataset_path  # Path to ASL signs folder
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def predict_letter(self, letter: str) -> str:
        """Given a letter, predict the ASL sign."""
        letter_folder = os.path.join(self.dataset_path, letter.upper())
        image_files = os.listdir(letter_folder)
        if not image_files:
            raise ValueError(f"No images found for letter {letter}")
        
        # Choose the first image in the folder for prediction
        image_path = os.path.join(letter_folder, image_files[0])
        image = Image.open(image_path)
        image = self.transform(image).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():
            output = self.model(image)
            _, predicted_class = torch.max(output, 1)
        
        return predicted_class.item(), image_path

    def show_sign(self, letter: str):
        """Show the ASL sign for the predicted letter."""
        predicted_class, image_path = self.predict_letter(letter)
        
        # Show the image using matplotlib
        img = Image.open(image_path)
        plt.imshow(img)
        plt.title(f"Predicted ASL sign for '{letter.upper()}'")
        plt.axis("off")
        plt.show()
