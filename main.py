"""
Taran's Dissertation Project Source Code

Please refer to the README.md for more information on how you can run this and what the general idea is.
"""

import os
import time
import warnings
import logging

import cv2
import torch
from PIL import Image
import torch.nn as tnn
import matplotlib.pyplot as plt
import torchvision.models as tvm
from rich.logging import RichHandler
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay, 
)
warnings.filterwarnings("ignore")

class TSL:
    def __init__(self, dataset_path: str, logging_level: str = "INFO", output_dir: str = "./outputs") -> None:
        self.logging_level = logging_level

        self.dataset_path = dataset_path
        self.output_dir = output_dir

        ## Defining image transforming
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(10),  # Rotate sign images slightly
            transforms.RandomHorizontalFlip(p=0.5),  # Flip signs for variability
            transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Simulate lighting changes
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        ## Logging Configuration
        self.log_format = "%(message)s"
        logging.basicConfig(
            level=self.logging_level,
            format=self.log_format,
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True, markup=True)],
        )
        self.logger = logging.getLogger("rich")
        
        # Character Mapping
        self.sign_language_dict = {
            letter: f'./asl_dataset/{letter.lower()}/hand1_{letter.lower()}_bot_seg_1_cropped.jpeg'
            for letter in "abcdefghijklmnopqrstuvwxyz0123456789"
        }

        self.__load_dataset()
    
    def __load_dataset(self) -> None:
        """
        Loading the dataset. Since this is an image dataset, use `datasets.ImageFolder` from `torchvision`
        """
        self.logger.info(f"[yellow]Loading {self.dataset_path.replace("./", "")}...[/]")
        self.dataset = datasets.ImageFolder(
            root=self.dataset_path,
            transform=self.transform
        )
        self.logger.info(f"[green]Loaded {self.dataset_path.replace("./", "")}[/]")
    
    def _generate_loaders(self, batch_size: int = 32, cores: int = 4) -> tuple[DataLoader, DataLoader]:
        """
        Generate the training and testing dataset.

        Args:
            batch_size (int): Defaults to 32. Groups x amount of images in one
                              batch instead of doing it 1-by-1.
            cores (int): Defaults to 4. Sets the number of CPU cores to use.
                         Higher number of cores for a more powerful system.
        
        Returns:
            train (DataLoader): The generated train data loader.
            test (DataLoader): The generated test data loader.
        """
        self.logger.info("[yellow]Generating dataset split of training and testing...[/]")
        train_sz = int(0.8 * len(self.dataset))
        test_sz = len(self.dataset) - train_sz

        train_ds, test_ds = random_split(
            dataset=self.dataset,
            lengths=[train_sz, test_sz]
        )

        train = DataLoader(
            dataset=train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=cores
        )

        test = DataLoader(
            dataset=test_ds,    
            batch_size=batch_size,
            shuffle=False,
            num_workers=cores
        )

        self.logger.info("[green]Generated dataset split of training and testing[/]")
        return train, test

    def classify(self, epochs: int = 10) -> None:
        """
        Begin classification.

        Args:
            epochs (int): Default 10. Number of epochs to train with.
        
        Returns:
            None
        """
        self.logger.info("[yellow]Starting training...[/]")
        train_loader, test_loader = self._generate_loaders()
        model = tvm.resnet18(pretrained=True)
        model.fc = torch.nn.Linear(model.fc.in_features, 36)

        criterion = tnn.CrossEntropyLoss()
        optimiser = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device=device)
        self.logger.info(f"[green]Assigned task to {'GPU' if torch.cuda.is_available() else 'CPU'}[/]")
        self.logger.info("[yellow]Initialising epochs...[/]")
        
        for x in range(epochs):
            model.train()
            run_loss = 0.0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)

                optimiser.zero_grad()

                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimiser.step()

                run_loss += loss.item()
            
            self.logger.info(f"Epoch: {x + 1}/{epochs}. Loss: {(run_loss / len(train_loader)):.5f}")
        
        self.logger.info("[green]Finished training[/]")

        self.evaluate(
            model=model,
            test_loader=test_loader,
            criterion=criterion,
            device=device
        )

    @torch.no_grad()
    def evaluate(self, model, test_loader, criterion, device) -> None:
        self.logger.info("[yellow]Initialising evaluation[/]")
        model.eval()

        test_loss = 0.0
        corr = 0
        total = 0

        all_predicts = []
        all_labels = []

        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            corr += (predicted == labels).sum().item()
            total += labels.size(0)

            all_predicts.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())


        accuracy = 100 * corr / total
        average = test_loss / len(test_loader)
        self.logger.info(f"[green]Evaluation is complete: Test Loss: {average:.5f}. Accuracy: {accuracy:.2f}%[/]")

        torch.save(model.state_dict(), "asl_classifier.pth")
        self.logger.info("[green]Model saved as asl_classifier.pth[/]")

        target_names = list("abcdefghijklmnopqrstuvwxyz0123456789")

        self.__classification_report(
            all_labels, 
            all_predicts, 
            target_names=target_names, 
            digits=3
        )

        self.__confusion_matrix(
            all_labels,
            all_predicts,
            target_names
        )

    
    def __classification_report(self, all_labels: list, all_predictions: list, target_names: list, digits: int = 3) -> None:
        report = classification_report(
            all_labels,
            all_predictions,
            target_names=target_names,
            digits=digits
        )
        with open(f"{self.output_dir}/class_report.txt", 'w') as f:
            f.write(report)
        if os.path.isfile(f"{self.output_dir}/class_report.txt"):
            self.logger.info(f"[blue]Generated classification report - saved to {self.output_dir}/class_report.txt[/]")
        else:
            self.logger.info(f"[yellow]Generated classification report - could [red]not save locally, displaying[yellow]:\n{report}[/]")
            

    def __confusion_matrix(self, all_labels: list, all_predictions: list, target_names: list) -> None:
        conf_m = confusion_matrix(
            all_labels,
            all_predictions
        )

        displayed = ConfusionMatrixDisplay(
            confusion_matrix=conf_m,
            display_labels=target_names
        )
        figure, axis = plt.subplots(figsize=(12, 12))
        displayed.plot(
            ax=axis,
            xticks_rotation=45,
            cmap='Blues'
        )
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/conf_matrix.png")
        plt.close()
        self.logger.info(f"[blue]Confusion Matrix saved in: {self.output_dir}/conf_matrix.png")

    def _get_classes(self) -> list[str]:
        return os.listdir(self.dataset)

    def predict_image(self, image_path: str) -> str:
        """
        Load an image and predict the class using the model.

        Args:
            image_path (str): /path/to/image
        
        Returns:
            str: The predicted class
        """
        image = Image.open(image_path)
        image = self.transform(image).unsqueeze(0)  # Add batch dimension

        model = tvm.resnet18(pretrained=True)
        model.fc = torch.nn.Linear(model.fc.in_features, 36)
        model.load_state_dict(torch.load("asl_classifier.pth"))
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device=device)

        image = image.to(device)
        # disable gradient tracking
        with torch.no_grad():
            output = model(image)

        # return the index of the highest confidence
        _, predicted = torch.max(output, 1)
        ## ...and match it to the class (letter or digit)
        predicted_class = self.dataset.classes[predicted.item()]

        return predicted_class

    def match_image_with_class(self, image_path: str) -> None:
        """
        Match an image to its predicted class and log the result. Simply printing via the terminal to show what has been done.

        Args:
            image_path (str): /path/to/image
        
        Returns:
            None
        """
        predicted_class = self.predict_image(image_path)
        self.logger.info(f"Predicted class for image {image_path}: [green]{predicted_class}[/]")

    def get_mappings(self) -> dict[str, str]:
        """
        Returns the mappings in `self.sign_langauge_dict`. 
        
        Test function to validate the paths!

        Args:
            None
        
        Returns:
            self.sign_language_dict (dict)
        """
        return self.sign_language_dict

    def display_images(self, images: list[str], delay: int = 0.2) -> None:
        """
        Displays each image that the model is able to identify.

        Args:
            images (list[str]): Images in a list from `self.sign_language_dict`

        Returns:
            None
        """
        for image in images:
            # read the image with opencv
            img = cv2.imread(image)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            self.logger.info(f"[green]Displayed {image}![/]")
            plt.figure()
            plt.imshow(img_rgb)
            # axis is not needed since it's not a graph
            plt.axis('off')
            plt.show()

            # sleep for a little time to add delay
            time.sleep(delay)

            plt.close()

    def text_to_sign_language(self, text: str) -> None:
        """
        Convert text into sign language images based on the mapping.

        Args:
            text (str): The input text to be converted into sign language gestures.
        
        Returns:
            None
        """
        text = text.lower()
        sign_images = []

        for char in text:
            if char in self.sign_language_dict:
                sign_images.append(self.sign_language_dict[char])
            else:
                if char != " ":
                    self.logger.warning(f"ASL for '{char}' not found.")
                else:
                    self.logger.warning("Space detected!")

        self.logger.info(f"Converted text '{text}' into ASL.")
        
        self.display_images(sign_images)


if __name__ == '__main__':
    tsl = TSL(dataset_path="./asl_dataset")
    # print(tsl.get_mappings())
    tsl.classify(epochs=20)

    # Displaying that the model can match images within the dataset accordingly.
    tsl.match_image_with_class(image_path="./asl_dataset/z/hand5_z_dif_seg_5_cropped.jpeg")
    tsl.match_image_with_class(image_path="./asl_dataset/y/hand5_y_dif_seg_5_cropped.jpeg")
    tsl.match_image_with_class(image_path="./asl_dataset/1/hand1_1_bot_seg_1_cropped.jpeg")

    # using an outsider's image to validate the model's accuracy with images OUTSIDE the dataset
    tsl.match_image_with_class(image_path="./2.jpg")

    tsl.text_to_sign_language("herjiven")

    ## instead of building another logger, just use the one within the class instead
    ## works easy this way :)
    tsl.logger.info("[green]I have finished all of my tasks.[/]")
