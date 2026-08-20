import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import os


# -----------------------------
# SETTINGS
# -----------------------------

dataset_path = r"C:\Users\Anush\Downloads\VehiclesDataset"

classes = ["Bus", "Motorcycle", "car", "truck"]

image_size = 128


# -----------------------------
# DATASET
# -----------------------------

class VehicleDataset(Dataset):

    def __init__(self, folder):

        self.folder = folder

        csv_path = os.path.join(
            folder,
            "_classes.csv"
        )

        self.data = pd.read_csv(csv_path)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])


    def __len__(self):

        return len(self.data)


    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = os.path.join(
            self.folder,
            row["filename"]
        )

        image = Image.open(image_path)

        image = image.convert("RGB")

        image = self.transform(image)


        labels = []

        for class_name in classes:

            labels.append(
                float(row[class_name])
            )

        labels = torch.tensor(labels)

        return image, labels


# -----------------------------
# SAME CNN USED FOR TRAINING
# -----------------------------

class TrafficCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                3,
                16,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),


            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )


        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                64 * 16 * 16,
                128
            ),

            nn.ReLU(),

            nn.Linear(
                128,
                4
            )
        )


    def forward(self, image):

        image = self.features(image)

        image = self.classifier(image)

        return image


# -----------------------------
# LOAD TRAINED MODEL
# -----------------------------

model = TrafficCNN()

model.load_state_dict(
    torch.load("traffic_cnn.pth")
)

model.eval()


# -----------------------------
# VALIDATION DATA
# -----------------------------

valid_folder = os.path.join(
    dataset_path,
    "valid"
)

valid_data = VehicleDataset(valid_folder)

valid_loader = DataLoader(
    valid_data,
    batch_size=32
)


# -----------------------------
# TEST MODEL
# -----------------------------

correct = 0

total = 0


with torch.no_grad():

    for images, labels in valid_loader:

        outputs = model(images)

        predictions = (
            torch.sigmoid(outputs) >= 0.5
        ).float()


        correct += (
            predictions == labels
        ).sum().item()


        total += labels.numel()


accuracy = (
    correct / total
) * 100


print(
    "Validation Accuracy:",
    round(accuracy, 2),
    "%"
)