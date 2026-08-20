import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os


# ---------- SETTINGS ----------

DATASET_PATH = r"C:\Users\Anush\Downloads\VehiclesDataset"

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 5

CLASSES = ["Bus", "Motorcycle", "car", "truck"]


# ---------- DATASET ----------

class VehicleDataset(Dataset):

    def __init__(self, folder):
        self.folder = folder

        csv_file = os.path.join(folder, "_classes.csv")
        self.data = pd.read_csv(csv_file)

        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = os.path.join(self.folder, row["filename"])

        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)

        labels = torch.tensor(
            row[CLASSES].values.astype(float),
            dtype=torch.float32
        )

        return image, labels


# ---------- LOAD DATA ----------

train_dataset = VehicleDataset(
    os.path.join(DATASET_PATH, "train")
)

valid_dataset = VehicleDataset(
    os.path.join(DATASET_PATH, "valid")
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE
)


print("Training images:", len(train_dataset))
print("Validation images:", len(valid_dataset))


# ---------- CNN MODEL ----------

class TrafficCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),

            nn.Linear(128, 4)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


model = TrafficCNN()


# ---------- TRAINING ----------

loss_function = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for images, labels in train_loader:

        predictions = model(images)

        loss = loss_function(predictions, labels)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.4f}"
    )


# ---------- SAVE MODEL ----------

torch.save(
    model.state_dict(),
    "traffic_cnn.pth"
)

print("Model saved as traffic_cnn.pth")