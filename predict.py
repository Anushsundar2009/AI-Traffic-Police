import torch
from torch import nn
from torchvision import transforms
from PIL import Image


# -----------------------------
# SETTINGS
# -----------------------------

image_path = r"C:\Users\Anush\Downloads\VehiclesDataset\test\396_jpg.rf.11adad8396d23e876d88845d36642747.jpg"

classes = ["Bus", "Motorcycle", "car", "truck"]

image_size = 128


# -----------------------------
# CNN MODEL
# -----------------------------

class TrafficCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(64 * 16 * 16, 128),

            nn.ReLU(),

            nn.Linear(128, 4)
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
# LOAD IMAGE
# -----------------------------

image = Image.open(image_path)

image = image.convert("RGB")


transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor()
])


image = transform(image)


# Add batch dimension

image = image.unsqueeze(0)


# -----------------------------
# MAKE PREDICTION
# -----------------------------

with torch.no_grad():

    output = model(image)

    probabilities = torch.sigmoid(output)[0]


# -----------------------------
# DISPLAY RESULTS
# -----------------------------

print("\nVehicle Predictions:")
print("--------------------")

for i in range(len(classes)):

    percentage = probabilities[i].item() * 100

    print(
        classes[i],
        ":",
        round(percentage, 2),
        "%"
    )