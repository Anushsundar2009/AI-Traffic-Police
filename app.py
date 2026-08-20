import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# -----------------------------
# CNN model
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


    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# -----------------------------
# Load trained model
# -----------------------------

model = TrafficCNN()

model.load_state_dict(
    torch.load(
        "traffic_cnn.pth",
        map_location="cpu"
    )
)

model.eval()


# -----------------------------
# Vehicle classes
# -----------------------------

classes = [
    "Bus",
    "Motorcycle",
    "Car",
    "Truck"
]


# -----------------------------
# Image preprocessing
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🚦 AI Traffic Police")

st.write(
    "Computer Vision based vehicle classification system"
)

st.write(
    "Upload an image to identify the vehicle type."
)


uploaded_file = st.file_uploader(
    "Upload a vehicle image",
    type=["jpg", "jpeg", "png"]
)


# -----------------------------
# Prediction
# -----------------------------

if uploaded_file is not None:

    # Open image
    image = Image.open(
        uploaded_file
    ).convert("RGB")


    # Display image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )


    # Convert image for CNN
    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)


    # Get prediction
    with torch.no_grad():

        output = model(
            image_tensor
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )[0]


    # Find class with highest probability
    predicted_class = torch.argmax(
        probabilities
    ).item()


    # Get confidence
    confidence = (
        probabilities[predicted_class].item()
        * 100
    )


    # -----------------------------
    # Main prediction
    # -----------------------------

    st.subheader("🚘 Vehicle Prediction")

    st.success(
        f"Detected vehicle: "
        f"{classes[predicted_class]}"
    )


    # -----------------------------
    # Confidence
    # -----------------------------

    st.subheader("🎯 Model Confidence")

    st.write(
        f"{confidence:.2f}%"
    )

    st.progress(
        int(confidence)
    )


    # Confidence message
    if confidence >= 80:

        st.success(
            "🟢 High confidence prediction"
        )

    elif confidence >= 50:

        st.warning(
            "🟡 Moderate confidence - "
            "manual verification recommended"
        )

    else:

        st.error(
            "🔴 Low confidence - "
            "the model is uncertain"
        )


    # -----------------------------
    # Class probabilities
    # -----------------------------

    st.subheader(
        "📊 Class Probabilities"
    )


    for i in range(4):

        percentage = (
            probabilities[i].item()
            * 100
        )

        st.write(
            f"{classes[i]} : {percentage:.2f}%"
        )