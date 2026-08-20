# 🚦 AI Traffic Police

A computer vision project for classifying different types of vehicles using a Convolutional Neural Network (CNN).

## 📌 Project Overview

AI Traffic Police is a computer vision system designed to assist traffic monitoring by identifying vehicle types from images.

The current system classifies vehicles into four categories:

- Bus
- Motorcycle
- Car
- Truck

The project also provides a simple Streamlit interface where users can upload an image and receive a vehicle prediction along with the model's confidence.

## 🎯 Problem Statement

Traffic authorities deal with large amounts of road images and videos. Automatically identifying vehicle types can help make traffic monitoring more efficient.

This project focuses on the foundation of such a system by using computer vision to classify vehicle images.

## 📊 Dataset Used

The mandatory dataset provided for the project was used.

The dataset contains vehicle images belonging to four classes:

- Bus
- Motorcycle
- Car
- Truck

The dataset was exported from Roboflow and contains thousands of labelled vehicle images.

The dataset was divided into training, validation and testing data.

## 🧠 Methodology

The project uses a Convolutional Neural Network (CNN).

The basic workflow is:

Image
↓
Resize image to 128 × 128
↓
Convert image to tensor
↓
CNN feature extraction
↓
Fully connected layers
↓
Vehicle class prediction

The CNN contains three convolutional layers. Each convolutional layer is followed by a ReLU activation function and max pooling.

The extracted features are then passed to fully connected layers which produce four output values corresponding to the four vehicle classes.

Softmax is used to convert the model output into class probabilities.

The class with the highest probability is selected as the prediction.

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- Pillow
- Pandas

## 📈 Results

The CNN was trained for 5 epochs.

Training loss decreased during training:

| Epoch | Loss |
|------|------|
| 1 | 0.4837 |
| 2 | 0.3513 |
| 3 | 0.2483 |
| 4 | 0.1475 |
| 5 | 0.0625 |

Validation Accuracy:

**79.64%**

The trained model is saved as:

`traffic_cnn.pth`

## 🎯 Confidence Prediction

The application displays the probability of each vehicle class.

The highest probability is treated as the model's confidence in its prediction.

The application also provides a confidence indicator:

- 🟢 High confidence: 80% or above
- 🟡 Moderate confidence: 50% to 79%
- 🔴 Low confidence: below 50%

## ⚠️ Challenges Faced

One of the main challenges was handling images containing multiple vehicles.

The current model performs image-level classification rather than object detection. Therefore, when multiple vehicles are present in one image, the model predicts one overall vehicle class instead of identifying every vehicle separately.

Another challenge was training the model on CPU and finding a suitable CNN architecture that could train within reasonable time.

## 🚀 Future Improvements

Future versions could include:

- Object detection for identifying individual vehicles
- Vehicle counting
- Video analysis
- Traffic density estimation
- Emergency vehicle detection
- Traffic violation detection
- Accident detection
- Multi-camera monitoring
- Analytics dashboard

## 💻 Installation

Clone the repository and install the required libraries:

```bash
pip install -r requirements.txt
