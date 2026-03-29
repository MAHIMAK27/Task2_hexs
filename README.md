# 😊 Emotion Detection System

A deep learning-based application that detects human emotions from facial expressions using a trained model.

---

## 🚀 Features
- 😃 Detects emotions from face in real-time or images
- 🧠 Uses trained deep learning model (.h5)
- 👁️ Face detection using Haar Cascade
- ⚡ Fast and efficient prediction

---

## 🛠️ Tech Stack
- Python
- OpenCV
- TensorFlow / Keras
- Haar Cascade Classifier

---

## 📁 Project Structure

.
├── train.py # Model training script
├── test.py # Emotion detection script
├── Emotion_Detection.h5 # Trained model
├── haarcascade_frontalface_default.xml


---

## ▶️ How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Task2_hexs.git
   cd Task2_hexs

Install dependencies:

pip install opencv-python tensorflow numpy

Run emotion detection:

python test.py
🧠 Model Info
Model trained using facial expression dataset
Saved as .h5 file
Predicts emotions like:
Happy 😊
Sad 😢
Angry 😠
Surprise 😲
Neutral 😐
📌 Output
Detects face in image/video
Displays predicted emotion label
