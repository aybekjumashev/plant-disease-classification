# 🌿 Plant Disease Image Classification

## 📌 Project Overview
This is an end-to-end Computer Vision project designed to detect plant diseases from images of leaves. The model uses **Transfer Learning** based on the **ResNet18** architecture and has been trained to classify 15 different categories of plant diseases and healthy leaves. 

The project includes a full pipeline from data preprocessing and augmentation to model training, evaluation, and a **Streamlit** web application for real-time inference.

## 🎯 Learning Goals Achieved
* **Computer Vision:** Image preprocessing, Data Augmentation (Albumentations/Torchvision).
* **Deep Learning:** Fine-tuning a pre-trained CNN (ResNet18) using **PyTorch**.
* **Model Evaluation:** Generating Classification Reports (Precision, Recall, F1-Score) and Confusion Matrices.
* **Deployment:** Building a user-friendly UI with **Streamlit**.

## 📊 Dataset
The model was trained on a subset of the **PlantVillage Dataset**.
* **Total Images:** 20,638
* **Training Set:** 16,510 images
* **Validation Set:** 4,128 images
* **Number of Classes:** 15 (e.g., Potato Early Blight, Tomato Bacterial Spot, Healthy leaves, etc.)

## 🚀 Performance & Metrics
The model achieved outstanding performance after just a few epochs of training:
* **Validation Accuracy:** **97%**
* **F1-Score:** Ranges between 0.94 and 0.99 across all classes.

*(You can add the `confusion_matrix.png` image here if you upload it to the repo)*
<!-- ![Confusion Matrix](models/confusion_matrix.png) -->

## 💻 Tech Stack
* **Language:** Python
* **Deep Learning Framework:** PyTorch, Torchvision
* **Data Processing:** NumPy, Pandas, Scikit-learn, OpenCV/PIL
* **Visualization:** Matplotlib, Seaborn
* **Web App:** Streamlit

## 📁 Project Structure
```text
plant-disease-classification/
├── data/                  # Dataset folder (not uploaded to GitHub due to size)
├── models/                # Saved weights (best_model.pth), classes.txt, and confusion_matrix.png
├── src/                   # Source code
│   ├── dataset.py         # Data loading and augmentation
│   ├── train.py           # Training loop and saving the model
│   └── eval.py            # Evaluation metrics and plots
├── app/                   
│   └── app.py             # Streamlit Web Application
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## ⚙️ How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/YourUsername/plant-disease-classification.git
cd plant-disease-classification
```

**2. Create a virtual environment and install dependencies**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. Run the Streamlit Web App**
```bash
streamlit run app/app.py
```
*Note: Ensure that the `best_model.pth` and `classes.txt` files are present in the `models/` directory.*