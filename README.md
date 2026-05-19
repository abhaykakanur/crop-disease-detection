# Crop Disease Detection System 🌱🔍

An intelligent web application that detects and classifies crop diseases from plant leaf images using Deep Learning. It also provides visual explanations using Grad-CAM heatmaps and offers detailed information, treatment, and prevention strategies for the detected disease.

## Features ✨

*   **Accurate Disease Classification:** Uses a trained TensorFlow/Keras model to predict crop diseases.
*   **Visual Explanations (Grad-CAM):** Generates Grad-CAM heatmaps to show which parts of the leaf the AI model focused on when making its prediction, enhancing interpretability and trust.
*   **Actionable Insights:** Provides detailed descriptions, recommended treatments, and prevention strategies for the identified disease.
*   **User-Friendly Interface:** A web-based UI built with Flask for easy image uploads and real-time results.
*   **Supported Crops:** Currently supports diseases across 3 major crops (15 classes total):
    *   **Pepper (Bell):** Bacterial Spot, Healthy
    *   **Potato:** Early Blight, Late Blight, Healthy
    *   **Tomato:** Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites (Two-spotted), Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy

## Project Structure 📁

```text
crop_disease_project/
├── dataset/             # (Optional) Directory for training images
├── flask_app/           # The main web application code
│   ├── app.py           # Flask application routing and logic
│   ├── predict.py       # Inference script for loading model and predicting
│   ├── gradcam.py       # Script for generating Grad-CAM heatmaps
│   ├── disease_info.py  # Dictionary of disease descriptions and treatments
│   ├── model/           # Contains the trained model.h5 and class_names.json
│   ├── static/          # CSS, JS, and uploaded/generated images
│   ├── templates/       # HTML templates (index.html)
│   └── requirements.txt # Python dependencies
├── notebooks/           # Jupyter notebooks and training scripts (train.py, data_check.py)
├── gradcam/             # Output folder for standalone Grad-CAM tests
├── report/              # Project reports and documentation
└── screenshots/         # Screenshots for documentation
```

## Setup & Installation 🚀

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your system.

### 2. Clone the repository or navigate to the project directory
```bash
cd path/to/crop_disease_project
```

### 3. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
```

Activate the environment:
*   **Windows:** `venv\Scripts\activate`
*   **Mac/Linux:** `source venv/bin/activate`

### 4. Install Dependencies
```bash
cd flask_app
pip install -r requirements.txt
```

## Running the Application 🖥️

1.  Make sure you are in the `flask_app` directory with your virtual environment activated.
2.  Run the Flask app:
    ```bash
    python app.py
    ```
3.  Open your web browser and navigate to `http://127.0.0.1:5000`
4.  Upload an image of a plant leaf and click "Predict" to see the results.

## Technical Stack 🛠️

*   **Backend:** Python, Flask
*   **Deep Learning:** TensorFlow / Keras (EfficientNet preprocessing)
*   **Image Processing:** OpenCV (cv2), Pillow (PIL), NumPy
*   **Visualization:** Matplotlib, Grad-CAM
*   **Frontend:** HTML, CSS, JavaScript (via Flask templates)

## How it Works 🧠

1.  **Image Upload:** The user uploads an image via the web interface.
2.  **Preprocessing:** The image is resized to 224x224 and preprocessed.
3.  **Prediction:** The image is passed through the trained `.h5` model to get a confidence score and class index.
4.  **Grad-CAM Generation:** The `gradcam.py` script computes the gradient of the predicted class with respect to the final convolutional layer of the model to produce a heatmap.
5.  **Information Retrieval:** The predicted class is used to fetch relevant disease details from `disease_info.py`.
6.  **Display:** The original image, prediction, confidence, Grad-CAM heatmap, and disease information are rendered on the results page.

## Future Improvements 📈

*   Expand the dataset to include more crops (e.g., Apple, Corn, Grape).
*   Deploy the application to a cloud platform (e.g., Google Cloud, AWS, Render).
*   Add a mobile-friendly PWA (Progressive Web App) frontend.

---
*Developed for agricultural disease management and early detection.*
