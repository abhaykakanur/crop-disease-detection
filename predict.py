import tensorflow as tf
import numpy as np
import json

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

MODEL_PATH = "../model/model.h5"

CLASS_PATH = "../model/class_names.json"

model = load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:

    class_names = json.load(f)

def predict_image(image_path):

    img = image.load_img(
        image_path,
        target_size=(224,224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array
    )

    predictions = model.predict(
        img_array
    )

    predicted_index = int(
        np.argmax(predictions)
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = float(
        np.max(predictions) * 100
    )

    return {

        "class_name": predicted_class,

        "confidence": round(
            confidence,
            2
        ),

        "prediction_index": predicted_index
    }