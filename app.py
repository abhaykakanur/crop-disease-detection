from flask import Flask, render_template, request
import os

from tensorflow.keras.models import load_model

from predict import predict_image
from disease_info import disease_info
from gradcam import generate_gradcam

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"

GRADCAM_FOLDER = "static/gradcam"

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

model = load_model("../model/model.h5")

@app.route("/", methods=["GET", "POST"])

def index():

    prediction = None
    confidence = None
    image_path = None
    gradcam_path = None
    info = None

    if request.method == "POST":

        file = request.files["file"]

        filepath = os.path.join(
            app.config['UPLOAD_FOLDER'],
            file.filename
        )

        file.save(filepath)

        result = predict_image(filepath)

        prediction = result["class_name"]

        confidence = result["confidence"]

        predicted_index = result["prediction_index"]

        info = disease_info.get(
            prediction,
            {
                "description": "Information unavailable.",
                "treatment": "No treatment data available.",
                "prevention": "No prevention data available."
            }
        )

        gradcam_output = os.path.join(
            GRADCAM_FOLDER,
            file.filename
        )

        generate_gradcam(
            model,
            filepath,
            gradcam_output,
            predicted_index
        )

        image_path = filepath

        gradcam_path = gradcam_output

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_path=image_path,
        gradcam_path=gradcam_path,
        info=info
    )

if __name__ == "__main__":

    app.run(debug=True)