from tensorflow.keras.models import load_model

from predict import predict_image
from gradcam import generate_gradcam

MODEL_PATH = "../model/model.h5"

IMAGE_PATH = "static/uploads/test.JPG"

OUTPUT_PATH = "static/gradcam/test.JPG"

model = load_model(MODEL_PATH)

result = predict_image(IMAGE_PATH)

predicted_index = result["prediction_index"]

generate_gradcam(
    model,
    IMAGE_PATH,
    OUTPUT_PATH,
    predicted_index
)

print("\nGrad-CAM generated successfully!")