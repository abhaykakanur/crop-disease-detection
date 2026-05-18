import tensorflow as tf
import numpy as np
import cv2

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

def generate_gradcam(
    model,
    image_path,
    output_path,
    predicted_index
):

    img = image.load_img(
        image_path,
        target_size=(224,224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    processed_img = preprocess_input(
        img_array
    )

    efficientnet_model = model.get_layer(
        "efficientnetb3"
    )

    target_layer = efficientnet_model.get_layer(
        "block6a_expand_activation"
    )

    grad_model = tf.keras.models.Model(
        inputs=efficientnet_model.input,
        outputs=[
            target_layer.output,
            efficientnet_model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            processed_img
        )

        pooled_output = model.layers[2](
            predictions
        )

        pooled_output = model.layers[3](
            pooled_output,
            training=False
        )

        dense_output = model.layers[4](
            pooled_output
        )

        dense_output = model.layers[5](
            dense_output,
            training=False
        )

        final_output = model.layers[6](
            dense_output
        )

        loss = final_output[:, predicted_index]

    grads = tape.gradient(
        loss,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0,1,2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        tf.multiply(
            pooled_grads,
            conv_outputs
        ),
        axis=-1
    )

    heatmap = np.maximum(
        heatmap,
        0
    )

    heatmap /= np.max(
        heatmap
    )

    

    heatmap = cv2.resize(
        heatmap,
        (224,224)
    )

    heatmap = cv2.GaussianBlur(
        heatmap,
        (7,7),
        0
    )

    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap_colored = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    original_img = cv2.imread(
        image_path
    )

    original_img = cv2.resize(
        original_img,
        (224,224)
    )

    superimposed_img = cv2.addWeighted(
        original_img,
        0.65,
        heatmap_colored,
        0.5,
        0
    )

    cv2.imwrite(
        output_path,
        superimposed_img
    )

    return output_path