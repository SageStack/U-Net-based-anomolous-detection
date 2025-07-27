# ==============================================================================
# advanced_vae_inspector.py
#
# Loads a pre-trained Beta-VAE and provides an advanced interactive viewer
# showing the original image, reconstruction, anomaly heatmap, ground truth mask,
# and the final predicted mask.
# ==============================================================================

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, Reshape, Conv2DTranspose, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.utils import load_img, img_to_array

print(f"--- Using TensorFlow Version: {tf.__version__} ---")

# ==============================================================================
# 1. CONFIGURATION (MUST match the training script)
# ==============================================================================
OBJECT_CATEGORY = 'bottle'
BASE_DIR = 'mvtec_anomaly_detection'
IMAGE_SIZE = (256, 256)
CHANNELS = 1
LATENT_DIM = 128
BETA = 0.5
MODEL_SAVE_PATH = f'{OBJECT_CATEGORY}_vae_weights.weights.h5'

# --- New setting for generating the predicted mask ---
# Top (100-X)% of errors are marked as anomalies
PREDICTION_THRESHOLD_PERCENTILE = 95

# ==============================================================================
# 2. MODEL DEFINITION (MUST be identical to the training script)
# ==============================================================================


def build_encoder(input_shape, latent_dim):
    encoder_inputs = Input(shape=input_shape)
    x = Conv2D(32, 3, activation="relu", strides=2,
               padding="same")(encoder_inputs)
    x = Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
    x = Flatten()(x)
    x = Dense(16, activation="relu")(x)
    z_mean = Dense(latent_dim, name="z_mean")(x)
    z_log_var = Dense(latent_dim, name="z_log_var")(x)

    def sampling(args):
        z_mean, z_log_var = args
        return z_mean + tf.exp(0.5 * z_log_var) * tf.keras.backend.random_normal(shape=tf.shape(z_mean))
    z = Lambda(sampling, name="z")([z_mean, z_log_var])
    return Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")


def build_decoder(latent_dim):
    latent_inputs = Input(shape=(latent_dim,))
    x = Dense(64 * 64 * 64, activation="relu")(latent_inputs)
    x = Reshape((64, 64, 64))(x)
    x = Conv2DTranspose(64, 3, activation="relu", strides=2, padding="same")(x)
    x = Conv2DTranspose(32, 3, activation="relu", strides=2, padding="same")(x)
    decoder_outputs = Conv2DTranspose(
        1, 3, activation="sigmoid", padding="same")(x)
    return Model(latent_inputs, decoder_outputs, name="decoder")


class VAE(Model):
    def __init__(self, encoder, decoder, beta, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def call(self, inputs):
        _, _, z = self.encoder(inputs)
        return self.decoder(z)

# ==============================================================================
# 3. DATA LOADING FOR INSPECTION (NOW INCLUDES GROUND TRUTH)
# ==============================================================================


def load_all_test_images_with_gt(base_dir, category):
    """Loads all test images and their corresponding ground truth masks."""
    print("\n--- Loading All Test Images and Ground Truth Masks ---")
    test_dir = os.path.join(base_dir, category, 'test')
    gt_dir = os.path.join(base_dir, category, 'ground_truth')
    all_images_info = []

    subfolders = [d for d in os.listdir(
        test_dir) if os.path.isdir(os.path.join(test_dir, d))]

    for folder_name in sorted(subfolders):
        folder_path = os.path.join(test_dir, folder_name)
        image_files = [f for f in sorted(
            os.listdir(folder_path)) if f.endswith('.png')]
        for file_name in image_files:
            image_path = os.path.join(folder_path, file_name)
            mask_path = None
            if folder_name != 'good':
                # Construct path for the ground truth mask
                mask_file_name = os.path.splitext(file_name)[0] + '_mask.png'
                gt_path = os.path.join(gt_dir, folder_name, mask_file_name)
                if os.path.exists(gt_path):
                    mask_path = gt_path

            all_images_info.append(
                {'path': image_path, 'type': folder_name, 'mask_path': mask_path})

    print(f"--- Found {len(all_images_info)} total test images. ---")
    return all_images_info

# ==============================================================================
# 4. ADVANCED INTERACTIVE IMAGE VIEWER
# ==============================================================================


class ImageViewer:
    def __init__(self, vae_model, image_info_list):
        self.model = vae_model
        self.image_info = image_info_list
        self.current_index = 0

        # Create the figure and axes for a 1x5 plot
        self.fig, self.axs = plt.subplots(1, 5, figsize=(20, 5))
        self.fig.subplots_adjust(bottom=0.25)

        # Create navigation buttons
        ax_prev = self.fig.add_axes([0.35, 0.05, 0.1, 0.075])
        self.btn_prev = Button(ax_prev, 'Previous')
        self.btn_prev.on_clicked(self.prev_image)

        ax_next = self.fig.add_axes([0.55, 0.05, 0.1, 0.075])
        self.btn_next = Button(ax_next, 'Next')
        self.btn_next.on_clicked(self.next_image)

        self.update_display()
        plt.show()

    def update_display(self):
        """Loads, processes, and displays the current image and its full analysis."""
        info = self.image_info[self.current_index]

        # --- 1. Load Original Image ---
        img = load_img(info['path'], color_mode='grayscale',
                       target_size=IMAGE_SIZE)
        original_img_array = img_to_array(img) / 255.0
        original_img_batch = np.expand_dims(original_img_array, axis=0)

        # --- 2. Load Ground Truth Mask ---
        if info['mask_path']:
            gt_mask = load_img(
                info['mask_path'], color_mode='grayscale', target_size=IMAGE_SIZE)
            gt_mask_array = img_to_array(gt_mask) / 255.0
        else:  # For 'good' images, ground truth is a black image
            gt_mask_array = np.zeros_like(original_img_array)

        # --- 3. Get VAE Prediction and Calculate Error ---
        reconstructed_img_batch = self.model.predict(original_img_batch)
        error_map = np.abs(original_img_batch -
                           reconstructed_img_batch).squeeze()

        # --- 4. Generate Predicted Mask by Thresholding ---
        threshold = np.percentile(error_map, PREDICTION_THRESHOLD_PERCENTILE)
        predicted_mask = (error_map > threshold).astype(np.float32)

        # --- 5. Update Plots ---
        for ax in self.axs:
            ax.cla()

        self.axs[0].imshow(original_img_array.squeeze(), cmap='gray')
        self.axs[0].set_title("1. Original Image")

        self.axs[1].imshow(reconstructed_img_batch.squeeze(), cmap='gray')
        self.axs[1].set_title("2. VAE Reconstruction")

        self.axs[2].imshow(error_map, cmap='jet')
        self.axs[2].set_title("3. Anomaly Heatmap")

        self.axs[3].imshow(gt_mask_array.squeeze(), cmap='gray')
        self.axs[3].set_title("4. Ground Truth")

        self.axs[4].imshow(predicted_mask, cmap='gray')
        self.axs[4].set_title(
            f"5. Predicted Mask\n(>{PREDICTION_THRESHOLD_PERCENTILE}th percentile)")

        for ax in self.axs:
            ax.axis('off')

        self.fig.suptitle(
            f"Image {self.current_index + 1}/{len(self.image_info)} | Type: '{info['type']}'",
            fontsize=16
        )
        self.fig.canvas.draw_idle()

    def next_image(self, event):
        self.current_index = (self.current_index + 1) % len(self.image_info)
        self.update_display()

    def prev_image(self, event):
        self.current_index = (self.current_index - 1 +
                              len(self.image_info)) % len(self.image_info)
        self.update_display()


# ==============================================================================
# 5. MAIN EXECUTION BLOCK
# ==============================================================================
if __name__ == '__main__':
    # --- 1. Build Model and Load Weights ---
    print("\n--- Initializing VAE Model ---")
    input_shape = (*IMAGE_SIZE, CHANNELS)
    encoder = build_encoder(input_shape, LATENT_DIM)
    decoder = build_decoder(LATENT_DIM)
    vae = VAE(encoder, decoder, beta=BETA)
    vae.build(input_shape=(None, *input_shape))

    try:
        print(f"\n--- Loading weights from: {MODEL_SAVE_PATH} ---")
        vae.load_weights(MODEL_SAVE_PATH)
        print("--- Model weights loaded successfully! ---")
    except FileNotFoundError:
        print(f"\n[ERROR] Model weights file not found at '{MODEL_SAVE_PATH}'")
        exit()

    # --- 2. Load Data and Launch Inspector ---
    all_test_data = load_all_test_images_with_gt(BASE_DIR, OBJECT_CATEGORY)

    if not all_test_data:
        print("\n[ERROR] No test images found. Please check the dataset path.")
        exit()

    print("\n--- Launching Advanced Interactive Inspector ---")
    ImageViewer(vae, all_test_data)

    print("\n--- Inspector Closed. Script Finished. ---")
