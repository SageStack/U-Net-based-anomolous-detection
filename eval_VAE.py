# ==============================================================================
# advanced_vae_inspector.py
#
# Loads a pre-trained Beta-VAE and provides an advanced interactive viewer
# showing the original image, reconstruction, anomaly heatmap, ground truth mask,
# and the final predicted mask.
#
# MODIFIED: For 900x900 resolution and compatibility with the updated training script.
# ==============================================================================

import os
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, Reshape, Conv2DTranspose, Lambda, Cropping2D
from tensorflow.keras.models import Model
from tensorflow.keras.utils import load_img, img_to_array

print(f"--- Using TensorFlow Version: {tf.__version__} ---")

# ==============================================================================
# 1. CONFIGURATION (MUST match the training script)
# ==============================================================================
# --- Updated to the full list of categories from the training script ---
AVAILABLE_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
    'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

BASE_DIR = 'mvtec_anomaly_detection'
# --- MODIFIED: Updated to high resolution ---
IMAGE_SIZE = (900, 900)
CHANNELS = 3
LATENT_DIM = 128
BETA = 0.5  # Must be present for VAE class but not used for inference logic

# --- New setting for generating the predicted mask ---
# Top (100-X)% of errors are marked as anomalies
PREDICTION_THRESHOLD_PERCENTILE = 95

# ==============================================================================
# 2. MODEL DEFINITION (MUST be identical to the training script)
# ==============================================================================


def build_encoder(input_shape, latent_dim):
    """Deeper encoder to handle high-resolution 900x900 images."""
    encoder_inputs = Input(shape=input_shape)
    x = Conv2D(32, 3, activation="relu", strides=2,
               padding="same")(encoder_inputs)  # 900 -> 450
    x = Conv2D(64, 3, activation="relu", strides=2,
               padding="same")(x)  # 450 -> 225
    x = Conv2D(128, 3, activation="relu", strides=2,
               padding="same")(x)  # 225 -> 113
    x = Conv2D(256, 3, activation="relu", strides=2,
               padding="same")(x)  # 113 -> 57
    x = Conv2D(512, 3, activation="relu", strides=2,
               padding="same")(x)  # 57 -> 29
    x = Conv2D(512, 3, activation="relu", strides=2,
               padding="same")(x)  # 29 -> 15

    shape_before_flattening = tf.keras.backend.int_shape(x)[1:]
    x = Flatten()(x)
    x = Dense(1024, activation="relu")(x)
    z_mean = Dense(latent_dim, name="z_mean")(x)
    z_log_var = Dense(latent_dim, name="z_log_var")(x)

    def sampling(args):
        z_mean, z_log_var = args
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    z = Lambda(sampling, name="z")([z_mean, z_log_var])
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
    return encoder, shape_before_flattening


def build_decoder(latent_dim, shape_before_flattening):
    """Deeper decoder to mirror the encoder and reconstruct 900x900 images."""
    latent_inputs = Input(shape=(latent_dim,))
    x = Dense(1024, activation="relu")(latent_inputs)
    x = Dense(np.prod(shape_before_flattening), activation="relu")(x)
    x = Reshape(shape_before_flattening)(x)

    x = Conv2DTranspose(512, 3, activation="relu",
                        strides=2, padding="same")(x)  # 15 -> 30
    x = Conv2DTranspose(256, 3, activation="relu",
                        strides=2, padding="same")(x)  # 30 -> 60
    x = Conv2DTranspose(128, 3, activation="relu", strides=2,
                        padding="same")(x)  # 60 -> 120
    x = Conv2DTranspose(64, 3, activation="relu", strides=2,
                        padding="same")(x)  # 120 -> 240
    x = Conv2DTranspose(32, 3, activation="relu", strides=2,
                        padding="same")(x)  # 240 -> 480
    x = Conv2DTranspose(CHANNELS, 3, activation="sigmoid",
                        strides=2, padding="same")(x)  # 480 -> 960

    cropping_size = (x.shape[1] - IMAGE_SIZE[0]) // 2
    decoder_outputs = Cropping2D(
        cropping=((cropping_size, cropping_size), (cropping_size, cropping_size)))(x)

    return Model(latent_inputs, decoder_outputs, name="decoder")


class VAE(Model):
    # This is a simplified VAE class for inference only. It does not need the custom loss logic.
    def __init__(self, encoder, decoder, beta, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        # The 'beta' parameter is kept here to maintain a consistent constructor signature with the training script.
        self.beta = beta

    def call(self, inputs):
        _, _, z = self.encoder(inputs)
        return self.decoder(z)

# ==============================================================================
# 3. DATA LOADING FOR INSPECTION (NOW INCLUDES GROUND TRUTH)
# ==============================================================================


def load_all_test_images_with_gt(base_dir, category):
    """Loads all test images and their corresponding ground truth masks."""
    print(
        f"\n--- Loading All Test Images and Ground Truth Masks for '{category}' ---")
    test_dir = os.path.join(base_dir, category, 'test')
    gt_dir = os.path.join(base_dir, category, 'ground_truth')
    all_images_info = []

    if not os.path.isdir(test_dir):
        print(
            f"\n[ERROR] Directory not found for category '{category}' at: {test_dir}")
        print("Please ensure the dataset is structured correctly.")
        return []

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
                mask_file_name = os.path.splitext(file_name)[0] + '_mask.png'
                gt_path = os.path.join(gt_dir, folder_name, mask_file_name)
                if os.path.exists(gt_path):
                    mask_path = gt_path

            all_images_info.append(
                {'path': image_path, 'type': folder_name, 'mask_path': mask_path})

    print(f"--- Found {len(all_images_info)} total test images. ---")
    return all_images_info

# ==============================================================================
# 4. ADVANCED INTERACTIVE IMAGE VIEWER (WITH GUI CATEGORY SELECTION)
# ==============================================================================


class ImageViewer:
    def __init__(self, vae_model, available_categories):
        self.model = vae_model
        self.available_categories = available_categories
        self.image_info = []
        self.category_name = None
        self.current_index = 0

        self.fig, self.axs = plt.subplots(1, 5, figsize=(20, 5))
        self.fig.subplots_adjust(left=0.22, bottom=0.2)

        ax_radio = self.fig.add_axes([0.02, 0.25, 0.15, 0.6])
        self.radio_buttons = RadioButtons(ax_radio, self.available_categories)
        self.radio_buttons.on_clicked(self.load_category)

        ax_prev = self.fig.add_axes([0.40, 0.05, 0.1, 0.075])
        self.btn_prev = Button(ax_prev, 'Previous')
        self.btn_prev.on_clicked(self.prev_image)

        ax_next = self.fig.add_axes([0.55, 0.05, 0.1, 0.075])
        self.btn_next = Button(ax_next, 'Next')
        self.btn_next.on_clicked(self.next_image)

        self.set_ui_activation(False)
        self.show_placeholder()
        plt.show()

    def set_ui_activation(self, is_active):
        """Enable or disable navigation buttons."""
        self.btn_prev.ax.set_visible(is_active)
        self.btn_next.ax.set_visible(is_active)
        self.fig.canvas.draw_idle()

    def show_placeholder(self):
        """Displays a welcome/instruction message."""
        for ax in self.axs:
            ax.cla()
            ax.axis('off')
        self.fig.suptitle(
            "Welcome! Please select a category from the left to begin.", fontsize=16)
        self.fig.canvas.draw_idle()

    def load_category(self, category_name):
        """Callback function to load model and data for the selected category."""
        print(f"\n--- User selected category: '{category_name}' ---")
        self.category_name = category_name
        self.set_ui_activation(False)

        # --- MODIFIED: Updated model weights filename ---
        model_save_path = f'{self.category_name}_vae_weights_900x900.weights.h5'
        try:
            print(f"--- Loading weights from: {model_save_path} ---")
            # Using by_name=True and skip_mismatch=True can add robustness if needed,
            # but is not necessary if the architecture is identical.
            self.model.load_weights(model_save_path)
            print("--- Model weights loaded successfully! ---")
        except (FileNotFoundError, OSError):
            print(
                f"[ERROR] Model weights file not found at '{model_save_path}'")
            self.fig.suptitle(
                f"ERROR: Weights not found for '{self.category_name}'", color='red')
            self.image_info = []
            self.fig.canvas.draw_idle()
            return

        self.image_info = load_all_test_images_with_gt(
            BASE_DIR, self.category_name)
        if not self.image_info:
            print("[ERROR] No test images found for this category.")
            self.fig.suptitle(
                f"ERROR: No test images found for '{self.category_name}'", color='red')
            self.fig.canvas.draw_idle()
            return

        self.current_index = 0
        self.set_ui_activation(True)
        self.update_display()

    def update_display(self):
        """Loads, processes, and displays the current image and its full analysis."""
        if not self.image_info:
            self.show_placeholder()
            return

        info = self.image_info[self.current_index]

        # Original Image
        img = load_img(info['path'], color_mode='rgb',
                       target_size=IMAGE_SIZE)
        original_img_array = img_to_array(img) / 255.0
        original_img_batch = np.expand_dims(original_img_array, axis=0)

        # Ground Truth Mask
        if info['mask_path']:
            gt_mask = load_img(
                info['mask_path'], color_mode='grayscale', target_size=IMAGE_SIZE)
            gt_mask_array = img_to_array(gt_mask) / 255.0
        else:
            # Create a black mask if it's a 'good' image
            gt_mask_array = np.zeros((*IMAGE_SIZE, 1), dtype=np.float32)

        # VAE Prediction and Error
        reconstructed_img_batch = self.model.predict(original_img_batch)
        error = np.abs(original_img_batch - reconstructed_img_batch)
        error_map = np.mean(error, axis=-1).squeeze()

        # Generate Predicted Mask
        threshold = np.percentile(error_map, PREDICTION_THRESHOLD_PERCENTILE)
        predicted_mask = (error_map > threshold).astype(np.float32)

        # Update Plots
        titles = ["1. Original Image", "2. VAE Reconstruction", "3. Anomaly Heatmap",
                  "4. Ground Truth", f"5. Predicted Mask\n(>{PREDICTION_THRESHOLD_PERCENTILE}th percentile)"]
        images = [original_img_array.squeeze(), reconstructed_img_batch.squeeze(
        ), error_map, gt_mask_array.squeeze(), predicted_mask]
        cmaps = ['viridis', 'viridis', 'jet', 'gray', 'gray']

        for i, (ax, title, image, cmap) in enumerate(zip(self.axs, titles, images, cmaps)):
            ax.cla()
            ax.imshow(image, cmap=cmap)
            ax.set_title(title)
            ax.axis('off')

        # Set consistent color scale for heatmap
        self.axs[2].images[0].set_clim(0, 1)

        self.fig.suptitle(
            f"Category: '{self.category_name}' | Image {self.current_index + 1}/{len(self.image_info)} | Type: '{info['type']}'",
            fontsize=16)
        self.fig.canvas.draw_idle()

    def next_image(self, event):
        if not self.image_info:
            return
        self.current_index = (self.current_index + 1) % len(self.image_info)
        self.update_display()

    def prev_image(self, event):
        if not self.image_info:
            return
        self.current_index = (self.current_index - 1 +
                              len(self.image_info)) % len(self.image_info)
        self.update_display()


# ==============================================================================
# 5. MAIN EXECUTION BLOCK (MODIFIED FOR NEW ARCHITECTURE)
# ==============================================================================
if __name__ == '__main__':
    # --- 1. Build the VAE model structure (once) ---
    print("\n--- Initializing VAE Model Structure for 900x900 Resolution ---")
    input_shape = (*IMAGE_SIZE, CHANNELS)

    # MODIFIED: Build the encoder and decoder using the new functions
    encoder, shape_before_flattening = build_encoder(input_shape, LATENT_DIM)
    decoder = build_decoder(LATENT_DIM, shape_before_flattening)

    vae = VAE(encoder, decoder, beta=BETA)
    # The 'build' step is crucial for the model to be aware of its weights' shapes before loading them
    vae.build(input_shape=(None, *input_shape))
    print("--- Model structure created. ---")

    # --- 2. Launch the Inspector with Category Selection GUI ---
    print("\n--- Launching Advanced Interactive Inspector ---")
    print("--- Please select a category from the GUI window to load data. ---")
    ImageViewer(vae, AVAILABLE_CATEGORIES)

    print("\n--- Inspector Closed. Script Finished. ---")
