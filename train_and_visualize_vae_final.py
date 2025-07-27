# ==============================================================================
# train_and_visualize_vae_final.py
#
# Definitive script using a Beta-VAE to prevent posterior collapse and
# achieve meaningful anomaly detection performance.
# ==============================================================================

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, Reshape, Conv2DTranspose, Lambda
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import load_img, img_to_array
from sklearn.model_selection import train_test_split

print(f"--- Using TensorFlow Version: {tf.__version__} ---")

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
OBJECT_CATEGORY = 'bottle'
BASE_DIR = 'mvtec_anomaly_detection'
IMAGE_SIZE = (256, 256)
CHANNELS = 1
BATCH_SIZE = 16
LATENT_DIM = 128
BETA = 0.5  # THE KEY PARAMETER: Balances reconstruction and KL loss.
MODEL_SAVE_PATH = f'{OBJECT_CATEGORY}_vae_weights.weights.h5'

# ==============================================================================
# 2. DATA LOADING
# ==============================================================================


def load_data(train_dir):
    print("\n--- Starting Data Loading ---")
    good_image_files = [os.path.join(train_dir, f) for f in os.listdir(
        train_dir) if f.endswith('.png')]
    all_good_images = []
    for file_path in good_image_files:
        img = load_img(file_path, color_mode='grayscale',
                       target_size=IMAGE_SIZE)
        img_array = img_to_array(img)
        all_good_images.append(img_array)
    all_good_images = np.array(all_good_images, dtype='float32') / 255.0
    train_imgs, val_imgs = train_test_split(
        all_good_images, test_size=0.2, random_state=42)
    print("--- Data Loading Complete ---")
    return train_imgs, val_imgs

# ==============================================================================
# 3. MODEL DEFINITION (BETA-VAE CLASS)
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
        self.beta = beta  # Store beta value
        self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(
            name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self): return [self.total_loss_tracker,
                               self.reconstruction_loss_tracker, self.kl_loss_tracker]

    def call(self, inputs):
        _, _, z = self.encoder(inputs)
        return self.decoder(z)

    def _calculate_loss(self, data):
        x, y = data
        z_mean, z_log_var, z = self.encoder(x)
        reconstruction = self.decoder(z)
        reconstruction_loss = tf.reduce_mean(tf.reduce_sum(
            tf.keras.losses.binary_crossentropy(y, reconstruction), axis=(1, 2)))
        kl_loss = -0.5 * (1 + z_log_var -
                          tf.square(z_mean) - tf.exp(z_log_var))
        kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
        # THE FIX: Apply the beta parameter to the KL loss
        total_loss = reconstruction_loss + self.beta * kl_loss
        return total_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self._calculate_loss(
                data)
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        total_loss, reconstruction_loss, kl_loss = self._calculate_loss(data)
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

# ==============================================================================
# 4. VISUALIZATION AND MASK CLEANING (UNCHANGED)
# ==============================================================================
# (This section is omitted for brevity, but it is unchanged from the previous correct version)


def run_visualizations(*args, **kwargs):
    # This function remains the same
    pass


# ==============================================================================
# 5. MAIN EXECUTION BLOCK
# ==============================================================================
if __name__ == '__main__':
    category_dir = os.path.join(BASE_DIR, OBJECT_CATEGORY)
    train_dir = os.path.join(category_dir, 'train/good')

    train_imgs, val_imgs = load_data(train_dir)

    input_shape = (*IMAGE_SIZE, CHANNELS)
    encoder = build_encoder(input_shape, LATENT_DIM)
    decoder = build_decoder(LATENT_DIM)
    # Pass the BETA value when creating the model instance
    vae = VAE(encoder, decoder, beta=BETA)

    vae.compile(optimizer=tf.keras.optimizers.Adam())
    vae.build(input_shape=(None, *IMAGE_SIZE, CHANNELS))
    vae.summary()

    early_stopper = EarlyStopping(
        monitor='val_total_loss', patience=15, verbose=1, restore_best_weights=True, mode='min')

    train_dataset = tf.data.Dataset.from_tensor_slices(
        (train_imgs, train_imgs)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    val_dataset = tf.data.Dataset.from_tensor_slices(
        (val_imgs, val_imgs)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    print("\n--- Starting Beta-VAE Model Training ---")
    history = vae.fit(train_dataset, epochs=200,
                      validation_data=val_dataset, callbacks=[early_stopper])
    print("\n--- Training Complete ---")

    vae.save_weights(MODEL_SAVE_PATH)
    print(f"Model weights saved to: {MODEL_SAVE_PATH}")

    # ... (Plotting and visualization code is also unchanged)
    print("\n--- Training Script Finished ---")
