# First, install the required dependencies
import subprocess
import sys

def install_dependencies():
    print("Installing required dependencies...")
    packages = ["pydot", "graphviz"]
    for package in packages:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    print("Dependencies installed successfully.")

# Try to import pydot to check if it's installed
try:
    import pydot
    print("pydot is already installed.")
except ImportError:
    install_dependencies()

import tensorflow as tf
from tensorflow.keras import models, layers
import os

# Define your CONFIG dictionary with image dimensions
CONFIG = {
    "img_height": 128,  # Using 128 based on your model summary
    "img_width": 128    # Using 128 based on your model summary
}

# Define your model parameters
filters1 = 32
filters2 = 64
filters3 = 128
dense_units = 256
dropout_rate = 0.5

# Create the model as you defined it
model = models.Sequential([
    layers.Input(shape=(CONFIG["img_height"], CONFIG["img_width"], 3)),

    layers.Conv2D(filters1, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(dropout_rate * 0.5),

    layers.Conv2D(filters2, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(dropout_rate * 0.75),

    layers.Conv2D(filters3, (3, 3), padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(pool_size=(2, 2)),
    layers.Dropout(dropout_rate),

    layers.Flatten(),
    layers.Dense(dense_units, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(dropout_rate),

    layers.Dense(1, activation='sigmoid')  # Binary classifier
])

# Print model summary
model.summary()

# Save the model visualization
# Create output directory if it doesn't exist
output_dir = "model_visualization"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Save as PNG image
try:
    tf.keras.utils.plot_model(
        model,
        to_file=os.path.join(output_dir, "model_architecture.png"),
        show_shapes=True,
        show_dtype=False,
        show_layer_names=True,
        rankdir="TB",  # Top to Bottom layout
        expand_nested=False,
        dpi=96
    )
    print(f"Model architecture image saved to {os.path.join(output_dir, 'model_architecture.png')}")
except Exception as e:
    print(f"Error saving model visualization: {e}")
    print("\nImportant: In addition to installing pydot with pip, you need to install GraphViz on your system.")
    print("For Windows users:")
    print("1. Download GraphViz from https://graphviz.org/download/")
    print("2. Install it and make sure it's in your PATH")
    print("3. You might need to restart your Python environment after installation")