"""
Configuration globale du projet de classification d'images
"""
import os

# Constantes globales
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
DATASET_DIR = "dataset"
TEST_IMAGES_DIR = "test_images"
MODEL_SAVE_DIR = "models"
LOG_DIR = "logs"

# Paramètres d'entraînement
EPOCHS = 15
SEUIL_CONFIANCE_MIN = 70.0

# Classes
CLASS_NAMES = ["motos", "voitures"]  # 0 = motos, 1 = voitures

# Pour s'assurer que les dossiers existent
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)