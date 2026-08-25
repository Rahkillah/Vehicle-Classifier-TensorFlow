"""
Module de chargement et préparation des données
"""
import tensorflow as tf
from config import IMAGE_SIZE, BATCH_SIZE, DATASET_DIR
from utils.dataset_cleaner import DatasetCleaner

class DataLoader:
    """Gère le chargement et la préparation des datasets"""
    
    def __init__(self, dataset_dir=DATASET_DIR, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE):
        self.dataset_dir = dataset_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.class_names = []
        
        # Nettoyer le dataset avant le chargement
        cleaner = DatasetCleaner(dataset_dir)
        cleaner.clean()
        
    def load_datasets(self, validation_split=0.2, seed=42):
        """
        Charge les datasets d'entraînement et de validation
        
        Returns:
            train_ds, val_ds, class_names
        """
        print("--- Chargement du Dataset d'Entraînement ---")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            self.dataset_dir,
            validation_split=validation_split,
            subset="training",
            seed=seed,
            image_size=self.image_size,
            batch_size=self.batch_size,
            label_mode="binary",
        )
        
        print("\n--- Chargement du Dataset de Validation ---")
        val_ds = tf.keras.utils.image_dataset_from_directory(
            self.dataset_dir,
            validation_split=validation_split,
            subset="validation",
            seed=seed,
            image_size=self.image_size,
            batch_size=self.batch_size,
            label_mode="binary",
        )
        
        self.class_names = train_ds.class_names
        print(f"\nClasses détectées : {self.class_names}")
        
        # Optimisation des performances
        AUTOTUNE = tf.data.AUTOTUNE
        train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
        val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
        
        return train_ds, val_ds, self.class_names
    
    def get_data_augmentation(self):
        """Retourne le pipeline d'augmentation de données"""
        return tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ])