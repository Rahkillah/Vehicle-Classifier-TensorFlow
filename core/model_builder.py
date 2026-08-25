"""
Module de construction des modèles
"""
import tensorflow as tf
from config import IMAGE_SIZE

class ModelBuilder:
    """Construit les modèles de classification"""
    
    def __init__(self, input_shape=IMAGE_SIZE + (3,)):
        self.input_shape = input_shape
        
    def build_cnn_model(self, data_augmentation):
        """
        Construit un modèle CNN personnalisé
        
        Args:
            data_augmentation: Pipeline d'augmentation de données
            
        Returns:
            Modèle Keras compilé
        """
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=self.input_shape),
            data_augmentation,
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        
        return model
    
    def build_mobilenet_model(self, data_augmentation):
        """
        Construit un modèle MobileNetV2 avec transfer learning
        
        Args:
            data_augmentation: Pipeline d'augmentation de données
            
        Returns:
            Modèle Keras compilé
        """
        # Chargement du modèle de base
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights="imagenet"
        )
        base_model.trainable = False  # Gel des poids pré-entraînés
        
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=self.input_shape),
            data_augmentation,
            tf.keras.layers.Lambda(tf.keras.applications.mobilenet_v2.preprocess_input),
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        
        return model