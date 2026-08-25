"""
Module d'entraînement des modèles
"""
import os
import tensorflow as tf
from config import MODEL_SAVE_DIR, EPOCHS, LOG_DIR

class Trainer:
    """Gère l'entraînement des modèles"""
    
    def __init__(self, model_save_dir=MODEL_SAVE_DIR):
        self.model_save_dir = model_save_dir
        self.early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )
        
        # Callback pour TensorBoard
        self.tensorboard = tf.keras.callbacks.TensorBoard(
            log_dir=LOG_DIR,
            histogram_freq=1,
            update_freq='epoch'
        )
    
    def train_model(self, model, train_ds, val_ds, model_name, epochs=EPOCHS):
        """
        Entraîne un modèle et sauvegarde l'historique
        
        Args:
            model: Modèle Keras à entraîner
            train_ds: Dataset d'entraînement
            val_ds: Dataset de validation
            model_name: Nom du modèle (pour sauvegarde)
            epochs: Nombre d'époques
            
        Returns:
            history: Historique d'entraînement
        """
        print(f"\n--- Entraînement de {model_name} ---")
        
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=[self.early_stop, self.tensorboard]
        )
        
        # Sauvegarde du modèle
        model_path = os.path.join(self.model_save_dir, f"{model_name}.keras")
        model.save(model_path)
        print(f"Modèle sauvegardé : {model_path}")
        
        return history