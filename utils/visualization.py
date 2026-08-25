"""
Module de visualisation
"""
import matplotlib.pyplot as plt
import numpy as np

class Visualization:
    """Outils de visualisation pour les résultats"""
    
    @staticmethod
    def plot_training_history(history, title="Historique d'entraînement"):
        """
        Affiche les courbes d'entraînement
        
        Args:
            history: Historique d'entraînement Keras
            title: Titre du graphique
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy
        ax1.plot(history.history['accuracy'], label='Train')
        ax1.plot(history.history['val_accuracy'], label='Validation')
        ax1.set_title('Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss
        ax2.plot(history.history['loss'], label='Train')
        ax2.plot(history.history['val_loss'], label='Validation')
        ax2.set_title('Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.suptitle(title)
        plt.tight_layout()
        plt.show()