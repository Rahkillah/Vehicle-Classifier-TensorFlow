"""
Utilitaires pour le traitement d'images
"""
import cv2
import numpy as np
import tensorflow as tf
from config import IMAGE_SIZE, CLASS_NAMES, SEUIL_CONFIANCE_MIN

class ImageUtils:
    """Utilitaires pour le traitement d'images"""
    
    @staticmethod
    def preprocess_for_prediction(image, model_type="mobilenet"):
        """
        Prétraite une image pour la prédiction
        
        Args:
            image: Image (format OpenCV BGR)
            model_type: "mobilenet" ou "cnn"
            
        Returns:
            numpy.ndarray: Image prétraitée
        """
        # Conversion BGR -> RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Redimensionnement
        resized = cv2.resize(rgb_image, IMAGE_SIZE)
        
        # Normalisation selon le type de modèle
        img_array = tf.keras.utils.img_to_array(resized)
        img_array = np.expand_dims(img_array, axis=0)
        
        if model_type == "mobilenet":
            # Normalisation pour MobileNetV2: [-1, 1]
            img_array = img_array / 127.5 - 1.0
        else:
            # Normalisation pour CNN: [0, 1]
            img_array = img_array / 255.0
        
        return img_array
    
    @staticmethod
    def get_prediction_text(prob_voiture, seuil=SEUIL_CONFIANCE_MIN, model_name="MobileNetV2"):
        """
        Génère le texte d'affichage pour une prédiction avec nom du modèle
        """
        if prob_voiture >= 0.5:
            classe = "voitures"
            confiance = prob_voiture * 100
        else:
            classe = "motos"
            confiance = (1.0 - prob_voiture) * 100
        
        if confiance < seuil:
            statut = "INCONNU"
            color = (0, 165, 255)
            is_confident = False
        else:
            statut = classe.upper()
            color = (0, 255, 0) if classe == "voitures" else (255, 0, 0)
            is_confident = True
        
        text = f"{model_name}: {statut} ({confiance:.1f}%)"
        return text, color, is_confident, statut