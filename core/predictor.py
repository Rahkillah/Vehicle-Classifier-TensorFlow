"""
Module de prédiction pour les images
"""
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import glob
from config import IMAGE_SIZE, SEUIL_CONFIANCE_MIN, CLASS_NAMES

class Predictor:
    """Gère les prédictions sur les images"""
    
    def __init__(self, model_path):
        """
        Initialise le prédicteur avec un modèle chargé
        
        Args:
            model_path: Chemin vers le fichier du modèle (.keras)
        """
        # Chargement avec gestion d'erreur pour les objets personnalisés
        try:
            self.model = tf.keras.models.load_model(model_path)
        except Exception as e:
            print(f"Erreur lors du chargement du modèle: {e}")
            print("Tentative de chargement avec custom_objects...")
            
            # Si le modèle contient des objets personnalisés
            custom_objects = {
                'preprocess_input': tf.keras.applications.mobilenet_v2.preprocess_input
            }
            
            try:
                self.model = tf.keras.models.load_model(
                    model_path,
                    custom_objects=custom_objects
                )
            except Exception as e2:
                print(f"Erreur lors du chargement avec custom_objects: {e2}")
                raise
        
        self.class_names = CLASS_NAMES
        
    def predict_image(self, image_path):
        """
        Prédit la classe d'une image
        
        Args:
            image_path: Chemin vers l'image
            
        Returns:
            dict: Résultat de la prédiction
        """
        try:
            # Chargement et prétraitement
            img = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
            img_array = tf.keras.utils.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            
            # Prédiction
            prediction = self.model.predict(img_array, verbose=0)
            prob_voiture = float(prediction[0][0])
            
            # Classification binaire
            if prob_voiture >= 0.5:
                classe_predite = "voitures"
                confiance = prob_voiture * 100
            else:
                classe_predite = "motos"
                confiance = (1.0 - prob_voiture) * 100
            
            # Filtrage des inconnus
            if confiance < SEUIL_CONFIANCE_MIN:
                predicted_class = "INCONNU"
                statut = "À vérifier (Incertain)"
            else:
                predicted_class = classe_predite
                statut = "Fiable"
            
            return {
                "image": os.path.basename(image_path),
                "prediction": predicted_class,
                "confiance": f"{confiance:.2f}%",
                "statut": statut,
                "prob_voiture": prob_voiture
            }
            
        except Exception as e:
            return {
                "image": os.path.basename(image_path),
                "prediction": "ERREUR",
                "confiance": "0.00%",
                "statut": f"Erreur: {str(e)}",
                "prob_voiture": 0.0
            }
    
    def predict_batch(self, image_dir):
        """
        Prédit sur toutes les images d'un dossier
        
        Args:
            image_dir: Dossier contenant les images
            
        Returns:
            pandas.DataFrame: Résultats des prédictions
        """
        # Récupération des images
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        image_paths = []
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
        
        if not image_paths:
            print(f"Aucune image trouvée dans '{image_dir}'")
            return pd.DataFrame()
        
        print(f"--- Analyse de {len(image_paths)} image(s) dans '{image_dir}' ---")
        
        # Prédictions
        results = []
        for img_path in image_paths:
            result = self.predict_image(img_path)
            results.append(result)
        
        # DataFrame
        df = pd.DataFrame(results)
        return df.sort_values(by="image").reset_index(drop=True)