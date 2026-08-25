"""
Module de nettoyage du dataset
"""
import os
import tensorflow as tf

class DatasetCleaner:
    """Nettoie le dataset des images incompatibles"""
    
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir
        
    def clean(self):
        """
        Supprime les images corrompues ou incompatibles
        """
        print("--- Nettoyage du dataset ---")
        fichiers_supprimes = 0
        
        for root, dirs, files in os.walk(self.dataset_dir):
            for file in files:
                file_path = os.path.join(root, file)
                
                try:
                    # Tentative de décodage TensorFlow
                    img_raw = tf.io.read_file(file_path)
                    tf.io.decode_image(img_raw, channels=3, expand_animations=False)
                    
                except tf.errors.InvalidArgumentError:
                    print(f"Fichier incompatible supprimé : {file_path}")
                    try:
                        os.remove(file_path)
                        fichiers_supprimes += 1
                    except Exception as e:
                        print(f"Impossible de supprimer {file_path} : {e}")
        
        print(f"Nettoyage terminé. {fichiers_supprimes} fichier(s) supprimé(s).")
        return fichiers_supprimes