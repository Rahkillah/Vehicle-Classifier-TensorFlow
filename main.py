#!/usr/bin/env python
"""
Application de classification d'images - Motos vs Voitures
"""
import os
import sys
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import DataLoader, ModelBuilder, Trainer, Predictor
from utils import Visualization, ImageUtils
from config import MODEL_SAVE_DIR, TEST_IMAGES_DIR, IMAGE_SIZE, SEUIL_CONFIANCE_MIN

def train_models(model_type="mobilenet"):
    """
    Entraîne les modèles selon le type spécifié
    
    Args:
        model_type: "mobilenet", "cnn", ou "all"
    """
    print("\n" + "="*60)
    print("ENTRAÎNEMENT DES MODÈLES".center(60))
    print("="*60 + "\n")
    
    if model_type == "mobilenet":
        print("Entraînement de MobileNetV2 (par défaut)")
    elif model_type == "cnn":
        print("Entraînement de CNN Custom")
    else:
        print("Entraînement des deux modèles")
    
    # Supprimer les anciens modèles spécifiques
    if model_type == "mobilenet":
        model_path = os.path.join(MODEL_SAVE_DIR, "model_mobilenet.keras")
        if os.path.exists(model_path):
            os.remove(model_path)
            print("Ancien modèle MobileNetV2 supprimé")
    elif model_type == "cnn":
        model_path = os.path.join(MODEL_SAVE_DIR, "model_cnn.keras")
        if os.path.exists(model_path):
            os.remove(model_path)
            print("Ancien modèle CNN supprimé")
    else:  # "all"
        import shutil
        if os.path.exists(MODEL_SAVE_DIR):
            shutil.rmtree(MODEL_SAVE_DIR)
            print("Anciens modèles supprimés")
    
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Chargement des données
    data_loader = DataLoader()
    train_ds, val_ds, class_names = data_loader.load_datasets()
    data_augmentation = data_loader.get_data_augmentation()
    
    # Construction des modèles
    builder = ModelBuilder()
    trainer = Trainer()
    
    start_time = time.time()
    
    # Entraînement du CNN Custom
    if model_type in ["cnn", "all"]:
        print("\n" + "="*40)
        print("CONSTRUCTION DU MODÈLE CNN CUSTOM")
        print("="*40)
        model_cnn = builder.build_cnn_model(data_augmentation)
        model_cnn.summary()
        
        print("\n" + "="*40)
        print("ENTRAÎNEMENT DU CNN CUSTOM")
        print("="*40)
        history_cnn = trainer.train_model(
            model_cnn, train_ds, val_ds, "model_cnn"
        )
        print("Modèle CNN Custom sauvegardé")
    
    # Entraînement de MobileNetV2
    if model_type in ["mobilenet", "all"]:
        print("\n" + "="*40)
        print("CONSTRUCTION DU MODÈLE MOBILENETV2")
        print("="*40)
        model_mobilenet = builder.build_mobilenet_model(data_augmentation)
        model_mobilenet.summary()
        
        print("\n" + "="*40)
        print("NTRAÎNEMENT DE MOBILENETV2")
        print("="*40)
        history_mobil = trainer.train_model(
            model_mobilenet, train_ds, val_ds, "model_mobilenet"
        )
        print("Modèle MobileNetV2 sauvegardé")
    
    elapsed = time.time() - start_time
    print(f"\nEntraînement terminé en {elapsed:.2f} secondes")
    
    # Afficher les modèles créés
    print("\nModèles sauvegardés:")
    for file in os.listdir(MODEL_SAVE_DIR):
        if file.endswith('.keras'):
            size = os.path.getsize(os.path.join(MODEL_SAVE_DIR, file)) / (1024 * 1024)
            print(f"  - {file} ({size:.2f} MB)")
    
    return True

def test_images(model_type="mobilenet"):
    """Teste les modèles sur des images"""
    print("\n" + "="*60)
    print("TEST SUR IMAGES".center(60))
    print("="*60 + "\n")
    
    # Choix du modèle
    if model_type == "cnn":
        model_path = os.path.join(MODEL_SAVE_DIR, "model_cnn.keras")
        model_name = "CNN Custom"
    else:
        model_path = os.path.join(MODEL_SAVE_DIR, "model_mobilenet.keras")
        model_name = "MobileNetV2"
    
    if not os.path.exists(model_path):
        print(f"Erreur: Modèle {model_path} non trouvé.")
        print(f"Lancez d'abord: python main.py train --model {model_type}")
        return None
    
    print(f"Utilisation du modèle: {model_name}")
    predictor = Predictor(model_path)
    
    # Test sur le dossier test_images
    if os.path.exists(TEST_IMAGES_DIR):
        df_results = predictor.predict_batch(TEST_IMAGES_DIR)
        if not df_results.empty:
            print("\n RÉSULTATS DES PRÉDICTIONS:")
            print(df_results.to_string(index=False))
            return df_results
    else:
        print(f"  Dossier '{TEST_IMAGES_DIR}' non trouvé.")
    
    return None

def webcam_detection(model_type="mobilenet"):
    """Lance la détection en temps réel via webcam"""
    print("\n" + "="*60)
    print("DÉTECTION TEMPS RÉEL - WEBCAM".center(60))
    print("="*60 + "\n")
    
    try:
        import cv2
    except ImportError:
        print(" Erreur: OpenCV non installé.")
        print(" Installez-le avec: pip install opencv-python")
        return
    
    # Choix du modèle
    if model_type == "cnn":
        model_path = os.path.join(MODEL_SAVE_DIR, "model_cnn.keras")
        model_name = "CNN Custom"
        model_type_str = "cnn"
    else:
        model_path = os.path.join(MODEL_SAVE_DIR, "model_mobilenet.keras")
        model_name = "MobileNetV2"
        model_type_str = "mobilenet"
    
    if not os.path.exists(model_path):
        print(f" Erreur: Modèle {model_path} non trouvé.")
        print(f" Lancez d'abord: python main.py train --model {model_type}")
        return
    
    print(f" Modèle chargé: {model_name}")
    
    # Chargement du modèle
    predictor = Predictor(model_path)
    model = predictor.model
    
    # Initialisation webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(" Erreur: Impossible d'accéder à la webcam.")
        print(" Vérifiez qu'elle n'est pas utilisée par une autre application.")
        return
    
    print("🎥 Webcam activée. Appuyez sur 'q' pour quitter.")
    print(f" Seuil de confiance: {SEUIL_CONFIANCE_MIN}%")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        try:
            # Prétraitement selon le modèle
            img_array = ImageUtils.preprocess_for_prediction(frame, model_type_str)
            
            # Prédiction
            prediction = model.predict(img_array, verbose=0)
            prob_voiture = float(prediction[0][0])
            
            # Affichage
            text, color, is_confident, statut = ImageUtils.get_prediction_text(prob_voiture)
            
            cv2.putText(
                frame,
                text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
                cv2.LINE_AA
            )
            
            # Afficher le nom du modèle
            cv2.putText(
                frame,
                f" Modele: {model_name}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
                cv2.LINE_AA
            )
            
        except Exception as e:
            cv2.putText(
                frame,
                f" Erreur: {str(e)[:30]}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )
        
        cv2.imshow("Detection Motos/Voitures - Temps Reel", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(" Webcam désactivée.")

def main():
    parser = argparse.ArgumentParser(
        description="Classification d'images - Motos vs Voitures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=""" EXEMPLES D'UTILISATION:
  python main.py train                     # Entraîne MobileNetV2 (par défaut)
  python main.py train --model cnn         # Entraîne CNN Custom
  python main.py train --model all         # Entraîne les deux modèles
  
  python main.py test                      # Teste avec MobileNetV2 (par défaut)
  python main.py test --model cnn          # Teste avec CNN Custom
  
  python main.py webcam                    # Webcam avec MobileNetV2 (par défaut)
  python main.py webcam --model cnn        # Webcam avec CNN Custom
        """
    )
    
    parser.add_argument(
        "action",
        nargs="?",
        default="test",
        choices=["train", "test", "webcam", "all"],
        help="Action à exécuter"
    )
    
    parser.add_argument(
        "--model",
        default="mobilenet",
        choices=["mobilenet", "cnn", "all"],
        help="Modèle à utiliser/entraîner (mobilenet, cnn, ou all)"
    )
    
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Chemin d'une image spécifique (pour test)"
    )
    
    args = parser.parse_args()
    
    # Désactiver les logs TensorFlow trop verbeux
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    print("\n" + "="*60)
    print("CLASSIFICATION IMAGES - MOTOS VS VOITURES".center(60))
    print("="*60)
    
    if args.action == "train":
        train_models(args.model)
    
    elif args.action == "test":
        if args.image_path and os.path.exists(args.image_path):
            # Test sur une image spécifique
            if args.model == "cnn":
                model_path = os.path.join(MODEL_SAVE_DIR, "model_cnn.keras")
            else:
                model_path = os.path.join(MODEL_SAVE_DIR, "model_mobilenet.keras")
            
            if os.path.exists(model_path):
                predictor = Predictor(model_path)
                result = predictor.predict_image(args.image_path)
                print(f"\n Modèle: {args.model.upper()}")
                print(" RÉSULTAT:")
                for key, value in result.items():
                    print(f"  {key}: {value}")
            else:
                print(f"Modèle {args.model} non trouvé.")
                print(f"Lancez: python main.py train --model {args.model}")
        else:
            # Test sur le dossier test_images
            test_images(args.model)
    
    elif args.action == "webcam":
        webcam_detection(args.model)
    
    elif args.action == "all":
        # Exécute tout: entraînement + test + webcam
        train_models(args.model)
        test_images(args.model)
        webcam_detection(args.model)
    
    print("\n" + "="*60)
    print("FIN DE L'EXÉCUTION".center(60))
    print("="*60)

if __name__ == "__main__":
    main()