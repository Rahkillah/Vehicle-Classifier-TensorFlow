"""
Script pour ré-entraîner les modèles
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import DataLoader, ModelBuilder, Trainer
from config import MODEL_SAVE_DIR

def retrain_models(model_type="mobilenet"):
    """
    Entraîne les modèles selon le type spécifié
    
    Args:
        model_type: "mobilenet", "cnn", ou "all"
    """
    print("="*60)
    print("RÉ-ENTRAÎNEMENT DES MODÈLES".center(60))
    print("="*60 + "\n")
    
    # Si on veut ré-entraîner un modèle spécifique, on supprime seulement celui-ci
    if model_type == "mobilenet":
        print("Entraînement du modèle MobileNetV2 uniquement...")
        model_path = os.path.join(MODEL_SAVE_DIR, "model_mobilenet.keras")
        if os.path.exists(model_path):
            os.remove(model_path)
            print(f"Ancien modèle MobileNetV2 supprimé")
    elif model_type == "cnn":
        print("Entraînement du modèle CNN Custom uniquement...")
        model_path = os.path.join(MODEL_SAVE_DIR, "model_cnn.keras")
        if os.path.exists(model_path):
            os.remove(model_path)
            print(f"Ancien modèle CNN supprimé")
    else:  # "all"
        print("Entraînement des deux modèles...")
        import shutil
        if os.path.exists(MODEL_SAVE_DIR):
            shutil.rmtree(MODEL_SAVE_DIR)
            print("Anciens modèles supprimés")
    
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # Chargement des données
    data_loader = DataLoader()
    train_ds, val_ds, class_names = data_loader.load_datasets()
    data_augmentation = data_loader.get_data_augmentation()
    
    # Construction et entraînement des modèles
    builder = ModelBuilder()
    trainer = Trainer()
    
    results = {}
    
    # Entraînement du CNN Custom
    if model_type in ["cnn", "all"]:
        print("\n" + "="*40)
        print("CONSTRUCTION DU MODÈLE CNN CUSTOM")
        print("="*40)
        model_cnn = builder.build_cnn_model(data_augmentation)
        
        print("\n Architecture du CNN Custom:")
        model_cnn.summary()
        
        print("\n" + "="*40)
        print("ENTRAÎNEMENT DU CNN CUSTOM")
        print("="*40)
        history_cnn = trainer.train_model(
            model_cnn, train_ds, val_ds, "model_cnn"
        )
        results['cnn'] = history_cnn
        print("Modèle CNN Custom entraîné et sauvegardé avec succès !")
    
    # Entraînement de MobileNetV2
    if model_type in ["mobilenet", "all"]:
        print("\n" + "="*40)
        print("🏗️  CONSTRUCTION DU MODÈLE MOBILENETV2")
        print("="*40)
        model_mobilenet = builder.build_mobilenet_model(data_augmentation)
        
        print("\n Architecture de MobileNetV2:")
        model_mobilenet.summary()
        
        print("\n" + "="*40)
        print("ENTRAÎNEMENT DE MOBILENETV2")
        print("="*40)
        history_mobil = trainer.train_model(
            model_mobilenet, train_ds, val_ds, "model_mobilenet"
        )
        results['mobilenet'] = history_mobil
        print("Modèle MobileNetV2 entraîné et sauvegardé avec succès !")
    
    print("\n" + "="*60)
    print("ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS !".center(60))
    print("="*60)
    
    # Résumé des modèles créés
    print("\nModèles sauvegardés dans 'models/':")
    for file in os.listdir(MODEL_SAVE_DIR):
        if file.endswith('.keras'):
            size = os.path.getsize(os.path.join(MODEL_SAVE_DIR, file)) / (1024 * 1024)
            print(f"  - {file} ({size:.2f} MB)")
    
    return results

if __name__ == "__main__":
    # Par défaut, entraîne MobileNetV2
    import sys
    model_type = sys.argv[1] if len(sys.argv) > 1 else "mobilenet"
    retrain_models(model_type)