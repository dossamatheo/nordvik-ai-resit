import os
import random
from PIL import Image, ImageDraw

def generate_synthetic_dataset(base_dir="carabiner_dataset", num_samples=200):
    """
    Génère un dataset synthétique d'images de mousquetons (bons et défectueux).
    """
    # Création des dossiers
    os.makedirs(f"{base_dir}/good", exist_ok=True)
    os.makedirs(f"{base_dir}/defective", exist_ok=True)

    print(f"Génération de {num_samples} images en cours...")

    for i in range(num_samples):
        # Créer une image blanche 128x128
        img = Image.new('RGB', (128, 128), color='white')
        draw = ImageDraw.Draw(img)
        
        # Dessiner une forme de base (anneau gris simulant un mousqueton)
        draw.ellipse((20, 20, 108, 108), outline=(150, 150, 150), width=12)
        
        # 50% de chance d'être défectueux
        is_defective = random.choice([True, False])
        
        if is_defective:
            # Ajouter un défaut (une fissure simulée par une ligne noire brisée)
            start_x = random.randint(30, 90)
            start_y = random.randint(30, 90)
            draw.line((start_x, start_y, start_x + 15, start_y + 10), fill="black", width=2)
            draw.line((start_x + 15, start_y + 10, start_x + 20, start_y + 25), fill="black", width=2)
            
            img.save(os.path.join(base_dir, "defective", f"img_{i}.jpg"))
        else:
            img.save(os.path.join(base_dir, "good", f"img_{i}.jpg"))
            
    print(f"Terminé ! Le dataset est sauvegardé dans le dossier '{base_dir}'.")

if __name__ == "__main__":
    generate_synthetic_dataset()