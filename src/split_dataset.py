import os
import shutil
import random

# Paths
original_dataset_dir = '../PlantVillage'  # Folder with raw class folders
base_dir = '../data'                      # Target folder for split data
train_dir = os.path.join(base_dir, 'train')
test_dir = os.path.join(base_dir, 'test')

# Split ratio (e.g., 80% train, 20% test)
split_ratio = 0.8

# Create target folders if they don't exist
for target in [train_dir, test_dir]:
    os.makedirs(target, exist_ok=True)

# Go through each class folder in the original dataset
for class_name in os.listdir(original_dataset_dir):
    class_path = os.path.join(original_dataset_dir, class_name)
    
    # Skip non-directories
    if not os.path.isdir(class_path):
        continue

    # Get all image files in the class folder
    images = [f for f in os.listdir(class_path) 
              if os.path.isfile(os.path.join(class_path, f)) 
              and f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not images:
        print(f"⚠️  No images found in: {class_name}")
        continue

    random.shuffle(images)

    # Calculate split
    split_point = int(len(images) * split_ratio)
    train_images = images[:split_point]
    test_images = images[split_point:]

    # Create class subfolders
    os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
    os.makedirs(os.path.join(test_dir, class_name), exist_ok=True)

    # Copy images
    for image in train_images:
        src = os.path.join(class_path, image)
        dst = os.path.join(train_dir, class_name, image)
        shutil.copy(src, dst)

    for image in test_images:
        src = os.path.join(class_path, image)
        dst = os.path.join(test_dir, class_name, image)
        shutil.copy(src, dst)

    print(f"✅ {class_name}: {len(train_images)} train | {len(test_images)} test")

print("\n🎉 Dataset successfully split into /data/train and /data/test.")
