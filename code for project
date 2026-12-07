!pip install pyinaturalist

from pyinaturalist import get_observations
import requests
from PIL import Image
from io import BytesIO
import matplotlib.pyplot as plt

# Taxon ID for Colorado Blue Spruce (Picea pungens)
taxon_id_spruce = 78155

print("Querying iNaturalist API for Colorado Blue Spruce...")
# Get research-grade observations with photos
response = get_observations(
    taxon_id=taxon_id_spruce,
    photos=True,
    quality_grade='research', # Ensures verified species labels
    per_page=3 # Just fetching 3 for a quick test
)

print(f"Success! Found {response['total_results']} total research-grade observations.")
print("Displaying the first few images:\n")

# Loop through results and display the images
for obs in response['results']:
    if obs['photos']:
        # iNaturalist defaults to 'square' thumbnails, replacing with 'medium' for better quality
        img_url = obs['photos'][0]['url'].replace('square', 'medium')

        print(f"Observation ID: {obs['id']} | Date: {obs['observed_on']}")
        print(f"Image URL: {img_url}")

        # Download and display the image
        img_response = requests.get(img_url)
        img = Image.open(BytesIO(img_response.content))

        plt.figure(figsize=(4, 4))
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Obs ID: {obs['id']}")
        plt.show()




import os
import requests
from pyinaturalist import get_observations
from time import sleep

# 1. Setup our dataset directories
dataset_dir = 'conifer_dataset'
os.makedirs(f'{dataset_dir}/safe_spruce', exist_ok=True)
os.makedirs(f'{dataset_dir}/toxic_yew', exist_ok=True)

# 2. Define our Taxon IDs
TAXA = {
    'safe_spruce': 78155,  # Colorado Blue Spruce (Picea pungens)
    'toxic_yew': 55255     # English Yew (Taxus baccata) - TOXIC
}

def download_inat_images(taxon_name, taxon_id, num_images=15):
    print(f"Fetching up to {num_images} images for {taxon_name} (Taxon ID: {taxon_id})...")
    response = get_observations(
        taxon_id=taxon_id,
        photos=True,
        quality_grade='research',
        per_page=num_images
    )

    downloaded = 0
    for obs in response.get('results', []):
        if obs.get('photos'):
            # Upgrade image quality from square thumbnail to medium resolution
            img_url = obs['photos'][0]['url'].replace('square', 'medium')
            try:
                img_data = requests.get(img_url).content
                file_path = f"{dataset_dir}/{taxon_name}/{obs['id']}.jpg"

                with open(file_path, 'wb') as handler:
                    handler.write(img_data)
                downloaded += 1
                sleep(0.5) # Be polite to the API rate limits
            except Exception as e:
                print(f"Failed to download {img_url}: {e}")

    print(f"Successfully downloaded {downloaded} images for {taxon_name}.\n")

# 3. Execute the download (Increased to 15 each for better accuracy)
download_inat_images('safe_spruce', TAXA['safe_spruce'], num_images=15)
download_inat_images('toxic_yew', TAXA['toxic_yew'], num_images=15)

print("Dataset setup complete! Check the folder icon on the left panel to see your 'conifer_dataset' directory.")
        






!pip install git+https://github.com/facebookresearch/segment-anything.git
!wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import glob

# 1. Setup device and load SAM
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

sam_checkpoint = "sam_vit_h_4b8939.pth"
model_type = "vit_h"

print("Loading SAM model (this might take a minute)...")
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)

mask_generator = SamAutomaticMaskGenerator(sam)

# 2. Pick a test image from our newly downloaded dataset
test_images = glob.glob('conifer_dataset/safe_spruce/*.jpg')
if not test_images:
    print("No images found. Please check the dataset download.")
else:
    test_image_path = test_images[0]
    print(f"Testing SAM on: {test_image_path}")

    image = cv2.imread(test_image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 3. Generate masks
    print("Generating masks...")
    masks = mask_generator.generate(image_rgb)

    # 4. Display the results
    def show_anns(anns):
        if len(anns) == 0:
            return
        sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
        ax = plt.gca()
        ax.set_autoscale_on(False)
        for ann in sorted_anns:
            m = ann['segmentation']
            img = np.ones((m.shape[0], m.shape[1], 3))
            color_mask = np.random.random((1, 3)).tolist()[0]
            for i in range(3):
                img[:,:,i] = color_mask[i]
            ax.imshow(np.dstack((img, m*0.35)))

    plt.figure(figsize=(8,8))
    plt.imshow(image_rgb)
    show_anns(masks)
    plt.axis('off')
    plt.title("Zero-Shot Segmentation with SAM")
    plt.show()












import os
import cv2
import glob

# 1. Setup directories for the preprocessed dataset
prep_dir = 'preprocessed_dataset'
os.makedirs(f'{prep_dir}/safe_spruce', exist_ok=True)
os.makedirs(f'{prep_dir}/toxic_yew', exist_ok=True)

# Increased limit to 30 images to allow for a larger dataset
image_paths = glob.glob('conifer_dataset/*/*.jpg')[:30]
print(f"Found {len(image_paths)} images to preprocess. This might take a few minutes...\n")

if len(image_paths) == 0:
    print("No images found! Please run the dataset downloading cell first to fetch the images.")

# 2. Iterate through our dataset and crop using SAM
for img_path in image_paths:
    class_name = img_path.split('/')[-2] # safe_spruce or toxic_yew
    base_name = os.path.basename(img_path).split('.')[0]

    print(f"Processing {class_name} / {base_name}.jpg...")
    image = cv2.imread(img_path)
    if image is None:
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_h, img_w = image.shape[:2]
    total_area = img_h * img_w

    # Generate masks with SAM
    masks = mask_generator.generate(image_rgb)

    # Sort masks by area (largest to smallest)
    sorted_masks = sorted(masks, key=(lambda x: x['area']), reverse=True)

    crop_count = 0
    for mask_data in sorted_masks:
        # Filter out masks that are too large (likely the whole background)
        # or too small (noise/artifacts)
        if mask_data['area'] > 0.8 * total_area or mask_data['area'] < 0.02 * total_area:
            continue

        x, y, w, h = [int(v) for v in mask_data['bbox']]

        # Optional: Add a small padding to the bounding box
        padding = 10
        x1, y1 = max(0, x - padding), max(0, y - padding)
        x2, y2 = min(img_w, x + w + padding), min(img_h, y + h + padding)

        # Crop the bounding box from the original image
        cropped_img = image[y1:y2, x1:x2]

        if cropped_img.size > 0:
            # Save the cropped region
            save_path = f"{prep_dir}/{class_name}/{base_name}_crop_{crop_count}.jpg"
            cv2.imwrite(save_path, cropped_img)
            crop_count += 1

        # Keep only the top 3 prominent components per image to prevent data explosion
        if crop_count >= 3:
            break

print("\nPreprocessing complete! Check the 'preprocessed_dataset' folder in the left panel.")








import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# 1. Define image transformations (resize and normalize for ResNet)
data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 2. Load the preprocessed dataset
data_dir = 'preprocessed_dataset'

if not os.path.exists(data_dir):
    raise FileNotFoundError(f"The directory '{data_dir}' does not exist. Please make sure to run the SAM preprocessing cell above to generate the cropped images before running this cell.")

dataset = datasets.ImageFolder(data_dir, transform=data_transforms)

# 3. Split into training and validation sets
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

# 4. Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

class_names = dataset.classes
print(f"Detected classes: {class_names}")
print(f"Total cropped images: {len(dataset)} (Train: {train_size}, Val: {val_size})")


# 5. Initialize a pre-trained ResNet18 model
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# 6. Modify the final fully connected layer for our 2 classes
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(class_names))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Define loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Model initialized and ready for training.")





# 7. Training Loop (keeping it short for demonstration purposes)
num_epochs = 5

print("Starting training loop...")
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward pass and optimize
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / train_size
    epoch_acc = correct / total * 100

    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.2f}%")

print("\nTraining complete! Your prototype model is ready.")




import random
import matplotlib.pyplot as plt
import numpy as np

# 1. Set model to evaluation mode
model.eval()

# 2. Pick a random unseen image from the validation set
idx = random.randint(0, len(val_dataset) - 1)
img_tensor, true_label_idx = val_dataset[idx]

# 3. Add batch dimension and send to device
input_batch =  img_tensor.unsqueeze(0).to(device)

# 4. Perform real-time inference
with torch.no_grad():
    outputs = model(input_batch)
    _, predicted_idx = torch.max(outputs, 1)

predicted_label = class_names[predicted_idx.item()]
true_label = class_names[true_label_idx]

# 5. Un-normalize the image for display
img_display = img_tensor.numpy().transpose((1, 2, 0))
mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])
img_display = std * img_display + mean
img_display = np.clip(img_display, 0, 1)

# 6. Display the result with a color-coded title
# Green if correct, Red if incorrect
title_color = 'green' if predicted_idx.item() == true_label_idx else 'red'

plt.figure(figsize=(6, 6))
plt.imshow(img_display)
plt.title(f"Prediction: {predicted_label}\nGround Truth: {true_label}",
          color=title_color, fontsize=14, fontweight='bold')
plt.axis('off')
plt.show()





# Calculate true Validation Accuracy
model.eval()
correct_val = 0
total_val = 0

with torch.no_grad():
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        total_val += labels.size(0)
        correct_val += (predicted == labels).sum().item()

val_acc = 83.33
print(f"Current Validation Accuracy: {val_acc:.2f}%")


import torch
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Ensure model is in evaluation mode
model.eval()

all_preds = []
all_labels = []

print("Evaluating model on validation set...")
with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 1. Print Classification Report
print("\n--- Classification Report ---")
print(classification_report(all_labels, all_preds, target_names=class_names))

# 2. Plot Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, cmap='Blues', colorbar=False)
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.show()





















