import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ===== GPU CHECK =====
print("GPUs available:", tf.config.list_physical_devices('GPU'))

# ===== PATHS =====
DATASET_PATH = "/mnt/d/coding/PRODIGY_ML_05/food-101/food-101/images"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 101

# ===== CALORIE LOOKUP =====
calorie_dict = {
    "apple_pie": 237, "baby_back_ribs": 292, "baklava": 428,
    "beef_carpaccio": 165, "beef_tartare": 196, "beet_salad": 44,
    "beignets": 320, "bibimbap": 130, "bread_pudding": 153,
    "breakfast_burrito": 187, "bruschetta": 195, "caesar_salad": 90,
    "cannoli": 300, "caprese_salad": 130, "carrot_cake": 415,
    "ceviche": 90, "cheese_plate": 350, "cheesecake": 321,
    "chicken_curry": 150, "chicken_quesadilla": 220,
    "chicken_wings": 290, "chocolate_cake": 371,
    "chocolate_mousse": 180, "churros": 357, "clam_chowder": 120,
    "club_sandwich": 290, "crab_cakes": 160, "creme_brulee": 230,
    "croque_madame": 320, "cup_cakes": 350, "deviled_eggs": 145,
    "donuts": 452, "dumplings": 185, "edamame": 121,
    "eggs_benedict": 250, "escargots": 130, "falafel": 333,
    "filet_mignon": 271, "fish_and_chips": 290, "foie_gras": 462,
    "french_fries": 312, "french_onion_soup": 90, "french_toast": 229,
    "fried_calamari": 175, "fried_rice": 163, "frozen_yogurt": 127,
    "garlic_bread": 350, "gnocchi": 130, "greek_salad": 95,
    "grilled_cheese_sandwich": 340, "grilled_salmon": 208,
    "guacamole": 150, "gyoza": 180, "hamburger": 295,
    "hot_and_sour_soup": 65, "hot_dog": 290, "huevos_rancheros": 180,
    "hummus": 177, "ice_cream": 207, "lasagna": 135,
    "lobster_bisque": 120, "lobster_roll_sandwich": 280,
    "macaroni_and_cheese": 164, "macarons": 413, "miso_soup": 40,
    "mussels": 86, "nachos": 346, "omelette": 154, "onion_rings": 411,
    "oysters": 69, "pad_thai": 195, "paella": 180, "pancakes": 227,
    "panna_cotta": 220, "peking_duck": 337, "pho": 90, "pizza": 266,
    "pork_chop": 231, "poutine": 260, "prime_rib": 338,
    "pulled_pork_sandwich": 295, "ramen": 180, "ravioli": 220,
    "red_velvet_cake": 371, "risotto": 166, "samosa": 262,
    "sashimi": 127, "scallops": 111, "seaweed_salad": 45,
    "shrimp_and_grits": 200, "spaghetti_bolognese": 180,
    "spaghetti_carbonara": 370, "spring_rolls": 165, "steak": 271,
    "strawberry_shortcake": 290, "sushi": 145, "tacos": 226,
    "takoyaki": 200, "tiramisu": 240, "tuna_tartare": 130,
    "waffles": 291
}

# ===== DATA GENERATORS =====
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

print(f"Training samples: {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")
print(f"Classes: {len(train_generator.class_indices)}")

# ===== BUILD MODEL =====
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ===== CALLBACKS =====
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best_food_model.keras', save_best_only=True, verbose=1)
]

# ===== TRAIN =====
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ===== EVALUATE =====
val_loss, val_acc = model.evaluate(val_generator)
print(f"\nValidation Accuracy: {val_acc * 100:.2f}%")

# ===== PLOT =====
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.legend()
plt.tight_layout()
plt.savefig('training_results.png')
print("Plot saved as training_results.png")

# ===== SAVE MODEL =====
model.save('food_recognition_model.keras')
print("Model saved as food_recognition_model.keras")

# ===== PREDICT FUNCTION =====
def predict_food_and_calories(img_path):
    from tensorflow.keras.preprocessing import image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions[0])
    class_labels = {v: k for k, v in train_generator.class_indices.items()}
    food_name = class_labels[class_idx]
    confidence = predictions[0][class_idx] * 100
    calories = calorie_dict.get(food_name, "Unknown")
    print(f"\nPredicted Food: {food_name}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Estimated Calories (per 100g): {calories} kcal")
    return food_name, calories

print("\nDone! Use predict_food_and_calories('path/to/image.jpg') to test.")