import os
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Rescaling

# 1. تحديد المسارات وأبعاد الصور
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/validation"
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32

# 2. قراءة البيانات بالأسلوب الحديث والمستقر (بديل ImageDataGenerator)
train_generator = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode='binary'  # يقوم بتصنيف المجلدات تلقائياً إلى 0 و 1
)

validation_generator = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode='binary'
)

# 3. بناء هيكل الشبكة العصبية التلافيفية (CNN)
model = Sequential([
    # الحل الجذري لمعالجة الصور: طبقة تقوم بقسمة البكسلات على 255 داخل النموذج نفسه
    Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    
    # الطبقات التلافيفية
    Conv2D(32, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    
    # تحويل البيانات إلى مصفوفة أحادية
    Flatten(),
    
    # الطبقات العصبية الكثيفة
    Dense(128, activation='relu'),
    Dropout(0.5), 
    Dense(1, activation='sigmoid') # مخرج واحد لتصنيف ثنائي
])

# 4. تجميع النموذج
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# عرض هيكل الشبكة
model.summary()

# 5. تدريب النموذج
EPOCHS = 10
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator
)

# 6. حفظ النموذج
model.save("face_mask_detector_model.h5")
print("تم التدريب وحفظ النموذج بنجاح وبدون أي أخطاء تذكر!")