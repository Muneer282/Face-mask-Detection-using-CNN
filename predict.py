import os
import numpy as np
import tensorflow as tf
from keras.preprocessing import image

# 1. تحديد مسار النموذج والصورة المراد اختبارها
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_mask_detector_model.h5")

# ضع هنا اسم أي صورة تريد اختبارها (تأكد من وجودها في نفس المجلد)
IMAGE_NAME = "image-for-test/test_person.jpg" 
IMAGE_PATH = os.path.join(BASE_DIR, IMAGE_NAME)

# 2. تحميل النموذج المدرب
if not os.path.exists(MODEL_PATH):
    print(f"خطأ: لم يتم العثور على ملف النموذج في: {MODEL_PATH}")
    exit()

print("جاري تحميل نموذج تمييز الكمامات...")
model = tf.keras.models.load_model(MODEL_PATH)

# 3. دالة معالجة واختبار الصورة
def predict_mask(img_path):
    if not os.path.exists(img_path):
        print(f"خطأ: لا توجد صورة بهذا الاسم: {img_path}")
        return

    # أ) قراءة الصورة وتعديل حجمها لتطابق حجم تدريب الشبكة (150x150)
    img = image.load_img(img_path, target_size=(150, 150))
    
    # ب) تحويل الصورة إلى مصفوفة أرقام (Numpy Array)
    img_array = image.img_to_array(img)
    
    # ج) إضافة بعد إضافي (Batch Dimension) لأن النموذج يتوقع مصفوفة رباعية الأبعاد
    # تصبح الأبعاد: (1, 150, 150, 3) بدلاً من (150, 150, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # د) إرسال الصورة للنموذج ليتوقع النتيجة
    predictions = model.predict(img_array)
    
    # القيمة المستخرجة ستكون بين 0 و 1 بفضل دالة (Sigmoid) في الطبقة الأخيرة
    score = predictions[0][0]
    
    # هـ) طباعة النتيجة بناءً على الترتيب الأبجدي للمجلدات أثناء التدريب
    # إذا كانت القيمة قريبة من 0 تعني الكلاس الأول (with_mask)
    # وإذا كانت قريبة من 1 تعني الكلاس الثاني (without_mask)
    if score < 0.5:
        print(f"Result: Wearing a Mask ✅ (Confidence: {((1 - score) * 100):.2f}%)")
    else:
        print(f"Result: Not Wearing a Mask ❌ (Confidence: {(score * 100):.2f}%)")

# 4. تشغيل الدالة للاختبار
predict_mask(IMAGE_PATH)