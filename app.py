import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
import cv2
import uuid

app = Flask(__name__)

# 1. تحميل الموديل
model = load_model("Skin_Model.h5")

# 2. أسماء الفئات
CLASS_NAMES = ["Acne", "Hairloss", "Nail Fungus", "Normal", "Skin Allergy"]

UPLOAD_FOLDER = os.path.join("static", "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# --- فلتر ألوان البشرة المتوازن (Balanced Skin Filter) ---
# تم تعديله ليقبل الأظافر والالتهابات الحمراء والظلال
def is_it_skin(image_path):
    img = cv2.imread(image_path)
    if img is None: return False
    
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # نطاق ألوان أوسع ليشمل (الجلد الفاتح، الداكن، الملتهب، والأظافر المصابة)
    # H: 0-30 تغطي درجات الأحمر والبرتقالي والبيج
    lower_skin = np.array([0, 20, 40], dtype=np.uint8) 
    upper_skin = np.array([30, 255, 255], dtype=np.uint8)
    
    mask = cv2.inRange(img_hsv, lower_skin, upper_skin)
    skin_pixels = cv2.countNonZero(mask)
    total_pixels = img.shape[0] * img.shape[1]
    skin_ratio = skin_pixels / total_pixels
    
    print(f"[DEBUG] Skin Detection Ratio: {skin_ratio:.2f}")
    
    # نسبة سماح 10% (كافية جداً لصور الأظافر أو الصور التي بها خلفية كبيرة)
    return skin_ratio > 0.10

def prepare_image(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = image / 255.0
    return image

@app.route("/")
def welcome():
    return render_template("welcome.html")

@app.route("/home")
def home():
    return render_template("home.html")

@app.route("/upload")
def upload():
    return render_template("upload.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    
    if not allowed_file(file.filename): 
         return jsonify({"error": "Invalid file format. Please use JPG or PNG."}), 400

    filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # -------------------------------------------------------
    # الفلتر الأول: فحص هل الصورة تحتوي على جلد أو أظافر؟
    # -------------------------------------------------------
    if not is_it_skin(filepath):
        if os.path.exists(filepath): os.remove(filepath)
        return jsonify({
            "error": "The system could not detect a skin or nail area. Please upload a clearer close-up photo."
        }), 400

    # -------------------------------------------------------
    # الفلتر الثاني: فحص يقين الموديل
    # -------------------------------------------------------
    image = prepare_image(filepath)
    predictions = model.predict(image)[0]
    top_idx = np.argmax(predictions)
    confidence = float(predictions[top_idx])

    print(f"[LOG] AI Result: {CLASS_NAMES[top_idx]} | Confidence: {confidence*100:.2f}%")

    # الحد الأدنى لليقين (0.60) - مناسب جداً للصور الطبية التي تحتوي على تفاصيل مشتتة
    THRESHOLD = 0.60 
    if confidence < THRESHOLD:
        if os.path.exists(filepath): os.remove(filepath)
        return jsonify({
            "error": "The AI is not confident enough in this diagnosis. Please ensure the image is clear and well-lit."
        }), 400

    # النجاح وإرسال النتائج
    result = {
        "disease": CLASS_NAMES[top_idx],
        "confidence": round(confidence * 100, 2),
        "image_url": f"/static/uploads/{filename}",
        "all_predictions": {
            CLASS_NAMES[i]: round(float(predictions[i]) * 100, 2)
            for i in range(len(CLASS_NAMES))
        }
    }
    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=False, port=5000)        