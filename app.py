from flask import Flask, render_template, request
import tensorflow as tf
import google.generativeai as genai
from PIL import Image
import numpy as np
import io

app = Flask(__name__)

# ==========================================
# 1. SETUP API KEY & GEMINI
# ==========================================
# API Key milikmu
GEMINI_API_KEY = "AIzaSyAq2-KgWsDbsIDw0OFKddaxOm3J-RgXSk0"
genai.configure(api_key=GEMINI_API_KEY)

# ==========================================
# 2. LOAD MODEL (Sekali saja saat start)
# ==========================================
print("Sedang memuat model AI...")
try:
    model = tf.keras.models.load_model('model_makanan.h5')
    with open('labels.txt', 'r') as f:
        class_names = f.read().splitlines()
    print("✅ Model & Label berhasil dimuat!")
except Exception as e:
    print(f"❌ Error memuat model: {e}")
    model = None
    class_names = []

# ==========================================
# 3. FUNGSI-FUNGSI PENDUKUNG
# ==========================================
def predict_image(img):
    if model is None: return "Model Error", 0
    
    # Resize & Preprocess
    img = img.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Prediksi
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    
    label = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    return label, confidence

def ask_gemini(food_name):
    try:
        # Kita pakai 1.5-flash (Versi stabil saat ini)
        model_gemini = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"Ceritakan singkat sejarah, asal daerah, dan filosofi '{food_name}' (maks 1 paragraf). Gunakan bahasa santai,edukatif dan mengalir."
        return model_gemini.generate_content(prompt).text
    except:
        # Fallback kalau flash error
        try:
            model_gemini = genai.GenerativeModel("gemini-pro")
            return model_gemini.generate_content(f"Cerita singkat tentang {food_name}").text
        except Exception as e:
            return f"Maaf, Gemini sedang sibuk. Error: {e}"

# ==========================================
# 4. RUTE WEBSITE (Routes)
# ==========================================
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    story = None
    error = None

    if request.method == 'POST':
        # Cek apakah ada file gambar
        if 'file' not in request.files:
            return render_template('index.html', error="File tidak ditemukan")
        
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error="Belum memilih gambar")

        if file:
            try:
                # Baca gambar dari memori
                image = Image.open(io.BytesIO(file.read()))
                
                # 1. Prediksi TensorFlow
                label, conf = predict_image(image)
                
                # 2. Logika Validasi (Jika keyakinan < 60%)
                if conf < 60:
                    prediction = "Tidak Dikenali / Ragu"
                    confidence = round(conf, 2)
                    story = f"AI ragu ({confidence}%). Sepertinya ini bukan makanan yang saya kenal, atau gambarnya kurang jelas."
                    # Kita tidak panggil Gemini kalau ragu
                else:
                    prediction = label
                    confidence = round(conf, 2)
                    # 3. Panggil Gemini
                    story = ask_gemini(label)

            except Exception as e:
                error = f"Terjadi kesalahan: {e}"

    return render_template('index.html', prediction=prediction, confidence=confidence, story=story, error=error)

if __name__ == '__main__':
    app.run(debug=True)