# TA-10 KNN Wine Quality Prediction

Tugas Akhir (TA-10) untuk Machine Learning: **Klasifikasi Kualitas Wine menggunakan K-Nearest Neighbors (KNN)**.

## Fitur

✨ **Jupyter Notebook (`wine.ipynb`)**
- Load dataset wine.csv
- Preprocessing & encoding label (bad/good → 0/1)
- Train-test split (70:30)
- StandardScaler normalization
- Elbow Method untuk menentukan K optimal
- KNN model training dengan K=9
- Model evaluation (akurasi, classification report, confusion matrix)
- EDA dengan 5 visualisasi (histogram, boxplot, correlation heatmap, elbow plot, confusion matrix)

🌐 **Flask Web App (`app.py` + `templates/index.html`)**
- Input form untuk 11 fitur wine
- Real-time prediction dengan KNN model
- Confidence score display
- Responsive UI dengan Tailwind-inspired styling
- Galeri gambar PNG (5 analisis visualisasi muncul setelah prediksi)

## Setup & Install

### Lokal (Development)

```bash
# Clone repo
git clone https://github.com/Muhammad-nazriel/TUGAS-11-MECHINE-LEARNING.git
cd TUGAS-11-MECHINE-LEARNING

# Install dependencies
pip install -r requirements.txt

# Run Jupyter Notebook
jupyter notebook wine.ipynb

# Run Flask app
python app.py
```

Akses web app di: `http://127.0.0.1:5000`

### Railway (Production)

1. **Login ke Railway**
   - Buka https://railway.app
   - Klik "Sign in with GitHub"

2. **Create New Project**
   - Pilih "Deploy from GitHub repo"
   - Pilih repo: `Muhammad-nazriel/TUGAS-11-MECHINE-LEARNING`

3. **Configure Environment**
   - Railway akan auto-detect Procfile dan requirements.txt
   - Tidak perlu environment variables khusus (CSV sudah dalam repo)

4. **Deploy**
   - Klik "Deploy"
   - Tunggu ~2-3 menit hingga build selesai
   - Copy URL public dan akses via browser

## File Structure

```
TUGAS-11-MECHINE-LEARNING/
├── app.py                      # Flask main app
├── wine.ipynb                  # Jupyter notebook (model training)
├── wine.csv                    # Dataset
├── requirements.txt            # Python dependencies
├── Procfile                    # Railway/Heroku deployment config
├── runtime.txt                 # Python version (3.10)
├── templates/
│   └── index.html              # Web UI template
├── cm_knn_wine.png             # Confusion Matrix visualization
├── elbow_knn_wine.png          # Elbow Method plot
├── hist_alcohol_wine.png       # Histogram (Alcohol distribution)
├── boxplot_ph_quality.png      # Boxplot (pH vs Quality)
└── corr_heatmap_wine.png       # Correlation Heatmap
```

## Model Details

**Algorithm:** K-Nearest Neighbors (KNN)  
**K Value:** 9 (optimal dari Elbow Method)  
**Features:** 11 wine chemical properties
- fixed acidity
- volatile acidity
- citric acid
- residual sugar
- chlorides
- free sulfur dioxide
- total sulfur dioxide
- density
- pH
- sulphates
- alcohol

**Target:** Wine Quality (0=Bad, 1=Good)  
**Accuracy:** ~74.79% pada test set

## Troubleshooting

**"ModuleNotFoundError: No module named 'sklearn'"**
```bash
pip install scikit-learn
```

**"FileNotFoundError: wine.csv"**
- Pastikan `wine.csv` ada di folder project root

**PNG tidak muncul di web**
- Refresh browser (Ctrl+F5)
- Pastikan Flask running dengan `debug=False` untuk production

## Author

**Muhammad Nazriel Hilman Abdilah** (IF-5B)

---

**Repository:** https://github.com/Muhammad-nazriel/TUGAS-11-MECHINE-LEARNING
