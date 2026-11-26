# Steam Pre-Release Commercial Success Predictor (H-0)

IS411 Data Modelling (UAS Final Project) — Group 04 (Kelas A)  
Universitas Multimedia Nusantara

- **Jeremy Marvel** (00000088987)
- **Yua Pedroza** (00000089118)
- **Jerikho Ruben** (00000091162)
- **Hyun Jung** (00000088991)

## Fitur Utama
- **Simulator Kelayakan H-0:** Prediksi probabilitas Hit & estimasi ulasan positif sebelum rilis menggunakan **Strict H-0 Features** (Zero Data Leakage) + **Optuna-tuned HistGradientBoosting** + **K-Prototypes** market persona matching.
- **Benchmark & Evaluasi Temporal:** Perbandingan model pada rilis 2024–2025 (`LogReg`, `Random Forest`, `HistGB`, `Keras Neural Network`, dan Regresi).
- **Segmentasi Pasar:** Profil 4 klaster K-Prototypes dari dataset Steam 2025 (`89,618` game).

## Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app_steam_h0.py
```
