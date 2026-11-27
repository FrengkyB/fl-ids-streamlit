# FL-IDS · Flower Deployment di Streamlit

**Deteksi Malware Android Berbasis Federated Learning Menggunakan Flower:
Evaluasi Ketahanan Strategi Agregasi terhadap Serangan Model Poisoning pada Dataset KronoDroid**

Frengki · NIM 22220019

Aplikasi Streamlit ini menjalankan federated learning dengan strategi agregasi Flower
(`FedAvg`, `FedMedian`, `FedTrimmedAvg`, `Krum`) secara langsung pada dataset KronoDroid
(77.494 aplikasi Android, 297 fitur), termasuk simulasi cabang jahat (model poisoning).

- Aplikasi Flower di Flower Hub: https://flower.ai/apps/frengki/fl-ids/
- File utama: `streamlit_app.py`, inti federated learning: `fl_core.py`
- Hasil 12 eksperimen `flwr run`: `results_kronodroid.json`

Menjalankan secara lokal:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Dataset: KronoDroid (Guerra-Manzanares dkk., 2021), versi perangkat asli.
