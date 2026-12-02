import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Steam H-0 Pre-Release Predictor | IS411 Group 04",
    page_icon="🎮",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "uas_models", "steam_h0_bundle.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "uas_assets", "uas_metrics_summary.json")
ASSETS_DIR = os.path.join(BASE_DIR, "uas_assets")


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


st.title("🎮 Steam Pre-Release Commercial Success Predictor (H-0)")
st.caption(
    "IS411 Data Modelling (Final Project UAS) — Group 04 (Jeremy Marvel, Yua Pedroza, Jerikho Ruben, Hyun Jung) | "
    "Strict Zero-Leakage • Temporal Validation (2024–2025) • K-Prototypes + Optuna HistGB"
)

if not os.path.exists(BUNDLE_PATH) or not os.path.exists(METRICS_PATH):
    st.error("Model bundle belum ditemukan. Jalankan notebook `IS411_A_Group04_Steam_PreRelease_UAS.ipynb` terlebih dahulu.")
    st.stop()

bundle = load_bundle()
metrics = load_metrics()
opt_thr = float(bundle["optimal_threshold"])

with st.sidebar:
    st.header("Ringkasan Model Produksi")
    st.metric("Dataset Training (<=2022)", f"{metrics['train_rows']:,} games")
    st.metric("Temporal Test (2024–2025)", f"{metrics['test_rows']:,} games")
    st.metric("Optimal Threshold (t*)", f"{opt_thr*100:.2f}%")
    st.info(
        "Model menggunakan **Strict H-0 Features** (tanpa dlc_count, discount, atau data pasca-rilis). "
        "Track record studio dihitung kronologis."
    )

tab_sim, tab_bench, tab_cluster = st.tabs([
    "🚀 Simulator Kelayakan H-0",
    "📊 Benchmark & Evaluasi Temporal",
    "🧩 Segmentasi Pasar (K-Prototypes)",
])

with tab_sim:
    st.subheader("Simulasi Spesifikasi Game Sebelum Rilis (Day-0)")
    col_l, col_r = st.columns([1.2, 1.0], gap="large")

    with col_l:
        title = st.text_input("Judul Game", value="Chronicles of Aethelgard")
        c1, c2, c3 = st.columns(3)
        price = c1.number_input("Harga Rilis (USD $)", min_value=0.0, max_value=199.99, value=19.99, step=1.0)
        languages_count = c2.number_input("Jumlah Bahasa", min_value=1, max_value=50, value=9, step=1)
        achievements = c3.number_input("Jumlah Achievements", min_value=0, max_value=500, value=40, step=5)

        c4, c5, c6 = st.columns(3)
        primary_gen = c4.selectbox("Genre Utama", options=bundle["top_genres"] + ["Other"], index=0)
        mode_choice = c5.radio("Mode Bermain", ["Singleplayer", "Multiplayer", "Co-op"], index=2, horizontal=True)
        release_month = c6.slider("Bulan Rilis Rencana", 1, 12, 10)

        c7, c8 = st.columns(2)
        dev_prev = c7.number_input("Rilis Sebelumnya (Developer)", min_value=0, max_value=200, value=2)
        pub_prev = c8.number_input("Rilis Sebelumnya (Publisher)", min_value=0, max_value=500, value=4)

        st.caption("Platform & Dukungan Perangkat")
        p1, p2, p3, p4 = st.columns(4)
        win = p1.checkbox("Windows", value=True)
        mac = p2.checkbox("Mac", value=False)
        lin = p3.checkbox("Linux", value=False)
        ctrl = p4.checkbox("Controller Support", value=True)

        st.caption("Fitur Ekosistem Toko Steam")
        cloud = st.checkbox(
            "Steam Cloud Save",
            value=True,
            help="Auto-save progres game ke server Steam (fitur kategori Steam berpengaruh ke-4 di model).",
        )

        selected_tags = st.multiselect(
            "Tag Komunitas Pra-Rilis",
            options=bundle["top_50_tags"],
            default=[t for t in ["Action", "RPG", "Co-op", "Story Rich"] if t in bundle["top_50_tags"]],
        )
        short_desc = st.text_area(
            "Sinopsis Singkat Halaman Toko Steam (English)",
            value="An epic co-operative action RPG where friends unite to explore a ruined kingdom.",
            height=90,
        )

    with col_r:
        feature_names = bundle["feature_names"]
        inp = {fn: 0.0 for fn in feature_names}
        inp["price"] = float(price)
        inp["log_price"] = float(np.log1p(price))
        inp["is_free"] = 1.0 if price == 0 else 0.0
        inp["achievements"] = float(achievements)
        inp["log_achievements"] = float(np.log1p(achievements))
        inp["windows"] = int(win)
        inp["mac"] = int(mac)
        inp["linux"] = int(lin)
        inp["os_count"] = int(win) + int(mac) + int(lin)
        inp["language_count"] = float(languages_count)
        inp["is_multilingual"] = 1.0 if languages_count >= 5 else 0.0
        inp["release_month"] = float(release_month)
        inp["release_dayofweek"] = 4.0
        inp["is_q4_holiday"] = 1.0 if release_month in [10, 11, 12] else 0.0
        inp["dev_prev_games"] = float(dev_prev)
        inp["pub_prev_games"] = float(pub_prev)
        inp["dev_track_record"] = float(np.log1p(dev_prev))
        inp["pub_track_record"] = float(np.log1p(pub_prev))
        inp["name_length"] = float(len(title))
        inp["name_word_count"] = float(len(title.split()))
        inp["has_achievements_cat"] = 1.0 if achievements > 0 else 0.0
        inp["has_cloud_cat"] = 1.0 if cloud else 0.0
        inp["has_controller_cat"] = 1.0 if ctrl else 0.0
        inp["is_singleplayer"] = 1.0 if mode_choice == "Singleplayer" else 0.0
        inp["is_multiplayer"] = 1.0 if mode_choice in ["Multiplayer", "Co-op"] else 0.0
        inp["is_coop"] = 1.0 if mode_choice == "Co-op" else 0.0

        for t in selected_tags:
            safe = "tag_" + t.lower().replace(" ", "_").replace("-", "_").replace("'", "")
            if safe in inp:
                inp[safe] = 1.0

        if short_desc.strip():
            vec = bundle["svd"].transform(bundle["tfidf"].transform([short_desc.lower()]))[0]
            for i in range(20):
                inp[f"nlp_svd_{i}"] = float(vec[i])

        l_tier = "Multilingual_5+" if languages_count >= 5 else ("Bilingual_2-4" if languages_count >= 2 else "Single_Lang")
        p_tier = "Free" if price == 0 else ("Budget_<5" if price < 5 else ("SweetSpot_5-20" if price <= 20 else "Premium_>20"))
        gen_clean = primary_gen if primary_gen in bundle["top_genres"] else "Other"

        num_df = pd.DataFrame([{
            "log_price": inp["log_price"],
            "language_count": np.log1p(languages_count),
            "log_achievements": inp["log_achievements"],
            "os_count": inp["os_count"],
            "dev_track_record": inp["dev_track_record"],
        }])
        num_sc = bundle["scaler_kp"].transform(num_df)[0]
        row_kp = np.array([[num_sc[0], num_sc[1], num_sc[2], num_sc[3], num_sc[4], gen_clean, mode_choice, l_tier, p_tier]], dtype=object)
        cid = int(bundle["kproto"].predict(row_kp, categorical=bundle["cat_pos"])[0])
        persona = bundle["persona_labels"][cid]

        x_tab = np.array([[inp[fn] for fn in feature_names]], dtype=np.float64)
        x_hyb = np.hstack([x_tab, np.eye(4)[[cid]]])

        prob = float(bundle["model_hgb"].predict_proba(x_hyb)[0, 1])
        est_pos = float(np.expm1(max(0.0, bundle["reg_model"].predict(x_hyb)[0])))
        is_hit_pred = prob >= opt_thr

        st.markdown("### Hasil Prediksi & Rekomendasi")
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas Hit", f"{prob*100:.1f}%", delta=f"Threshold t* = {opt_thr*100:.1f}%")
        m2.metric("Estimasi Ulasan Positif", f"{est_pos:,.0f}")

        if is_hit_pred:
            st.success(f"**VERDICT: HIT POTENSIAL** — Profil game melampaui ambang keputusan optimal ({opt_thr*100:.1f}%).")
        else:
            st.warning(f"**VERDICT: RESIKO NICHE / FLOP** — Probabilitas berada di bawah ambang optimal ({opt_thr*100:.1f}%).")

        st.info(f"**Segmen Klaster K-Prototypes:** {persona}")

        recs = []
        if 0 < price < 5:
            recs.append("Harga di bawah $5 cenderung terjebak di segmen micro-indie; pertimbangkan posisi $10–$20 jika skala konten memadai.")
        if languages_count < 5:
            recs.append("Tambahkan lokalisasi minimal ke 5 bahasa utama (EN, ZH, DE, RU, JA/ES) untuk memperluas pasar global.")
        if mode_choice == "Singleplayer":
            recs.append("Jika desain game memungkinkan, fitur Co-op/multiplayer terbukti meningkatkan peluang viralitas komunitas.")
        if not recs:
            recs.append("Konfigurasi pra-rilis sudah berada pada parameter pasar yang kompetitif. Fokus pada kualitas demo & wishlist pra-rilis.")

        for r in recs:
            st.write(f"- {r}")

with tab_bench:
    st.subheader("Evaluasi Temporal Test Set (Rilis 2024–2025, N = 21,855)")
    df_cls = pd.DataFrame(metrics["classification_test"])
    for c in ["Accuracy", "Precision (Hit)", "Recall (Hit)", "F1-Score", "ROC-AUC", "PR-AUC"]:
        df_cls[c] = (df_cls[c] * 100).map("{:.2f}%".format)
    df_cls["Brier"] = df_cls["Brier"].map("{:.4f}".format)
    st.dataframe(df_cls, use_container_width=True, hide_index=True)

    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown("**Ablation Study (Soft Leakage & NLP)**")
        st.dataframe(pd.DataFrame(metrics["ablation"]), use_container_width=True, hide_index=True)
    with c_b:
        st.markdown("**Regresi Skala Ulasan log(1+positive)**")
        st.dataframe(pd.DataFrame(metrics["regression_test"]), use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    if os.path.exists(os.path.join(ASSETS_DIR, "05_model_comparison_roc_pr.png")):
        g1.image(os.path.join(ASSETS_DIR, "05_model_comparison_roc_pr.png"), caption="Kurva ROC & Precision-Recall (2024–2025)")
    if os.path.exists(os.path.join(ASSETS_DIR, "06_threshold_optimization.png")):
        g2.image(os.path.join(ASSETS_DIR, "06_threshold_optimization.png"), caption="Optimasi Decision Threshold (Validation 2023)")

    g3, g4 = st.columns(2)
    if os.path.exists(os.path.join(ASSETS_DIR, "07_regression_actual_vs_pred.png")):
        g3.image(os.path.join(ASSETS_DIR, "07_regression_actual_vs_pred.png"), caption="Regresi Skala Ulasan: Aktual vs Prediksi HistGBR")
    if os.path.exists(os.path.join(ASSETS_DIR, "08_permutation_importance.png")):
        g4.image(os.path.join(ASSETS_DIR, "08_permutation_importance.png"), caption="Permutation Importance Strict H-0")

with tab_cluster:
    st.subheader("Profil 4 Segmen Pasar Steam (K-Prototypes Mixed Clustering)")
    st.dataframe(pd.DataFrame(metrics["cluster_profiles"]), use_container_width=True, hide_index=True)
    c_k1, c_k2 = st.columns(2)
    if os.path.exists(os.path.join(ASSETS_DIR, "03_cluster_profiles.png")):
        c_k1.image(os.path.join(ASSETS_DIR, "03_cluster_profiles.png"), caption="Commercial Hit-Rate per Klaster")
    if os.path.exists(os.path.join(ASSETS_DIR, "02_kprototypes_elbow.png")):
        c_k2.image(os.path.join(ASSETS_DIR, "02_kprototypes_elbow.png"), caption="Elbow Method K-Prototypes")
