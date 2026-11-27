"""FL-IDS · Flower Deployment di Streamlit

Deteksi Malware Android Berbasis Federated Learning Menggunakan Flower:
Evaluasi Ketahanan Strategi Agregasi terhadap Serangan Model Poisoning pada Dataset KronoDroid.

Frengki · NIM 22220019
"""

import json
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import fl_core as F

HERE = Path(__file__).resolve().parent
FLOWER_HUB = "https://flower.ai/apps/frengki/fl-ids/"

st.set_page_config(page_title="FL-IDS · Flower Deployment", page_icon="🛡️", layout="wide")

COLORS = {"acc": "#1d6fd8", "dr": "#138a52", "fa": "#c8323b"}
STRAT_COLORS = {"fedavg": "#1d6fd8", "fedmedian": "#b7791f", "trimmedavg": "#138a52", "krum": "#6b7a8c"}
LABELS = {"acc": "Akurasi", "dr": "Detection rate", "fa": "False alarm"}
STRAT_HELP = {
    "fedavg": "Rata-rata berbobot semua update. Standar dan cepat, tapi satu cabang jahat bisa merusak model global.",
    "fedmedian": "Mengambil nilai tengah tiap bobot, sehingga update ekstrem dari minoritas cabang tidak berpengaruh.",
    "trimmedavg": "Membuang 20% nilai terbesar dan terkecil, lalu merata-rata sisanya. Tahan selama yang jahat tidak lebih dari yang dibuang.",
    "krum": "Memilih satu update yang paling mirip dengan mayoritas cabang. Sangat tahan serangan, tapi hanya memakai data satu cabang per ronde.",
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 3.5rem; max-width: 1200px;}
    .eyebrow {font-size: .8rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: #5a6b7e; margin-bottom: .25rem;}
    .subtitle {color: #5a6b7e; margin-top: -.5rem; max-width: 70ch;}
    div[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner="Memuat dan memproses dataset KronoDroid…")
def get_data():
    return F.load_kronodroid()


@st.cache_data
def get_results():
    return json.loads((HERE / "results_kronodroid.json").read_text(encoding="utf-8"))


def num(n):
    """Format angka ribuan ala Indonesia: 77494 -> 77.494."""
    return f"{n:,}".replace(",", ".")


def pct(x):
    return f"{x * 100:.1f}%".replace(".", ",")


def line_chart(rows_by_series, rounds_total, height=360):
    fig = go.Figure()
    for name, (xs, ys, color, width) in rows_by_series.items():
        fig.add_trace(go.Scatter(
            x=xs, y=[v * 100 for v in ys], name=name, mode="lines+markers",
            line=dict(color=color, width=width), marker=dict(size=6),
            hovertemplate="Ronde %{x}<br>" + name + ": %{y:.1f}%<extra></extra>",
        ))
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="ronde", range=[-0.3, rounds_total + 0.3], dtick=1),
        yaxis=dict(title="%", range=[-3, 103]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------- header
st.markdown('<p class="eyebrow">Tugas Keamanan Informasi · Frengki · NIM 22220019</p>', unsafe_allow_html=True)
st.title("Deteksi Malware Android Berbasis Federated Learning Menggunakan Flower")
st.markdown(
    '<p class="subtitle">Evaluasi ketahanan strategi agregasi terhadap serangan model poisoning pada dataset KronoDroid. '
    "Aplikasi ini menjalankan federated learning Flower secara langsung di server Streamlit.</p>",
    unsafe_allow_html=True,
)
st.markdown(f"Kode aplikasi Flower: [{FLOWER_HUB.replace('https://', '')}]({FLOWER_HUB})")

data = get_data()
res = get_results()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Pengaturan training")
    strategy = st.selectbox(
        "Strategi agregasi di server", list(F.STRATEGIES), format_func=F.STRATEGIES.get,
        help="Cara server Flower menggabungkan bobot model dari semua cabang.",
    )
    st.caption(STRAT_HELP[strategy])
    malicious = st.radio(
        "Cabang jahat (model poisoning)", [0, 1, 2], horizontal=True,
        format_func=lambda m: "Tidak ada" if m == 0 else f"{m} cabang",
        help="Cabang jahat mengirim update yang dibalik arahnya dan diperbesar 10×.",
    )
    rounds = st.slider("Jumlah ronde", 1, 10, 5)
    local_epochs = st.select_slider("Epoch lokal per ronde", [1, 2], value=2)
    run_clicked = st.button("▶ Jalankan federated learning", type="primary", width="stretch")
    st.divider()
    st.caption(
        f"5 cabang · {data['num_features']} fitur · {num(data['n_total'])} aplikasi"
        + "\n\nSetiap klik benar-benar melatih model dengan strategi agregasi Flower."
    )

tab_live, tab_results, tab_about = st.tabs(["Jalankan Flower", "Hasil 12 eksperimen", "Tentang proyek"])

# ---------------------------------------------------------------- tab: live
with tab_live:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Federated learning**")
        st.caption("Lima kelompok perangkat Android (cabang) melatih satu pendeteksi malware bersama. "
                   "Yang dikirim ke server hanya bobot model, bukan data aplikasi.")
    with c2:
        st.markdown("**Kenapa untuk keamanan?**")
        st.caption("Data aplikasi dan perilaku perangkat bersifat pribadi. Dengan Flower, data itu tetap di cabang, "
                   "tetapi semua cabang mendapat model yang belajar dari seluruh data.")
    with c3:
        st.markdown("**Ancamannya**")
        st.caption("Server tidak bisa memeriksa data cabang. Cabang yang disusupi bisa mengirim update beracun "
                   "(model poisoning). Uji strategi mana yang tahan.")

    st.subheader("Cabang dalam jaringan federasi")
    branch_df = pd.DataFrame([
        {
            "Cabang": f"Cabang {i + 1}",
            "Status": "JAHAT" if i < malicious else "Jujur",
            "Jumlah aplikasi": c["n"],
            "Malware": c["malware"],
            "% malware": round(c["malware"] / c["n"] * 100, 1),
        }
        for i, c in enumerate(data["clients"])
    ])
    st.dataframe(
        branch_df, hide_index=True, width="stretch",
        column_config={"% malware": st.column_config.ProgressColumn("% malware", min_value=0, max_value=100, format="%.1f%%")},
    )

    st.subheader(f"Training: {F.STRATEGIES[strategy]}, " + ("tanpa serangan" if malicious == 0 else f"{malicious} cabang jahat"))
    m_round, m_acc, m_dr, m_fa = [col.empty() for col in st.columns(4)]
    status_box = st.empty()
    chart_box = st.empty()
    log_box = st.empty()

    params = (strategy, malicious, rounds, local_epochs)
    last = st.session_state.get("last_run")

    def show(history, params_shown, running):
        r_now, met = history[-1]
        base = history[0][1]
        m_round.metric("Ronde", f"{r_now}/{params_shown[2]}")
        prev = history[-2][1] if len(history) > 1 else None
        m_acc.metric("Akurasi", pct(met["acc"]), None if prev is None else f"{(met['acc'] - prev['acc']) * 100:+.1f} poin")
        m_dr.metric("Detection rate", pct(met["dr"]), help="Malware yang tertangkap")
        m_fa.metric("False alarm", pct(met["fa"]), help="Aplikasi normal yang dianggap malware")
        xs = [h[0] for h in history]
        chart_box.plotly_chart(
            line_chart({LABELS[k]: (xs, [h[1][k] for h in history], COLORS[k], 3) for k in ("acc", "dr", "fa")}, params_shown[2]),
            width="stretch", key=f"live-{len(history)}-{running}",
        )
        lines = [f"$ flwr run @frengki/fl-ids --run-config \"strategy='{params_shown[0]}' malicious-clients={params_shown[1]} num-server-rounds={params_shown[2]}\""]
        if params_shown[1]:
            lines.append(f"WARN : Cabang {' & '.join(str(i + 1) for i in range(params_shown[1]))} mengirim update beracun (boost 10×)")
        for r, mm in history:
            lines.append(f"[Ronde {r:>2}] global  loss={mm['loss']:.4f}  akurasi={mm['acc']:.4f}  detection_rate={mm['dr']:.4f}  false_alarm={mm['fa']:.4f}")
        log_box.code("\n".join(lines), language="text")
        if running:
            status_box.info(f"Training berjalan… ronde {r_now} dari {params_shown[2]} selesai.")
        else:
            if met["acc"] >= 0.85:
                status_box.success(f"Model global terlindungi: akurasi {pct(met['acc'])}, detection rate {pct(met['dr'])}.")
            elif met["acc"] >= 0.6:
                status_box.warning(f"Model global terganggu: akurasi {pct(met['acc'])}.")
            else:
                msg = f"Model global rusak: akurasi {pct(met['acc'])}."
                if met["dr"] < 0.1:
                    msg += " Model menganggap semua aplikasi normal, sehingga malware lolos tanpa terdeteksi."
                status_box.error(msg)

    if run_clicked:
        history = []
        t0 = time.time()
        for rnd, met, _ in F.run_federated(data, strategy, malicious, rounds, local_epochs):
            history.append((rnd, met))
            show(history, params, running=True)
        st.session_state["last_run"] = {"params": params, "history": history, "secs": time.time() - t0}
        show(history, params, running=False)
        st.caption(f"Selesai dalam {time.time() - t0:.1f} detik di server Streamlit.")
    elif last is not None:
        show(last["history"], last["params"], running=False)
        if last["params"] != params:
            st.caption("Menampilkan hasil training terakhir. Pengaturan di samping sudah berubah: klik **Jalankan federated learning** untuk melatih ulang.")
    else:
        status_box.info("Atur strategi dan jumlah cabang jahat di panel samping, lalu klik **▶ Jalankan federated learning**.")

# ---------------------------------------------------------------- tab: results
with tab_results:
    M = res["meta"]
    st.markdown(
        f"Hasil resmi dari 12 kali menjalankan aplikasi Flower `@frengki/fl-ids` v{M['version']} dengan "
        f"`flwr run` (Flower {M['flwr']}, simulasi 5 SuperNode, 10 ronde). Sel berisi akurasi ronde 10, "
        "lalu detection rate / false alarm."
    )
    names = F.STRATEGIES
    table = []
    for k, n in names.items():
        row = {"Strategi": n}
        for m, label in [(0, "Tanpa serangan"), (1, "1 cabang jahat"), (2, "2 cabang jahat")]:
            r = res["runs"][f"{k}_m{m}"][10]
            row[label] = f"{pct(r['acc'])}  ({pct(r['dr'])} / {pct(r['fa'])})"
        table.append(row)
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    c = M["central"]
    st.caption(f"Pembanding tanpa federated learning (model sama, dilatih terpusat): akurasi {pct(c['acc'])}, "
               f"detection rate {pct(c['dr'])}, false alarm {pct(c['fa'])}.")

    st.subheader("Bandingkan akurasi semua strategi")
    m_sel = st.radio("Skenario serangan", [0, 1, 2], horizontal=True, key="res_m",
                     format_func=lambda m: "Tanpa serangan" if m == 0 else f"{m} cabang jahat")
    series = {}
    for k, n in names.items():
        rows = res["runs"][f"{k}_m{m_sel}"]
        series[n] = ([r["r"] for r in rows], [r["acc"] for r in rows], STRAT_COLORS[k], 3)
    st.plotly_chart(line_chart(series, 10), width="stretch", key=f"cmp-{m_sel}")

    st.subheader("Kesimpulan")
    for i, t in enumerate(res["conclusions"], 1):
        st.markdown(f"{i}. {t}")

# ---------------------------------------------------------------- tab: about
with tab_about:
    st.subheader("Dataset: KronoDroid")
    st.markdown(
        f"KronoDroid (perangkat asli, 2021) berisi **{num(data['n_total'])} aplikasi Android** "
        f"({num(data['n_malware'])} malware, {num(data['n_benign'])} normal). Fitur yang dipakai: "
        f"**{data['num_features']}**, yaitu jumlah pemanggilan system call, izin aplikasi, dan metadata APK."
    )
    st.markdown("Kolom yang dibuang karena membocorkan label atau hanya identitas: " + ", ".join(f"`{c}`" for c in data["dropped"]))
    st.markdown(
        "Pra-pemrosesan: `log1p` lalu standardisasi. 15% data menjadi data uji global; sisanya dibagi ke "
        "5 cabang secara non-IID (Dirichlet α = 1), sehingga proporsi malware tiap cabang sangat berbeda."
    )
    st.subheader("Metode")
    st.markdown(
        "- **Model:** MLP 297 → 128 → 64 → 2, optimizer Adam (lr 0,001).\n"
        "- **Strategi agregasi:** `FedAvg`, `FedMedian`, `FedTrimmedAvg` (β = 0,2), dan `Krum` dari `flwr.server.strategy`.\n"
        "- **Serangan:** cabang jahat mengirim `w_global − 10 × (w_lokal − w_global)`.\n"
        "- **Metrik:** akurasi, detection rate (malware tertangkap), false alarm (aplikasi normal dianggap malware)."
    )
    st.subheader("Menjalankan aplikasi Flower-nya")
    st.code(
        "pip install \"flwr[simulation]>=1.27\" torch pandas pyarrow scikit-learn\n"
        "flwr new @frengki/fl-ids && cd fl-ids\n"
        "python prepare_data.py --kronodroid kronodroid-2021-real-v1.parquet --clients 5\n"
        "flwr run . --run-config \"strategy='krum' malicious-clients=1\" --stream",
        language="bash",
    )
    st.caption("Di Streamlit, ronde federated learning dijalankan dalam satu proses dengan strategi Flower yang sama "
               "(tanpa Ray), agar bisa berjalan di Streamlit Community Cloud. Dataset KronoDroid: Guerra-Manzanares dkk., 2021.")

st.divider()
st.caption("Frengki · NIM 22220019 · FL-IDS dengan Flower")
