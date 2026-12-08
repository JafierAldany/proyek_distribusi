from pathlib import Path
import streamlit as st
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
import plotly.express as px
import requests
from streamlit_lottie import st_lottie

# ==========================================
# 1. KONFIGURASI HALAMAN & TEMA ORANYE + POPPINS
# ==========================================
st.set_page_config(
    page_title="Dashboard AI & Sistem Pakar — BPS Kota Surabaya",
    layout="wide",
    page_icon="📊"
)

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    html, body, [class*="st-"], .stMarkdown, .stText {
        font-family: 'Poppins', sans-serif !important;
    }

    /* Animasi Hover untuk Selectbox */
    div[data-testid="stSelectbox"] {
        transition: all 0.3s ease-in-out;
        padding: 5px;
        border-radius: 10px;
    }
    div[data-testid="stSelectbox"]:hover {
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0px 8px 15px rgba(230, 81, 0, 0.15);
    }

    /* Animasi Hover untuk Slider */
    div[data-testid="stSlider"] {
        transition: all 0.3s ease-in-out;
        padding: 10px;
        border-radius: 10px;
    }
    div[data-testid="stSlider"]:hover {
        transform: translateY(-2px) scale(1.01);
        box-shadow: 0px 8px 15px rgba(230, 81, 0, 0.15);
    }

    /* Animasi Kartu Metrik */
    div[data-testid="stMetric"] {
        transition: transform 0.3s ease;
        background-color: #fcfcfc;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #F57C00;
    }
    div[data-testid="stMetric"]:hover {
        transform: scale(1.03);
    }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# 2. UTILITAS LOTTIE & KONEKSI HYBRID (CLOUD / LOKAL / CSV)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_lottieurl(url: str):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code != 200:
            return None
        return r.json()
    except Exception:
        return None


def _get_mysql_secrets():
    try:
        if "mysql" in st.secrets:
            return dict(st.secrets["mysql"])
    except Exception:
        pass
    return None


@st.cache_resource
def get_engine():
    # 1. Prioritas utama: Cloud MySQL via Streamlit Secrets
    cfg = _get_mysql_secrets()
    if cfg:
        url = URL.create(
            drivername="mysql+pymysql",
            username=cfg["user"],
            password=cfg.get("password", ""),
            host=cfg["host"],
            port=int(cfg.get("port", 3306)),
            database=cfg["database"],
        )
        connect_args = {"connect_timeout": 5}
        if cfg.get("ssl"):
            connect_args["ssl"] = {"ssl_mode": "REQUIRED"}
        return create_engine(url, pool_pre_ping=True, connect_args=connect_args)

    # 2. Prioritas kedua: MySQL lokal (XAMPP Port 3307) jika sedang dijalankan lokal
    local_engine = create_engine(
        "mysql+pymysql://root:@127.0.0.1:3307/proyek_distribusi",
        pool_pre_ping=True,
        connect_args={"connect_timeout": 2},
    )
    try:
        with local_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return local_engine
    except Exception:
        return None


def _load_table(table_name: str, order_col: str) -> pd.DataFrame:
    # Coba tarik dari database (Cloud MySQL atau Lokal MySQL)
    engine = get_engine()
    if engine is not None:
        try:
            query = f"SELECT * FROM {table_name} ORDER BY {order_col} ASC"
            return pd.read_sql(query, engine)
        except Exception:
            pass

    # Fallback otomatis untuk Streamlit Cloud: baca file dari folder data/ atau root
    candidates = [
        BASE_DIR / "data" / f"{table_name}.parquet",
        BASE_DIR / "data" / f"{table_name}.csv.gz",
        BASE_DIR / "data" / f"{table_name}.csv",
        BASE_DIR / f"{table_name}.parquet",
        BASE_DIR / f"{table_name}.csv.gz",
        BASE_DIR / f"{table_name}.csv",
    ]
    for path in candidates:
        if path.exists():
            if path.suffix == ".parquet":
                return pd.read_parquet(path)
            return pd.read_csv(path)

    st.error(
        f"Sumber data `{table_name}` tidak ditemukan. "
        "Di Streamlit Cloud, server tidak bisa mengakses MySQL lokal (`127.0.0.1:3307`).\n\n"
        "**Solusi cepat:** Ekspor tabel `hasil_deteksi_ai3` dan `hasil_sistem_pakar` ke folder `data/` "
        "di repo GitHub (format `.csv` atau `.csv.gz`), **atau** masukkan kredensial Cloud MySQL di **Streamlit Secrets**."
    )
    st.stop()


@st.cache_data
def load_data_project1():
    df = _load_table("hasil_deteksi_ai3", "tanggal_survei")
    df["tanggal_survei"] = pd.to_datetime(df["tanggal_survei"])
    df = df.sort_values("tanggal_survei", ascending=True)
    df["Tahun"] = df["tanggal_survei"].dt.year
    return df


@st.cache_data
def load_data_project2():
    df = _load_table("hasil_sistem_pakar", "bulan_tahun")
    df["tanggal"] = pd.to_datetime(df["bulan_tahun"])
    df = df.sort_values("tanggal", ascending=True)
    df["Tahun"] = df["tanggal"].dt.year
    df["Status_Neraca"] = df["neraca_perdagangan"].apply(lambda x: "Surplus" if x >= 0 else "Defisit")
    return df


# Mesin Inferensi Real-Time untuk Simulator Kebijakan
def simulasi_pakar(kurs, ekspor, impor, tpk, libur):
    neraca = ekspor - impor
    if tpk < 35:
        return (
            "Kontraksi / Shock Pariwisata",
            "Tinggi",
            0.90,
            "Aktivasi stimulus sektor pariwisata, relaksasi pajak/retribusi perhotelan, serta pendampingan UMKM terdampak penurunan kunjungan."
        )
    elif kurs > 15500 and neraca < 0:
        return (
            "Imported Inflation (Kritis)",
            "Sangat Tinggi",
            0.90,
            "Lakukan operasi pasar dan pengawasan ketat pada komoditas rentan impor (daging sapi, bawang putih, kedelai, minyak goreng) serta koordinasi stabilisasi pasokan."
        )
    elif libur == 1 and tpk > 65:
        return (
            "Demand-Pull Inflation",
            "Tinggi",
            0.85,
            "Tingkatkan inspeksi ketersediaan bahan pokok di rantai hotel, restoran, dan kafe (Horeka), serta awasi kelancaran distribusi dan tarif angkutan selama musim libur."
        )
    elif kurs > 15500 or neraca < 0:
        pemicu = "pelemahan kurs Rupiah (> Rp15.500)" if kurs > 15500 else "defisit neraca perdagangan"
        return (
            "Waspada Imported Inflation",
            "Sedang",
            0.65,
            f"Pantau berkala harga barang berbasis impor akibat {pemicu}; siapkan langkah antisipasi stok bersama dinas perdagangan terkait."
        )
    else:
        return (
            "Stabilitas Makro",
            "Rendah",
            0.80,
            "Tekanan makroekonomi terkendali. Lanjutkan pemantauan survei harga harian rutin; jika terjadi gejolak lokal, fokus pada faktor cuaca atau pasokan daerah."
        )


# ==========================================
# 3. HEADER UTAMA
# ==========================================
lottie_ai = load_lottieurl("https://lottie.host/8b49e159-4b67-4ab2-9430-cf2f5b6ba765/sLw1p5F32M.json")

col_img, col_txt = st.columns([1, 6])
with col_img:
    if lottie_ai:
        st_lottie(lottie_ai, height=100, key="ai_animation")
with col_txt:
    st.title("📊 Dashboard AI & Sistem Pakar Statistik Distribusi")
    st.markdown("**Tim Statistik Distribusi — BPS Kota Surabaya | Deteksi Anomali Harga & Peringatan Dini Makroekonomi**")
st.divider()

# Navigasi 2 Tab Utama
tab1, tab2 = st.tabs([
    "🔍 Project 1: Deteksi Anomali Harga (Autoencoder)",
    "⚖️ Project 2: Sistem Pakar Ekonometrika & Kebijakan"
])


# ==========================================
# TAB 1: PROJECT 1 — DETEKSI ANOMALI HARGA
# ==========================================
with tab1:
    with st.spinner("Memuat hasil deteksi Contextual Autoencoder..."):
        df_p1 = load_data_project1()

    col1, col2, col3 = st.columns([2, 2, 2])
    with col1:
        komoditas_list = sorted(df_p1["nama_komoditas"].unique())
        pilihan_komoditas = st.selectbox("📦 Filter Komoditas:", komoditas_list)

    with col2:
        df_filter_komoditas = df_p1[df_p1["nama_komoditas"] == pilihan_komoditas]
        daftar_tahun = sorted(df_filter_komoditas["Tahun"].unique())
        if len(daftar_tahun) > 1:
            pilihan_tahun = st.slider(
                "📅 Geser Tahun:",
                min_value=int(min(daftar_tahun)),
                max_value=int(max(daftar_tahun)),
                value=int(min(daftar_tahun))
            )
        else:
            pilihan_tahun = int(daftar_tahun[0])
            st.info(f"📅 Tahun tersedia: **{pilihan_tahun}**")

    with col3:
        df_filter_final = df_filter_komoditas[df_filter_komoditas["Tahun"] == pilihan_tahun]
        total_anomali = len(df_filter_final[df_filter_final["status_anomali_ai"] == "Anomali"])
        st.metric(
            label=f"Total Anomali ({pilihan_tahun})",
            value=f"{total_anomali} Kasus",
            delta="Membutuhkan Tinjauan" if total_anomali > 0 else "Aman",
            delta_color="inverse" if total_anomali > 0 else "normal"
        )

    max_harga_y = df_filter_komoditas["harga_catatan_petugas"].max() * 1.1

    fig_p1 = px.scatter(
        df_filter_final,
        x="tanggal_survei",
        y="harga_catatan_petugas",
        color="status_anomali_ai",
        color_discrete_map={"Normal": "#FFCC80", "Anomali": "#E65100"},
        hover_data=["id_transaksi", "nama_pasar", "median_harian_pasar", "deviasi_antar_pasar"],
        range_x=[f"{pilihan_tahun}-01-01", f"{pilihan_tahun}-12-31"],
        range_y=[0, max_harga_y],
        title=f"Pergerakan Harga: {pilihan_komoditas} (Tahun {pilihan_tahun})",
        labels={
            "tanggal_survei": "Tanggal Transaksi",
            "harga_catatan_petugas": "Harga (Rp)",
            "status_anomali_ai": "Status AI",
            "nama_pasar": "Pasar",
            "median_harian_pasar": "Median Harian (Rp)",
            "deviasi_antar_pasar": "Deviasi (%)"
        }
    )

    fig_p1.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=1, color="white")))
    fig_p1.update_layout(
        font=dict(family="Poppins", size=12),
        title_font=dict(family="Poppins", size=16, color="#E65100"),
        transition_duration=500
    )
    st.plotly_chart(fig_p1, use_container_width=True)

    st.subheader(f"🚨 Rincian Transaksi Tak Wajar: {pilihan_komoditas} (Semua Tahun)")
    df_anom_all = df_filter_komoditas[df_filter_komoditas["status_anomali_ai"] == "Anomali"]
    st.dataframe(
        df_anom_all[[
            "id_transaksi", "tanggal_survei", "nama_pasar",
            "harga_catatan_petugas", "median_harian_pasar",
            "deviasi_antar_pasar", "reconstruction_error"
        ]],
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# TAB 2: PROJECT 2 — SISTEM PAKAR EKONOMETRIKA
# ==========================================
with tab2:
    with st.spinner("Memuat data indikator makroekonomi & hasil sistem pakar..."):
        df_p2 = load_data_project2()

    # 1. Ringkasan Metrik Makro (2016–2025)
    m1, m2, m3, m4 = st.columns(4)
    total_bulan = len(df_p2)
    bulan_risiko_tinggi = len(df_p2[df_p2["tingkat_risiko"].isin(["Tinggi", "Sangat Tinggi"])])
    bulan_waspada = len(df_p2[df_p2["tingkat_risiko"] == "Sedang"])
    bulan_stabil = len(df_p2[df_p2["tingkat_risiko"] == "Rendah"])

    m1.metric("Periode Analisis", f"{total_bulan} Bulan", "2016 – 2025")
    m2.metric("Risiko Tinggi / Shock", f"{bulan_risiko_tinggi} Bulan", "Perlu Intervensi", delta_color="inverse")
    m3.metric("Status Waspada", f"{bulan_waspada} Bulan", "Pantauan Berkala", delta_color="off")
    m4.metric("Stabilitas Makro", f"{bulan_stabil} Bulan", "Terkendali")

    st.divider()

    # 2. Visualisasi Tren Historis Makro (Tema Oranye)
    st.subheader("📈 Tren Indikator Perdagangan & Pariwisata (2016–2025)")

    g1, g2 = st.columns(2)
    with g1:
        fig_kurs = px.line(
            df_p2, x="tanggal", y="kurs_rupiah",
            title="Dinamika Kurs Rupiah (Rp/USD)",
            labels={"tanggal": "Periode", "kurs_rupiah": "Kurs (Rp/USD)"},
            color_discrete_sequence=["#E65100"]
        )
        fig_kurs.add_hline(y=15500, line_dash="dash", line_color="#BF360C", annotation_text="Batas Waspada Rp15.500")
        fig_kurs.update_layout(font=dict(family="Poppins", size=12), title_font=dict(color="#E65100"))
        st.plotly_chart(fig_kurs, use_container_width=True)

    with g2:
        fig_neraca = px.bar(
            df_p2, x="tanggal", y="neraca_perdagangan",
            color="Status_Neraca",
            color_discrete_map={"Surplus": "#FFB74D", "Defisit": "#D84315"},
            title="Neraca Perdagangan (Juta USD)",
            labels={"tanggal": "Periode", "neraca_perdagangan": "Neraca (Juta USD)"}
        )
        fig_neraca.update_layout(font=dict(family="Poppins", size=12), title_font=dict(color="#E65100"))
        st.plotly_chart(fig_neraca, use_container_width=True)

    fig_tpk = px.line(
        df_p2, x="tanggal", y="tingkat_penghunian_kamar_persen",
        title="Tingkat Penghunian Kamar (TPK) Hotel (%) & Deteksi Musim Libur / Shock",
        labels={"tanggal": "Periode", "tingkat_penghunian_kamar_persen": "TPK (%)"},
        color_discrete_sequence=["#F57C00"]
    )
    fig_tpk.add_hline(y=65, line_dash="dash", line_color="#E65100", annotation_text="Batas Demand-Pull (65%)")
    fig_tpk.add_hline(y=35, line_dash="dot", line_color="#5D4037", annotation_text="Batas Kontraksi / Shock (35%)")
    fig_tpk.update_layout(font=dict(family="Poppins", size=12), title_font=dict(color="#E65100"))
    st.plotly_chart(fig_tpk, use_container_width=True)

    st.divider()

    # 3. Simulator Kebijakan (What-If Analysis)
    st.subheader("🎛️ Simulator Sistem Pakar (What-If Analysis)")
    st.caption("Ubah parameter makroekonomi di bawah ini untuk melihat hasil inferensi dan rekomendasi kebijakan secara real-time.")

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_kurs = st.slider("Kurs Rupiah (Rp/USD)", min_value=12500, max_value=18000, value=15800, step=100)
        sim_libur = st.selectbox("Status Musim Libur", options=[0, 1], format_func=lambda x: "Ya (Musim Libur)" if x == 1 else "Tidak (Bulan Biasa)")
    with s2:
        sim_ekspor = st.number_input("Nilai Ekspor (Juta USD)", min_value=500.0, max_value=3500.0, value=1800.0, step=50.0)
        sim_impor = st.number_input("Nilai Impor (Juta USD)", min_value=500.0, max_value=3500.0, value=1900.0, step=50.0)
    with s3:
        sim_tpk = st.slider("TPK Hotel (%)", min_value=10.0, max_value=95.0, value=58.0, step=0.5)
        st.metric("Neraca Perdagangan Simulasi", f"{sim_ekspor - sim_impor:,.2f} Juta USD")

    status_sim, risiko_sim, cf_sim, rekom_sim = simulasi_pakar(sim_kurs, sim_ekspor, sim_impor, sim_tpk, sim_libur)

    st.markdown(f"""
        <div style="background-color:#FFF3E0; padding:18px; border-radius:10px; border-left:6px solid #E65100; margin-top:10px;">
            <h4 style="color:#BF360C; margin:0 0 8px 0;">Hasil Inferensi: {status_sim}</h4>
            <p style="margin:4px 0;"><b>Tingkat Risiko:</b> {risiko_sim}  |  <b>Certainty Factor (CF):</b> {int(cf_sim * 100)}%</p>
            <p style="margin:8px 0 0 0;"><b>Rekomendasi Kebijakan:</b> {rekom_sim}</p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # 4. Tabel Riwayat Peringatan Dini & Rekomendasi Kebijakan
    st.subheader("📋 Riwayat Peringatan Dini & Rekomendasi Kebijakan (2016–2025)")
    f1, f2 = st.columns(2)
    with f1:
        pilihan_status = st.multiselect(
            "Filter Status Peringatan:",
            options=sorted(df_p2["status_peringatan"].unique()),
            default=sorted(df_p2["status_peringatan"].unique())
        )
    with f2:
        min_thn_p2 = int(df_p2["Tahun"].min())
        max_thn_p2 = int(df_p2["Tahun"].max())
        if min_thn_p2 < max_thn_p2:
            tahun_p2 = st.slider(
                "Rentang Tahun Makro:",
                min_value=min_thn_p2,
                max_value=max_thn_p2,
                value=(min_thn_p2, max_thn_p2)
            )
        else:
            tahun_p2 = (min_thn_p2, max_thn_p2)
            st.info(f"📅 Tahun tersedia: **{min_thn_p2}**")

    df_p2_filtered = df_p2[
        (df_p2["status_peringatan"].isin(pilihan_status)) &
        (df_p2["Tahun"].between(tahun_p2[0], tahun_p2[1]))
    ]

    st.dataframe(
        df_p2_filtered[[
            "bulan_tahun", "kurs_rupiah", "neraca_perdagangan",
            "tingkat_penghunian_kamar_persen", "status_musim_libur",
            "status_peringatan", "tingkat_risiko", "certainty_factor",
            "rekomendasi_kebijakan"
        ]],
        use_container_width=True,
        hide_index=True
    )
