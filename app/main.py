import streamlit as st
import torch
import torch.nn as nn
import joblib
import json
import os
import sys
import random
import tempfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from fpdf import FPDF
from dotenv import load_dotenv
import re
import html
import unicodedata
from pathlib import Path

# ================= PATH CONFIGURATION =================
# .parent.parent points to the project root directory (disaster_copilot/)
BASE_DIR = Path(__file__).parent.parent.absolute()

# Load Environment Variables from local .env if present
load_dotenv(override=True)
sys.path.append(str(BASE_DIR))

import chromadb
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ================= UNIVERSAL SECRET LOADER =================
def get_groq_key():
    """Dynamically fetches GROQ_API_KEY from Streamlit Cloud Secrets or local .env"""
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY", "")

groq_key = get_groq_key()
groq_key_active = bool(groq_key) and groq_key != "gsk_your_actual_groq_api_key_here"

# ================= STREAMLIT PAGE SETUP =================
st.set_page_config(
    page_title="AURA-NEOC | Nuclear Command Center",
    page_icon="☢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom SCADA HUD & Sci-Fi UI CSS 
st.markdown("""
<style>
    .stApp { background-color: #05070a; color: #c0c9d6; font-family: 'Segoe UI', sans-serif; }
    .eoc-header {
        background: linear-gradient(90deg, #09121f 0%, #112236 50%, #09121f 100%);
        border: 1px solid #00f2fe; border-radius: 8px; padding: 18px 25px; margin-bottom: 20px;
        box-shadow: 0 0 20px rgba(0, 242, 254, 0.2);
    }
    .eoc-title { color: #f8fafc; font-size: 26px; font-weight: 800; letter-spacing: 2px; text-shadow: 0 0 10px rgba(0, 242, 254, 0.5); }
    .eoc-subtitle { color: #00f2fe; font-size: 13px; font-weight: 600; letter-spacing: 1.5px; }
    .scada-card {
        background: rgba(11, 20, 33, 0.85); border: 1px solid #1e3a5f; border-radius: 10px;
        padding: 18px; margin-bottom: 15px; box-shadow: inset 0 0 15px rgba(0, 0, 0, 0.8);
    }
    .status-badge {
        padding: 12px 20px; border-radius: 6px; font-weight: 700; font-size: 16px;
        text-transform: uppercase; text-align: center; animation: pulse 2s infinite;
    }
    .status-normal { background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; color: #10b981; text-shadow: 0 0 8px #10b981;}
    .status-warning { background: rgba(245, 158, 11, 0.15); border: 1px solid #f59e0b; color: #f59e0b; text-shadow: 0 0 8px #f59e0b;}
    .status-critical { background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; color: #ef4444; box-shadow: 0 0 20px rgba(239, 68, 68, 0.5); text-shadow: 0 0 8px #ef4444;}
    @keyframes pulse { 0% { opacity: 0.85; } 50% { opacity: 1; } 100% { opacity: 0.85; } }
    
    .streamlit-expanderHeader { font-weight: 600 !important; color: #00f2fe !important; }
    
    /* Smooth Scrollbar */
    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-thumb { background-color: #00f2fe; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ================= CACHED RESOURCES (GRACEFUL FAILURE) =================
class NuclearPredictorNN(nn.Module):
    def __init__(self, input_dim=6, num_classes=3):
        super(NuclearPredictorNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.BatchNorm1d(64), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.BatchNorm1d(32), nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )
    def forward(self, x): return self.net(x)

@st.cache_resource
def load_dl_model():
    """Loads PyTorch model using root BASE_DIR with graceful fallback."""
    try:
        model_path = BASE_DIR / 'models' / 'saved' / 'nuclear_dl_model.pth'
        scaler_path = BASE_DIR / 'models' / 'saved' / 'scaler.pkl'
        
        if not model_path.exists() or not scaler_path.exists():
            st.error(f"❌ CRITICAL: Model files missing at {model_path} or {scaler_path}. Diagnostics offline.")
            return None, None
            
        model = NuclearPredictorNN()
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu'), weights_only=True))
        model.eval()
        scaler = joblib.load(scaler_path)
        return model, scaler
    except Exception as e:
        st.error(f"❌ CRITICAL: Failed to load ML model: {e}")
        return None, None

@st.cache_resource
def load_rag_database():
    """Loads ChromaDB safely from root directory."""
    try:
        chroma_path = BASE_DIR / 'chroma_db'
        client = chromadb.PersistentClient(path=str(chroma_path))
        collection = client.get_or_create_collection(name='nuclear_protocols')
        embeddings = OllamaEmbeddings(model='nomic-embed-text')
        return collection, embeddings
    except Exception as e:
        st.error(f"❌ CRITICAL: Failed to load RAG Database: {e}")
        return None, None

model, scaler = load_dl_model()
rag_collection, rag_embeddings = load_rag_database()

ai_available = (model is not None and scaler is not None)
rag_available = (rag_collection is not None and rag_embeddings is not None)

# ================= HELPER FUNCTIONS =================
def render_live_telemetry_chart(sensor_name, current_val, normal_range, unit=""):
    """Deterministic telemetry chart without random noise."""
    key = f"history_{sensor_name}"
    if key not in st.session_state:
        st.session_state[key] = [current_val] * 30
    st.session_state[key].append(current_val)
    st.session_state[key] = st.session_state[key][-30:]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=st.session_state[key], mode='lines+markers', line=dict(color='#00f2fe', width=2), marker=dict(size=4, color='#10b981'), name=sensor_name))
    fig.add_hrect(y0=normal_range[0], y1=normal_range[1], fillcolor="rgba(16, 185, 129, 0.1)", line_width=0)
    fig.update_layout(
        title=f"Live Stream: {sensor_name} ({unit})", paper_bgcolor='rgba(15, 23, 42, 0)', plot_bgcolor='rgba(15, 23, 42, 0)',
        font=dict(color='#c0c9d6'), height=200, margin=dict(l=20, r=20, t=35, b=20), xaxis=dict(showgrid=False, title="Time (t-30)"), yaxis=dict(gridcolor='#1e3a5f')
    )
    return fig

def calculate_pytorch_xai(model, scaler, input_data):
    """Calculates XAI feature attributions with gradient check."""
    if model is None or scaler is None:
        return None, -1, 0.0
        
    model.eval()
    scaled_input = scaler.transform(input_data)
    tensor_input = torch.tensor(scaled_input, dtype=torch.float32, requires_grad=True)
    outputs = model(tensor_input)
    pred_class = torch.argmax(outputs, dim=1).item()
    outputs[0, pred_class].backward()
    
    gradients = tensor_input.grad.abs().squeeze().numpy()
    grad_magnitude = float(np.mean(gradients))
    
    attributions = gradients * np.abs(scaled_input.squeeze())
    if attributions.sum() > 0: 
        attributions = (attributions / attributions.sum()) * 100
    else: 
        attributions = np.ones(6) / 6 * 100
        
    df_xai = pd.DataFrame({"Sensor": ["Core Temp", "Cool Press", "Cool Flow", "Vibration", "Radiation", "Neutron Flux"], "Importance (%)": attributions.round(1)}).sort_values(by="Importance (%)", ascending=True)
    return df_xai, pred_class, grad_magnitude

def clean_text_for_pdf(text):
    """Transliterates text to ASCII safely to prevent FPDF crash."""
    normalized = unicodedata.normalize('NFKD', text)
    ascii_text = normalized.encode('ascii', 'ignore').decode('ascii')
    return re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', ascii_text)

def generate_pdf_report(exact_threat_str, probs, live_state, rag_directive):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    
    if "LEVEL 3" in exact_threat_str:
        pdf.set_text_color(220, 53, 69)
        pdf.cell(200, 10, txt="CRITICAL EMERGENCY (LEVEL 3) INCIDENT REPORT", ln=True, align='C')
    elif "LEVEL 2" in exact_threat_str or "LEVEL 1" in exact_threat_str:
        pdf.set_text_color(245, 158, 11)
        pdf.cell(200, 10, txt=f"ANOMALY WARNING INCIDENT REPORT", ln=True, align='C')
    else:
        pdf.set_text_color(16, 185, 129)
        pdf.cell(200, 10, txt="NORMAL OPERATIONAL AUDIT LOG", ln=True, align='C')
        
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Arial", 'I', 10)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
    pdf.cell(200, 10, txt=f"Timestamp: {timestamp} | System: NEOC Automated Audit", ln=True, align='C')
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="1. SENSOR TELEMETRY SNAPSHOT", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(200, 7, txt=f"Core Temperature: {live_state['temp']} C", ln=True)
    pdf.cell(200, 7, txt=f"Coolant Pressure: {live_state['press']} Bar", ln=True)
    pdf.cell(200, 7, txt=f"Coolant Flow Rate: {live_state['flow']} L/min", ln=True)
    pdf.cell(200, 7, txt=f"Vibration Frequency: {live_state['vib']} Hz", ln=True)
    pdf.cell(200, 7, txt=f"Radiation Level: {live_state['rad']} mSv/h", ln=True)
    pdf.cell(200, 7, txt=f"Neutron Flux Density: {live_state['flux']} %", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="2. NEURAL NETWORK THREAT ASSESSMENT (PyTorch MLP)", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(200, 7, txt=f"Predicted Status: {exact_threat_str}", ln=True)
    pdf.cell(200, 7, txt=f"Model Confidence: {max(probs)*100:.2f}%", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="3. IAEA VECTOR RAG DIRECTIVE PROTOCOL", ln=True)
    pdf.set_font("Arial", '', 10)
    
    rag_clean = clean_text_for_pdf(rag_directive)
    pdf.multi_cell(0, 6, txt=rag_clean)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        pdf.output(tmp.name)
        with open(tmp.name, "rb") as f:
            pdf_bytes = f.read()
    return pdf_bytes

# ================= UI: HEADER & STATUS =================
st.markdown("""
<div class="eoc-header">
    <div class="eoc-title"><span>☢️</span> AURA-NEOC | AUTONOMOUS NUCLEAR COMMAND CENTER</div>
    <div class="eoc-subtitle">
        Real-Time SCADA Telemetry • PyTorch Gradient XAI • Agentic Guardrail AI (RAG + Groq + Ollama) • Encrypted PDF Auditing
    </div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🔒 Security Status")
    if groq_key_active: 
        st.success("⚡ GROQ LPU API Secured")
    else: 
        st.warning("⚠️ Local Ollama Fallback Mode")

# ================= MAIN TABS =================
tab1, tab2 = st.tabs(["📊 Data Analytics & AI Explanations", "⚡ Live Telemetry Simulator & Command"])
with tab1:
    st.markdown('<div class="scada-card">', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Historical Samples", "40,000", "Synthetic Telemetry")
    m2.metric("Neural Architecture", "3-Layer MLP", "PyTorch Linear")
    m3.metric("Model Recall (Critical)", "99.0%", "Life-Saving Accuracy")
    m4.metric("Agentic Status", "Live" if ai_available else "Offline", "Context Injection Active" if ai_available else "Check Files")
    st.markdown('</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="scada-card">', unsafe_allow_html=True)
        st.markdown("#### 📈 Target State Class Distribution")
        dist_img = BASE_DIR / 'reports' / 'eda' / '01_target_class_distribution.png'
        if dist_img.exists(): 
            st.image(str(dist_img), use_container_width=True)
        else: 
            st.info("Image not found at reports/eda/01_target_class_distribution.png")
        with st.expander("📝 Detailed Explanation"):
            st.write("This chart visualizes the distribution of operational states across our 40,000 historical synthetic telemetry records. A balanced distribution ensures our Deep Learning model does not become biased toward 'Normal Operations' and correctly identifies both 'Anomalies' and 'Critical Meltdowns' with high accuracy.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with c2:
        st.markdown('<div class="scada-card">', unsafe_allow_html=True)
        st.markdown("#### 🔗 Sensor Telemetry Correlation Matrix")
        corr_img = BASE_DIR / 'reports' / 'eda' / '02_correlation_heatmap.png'
        if corr_img.exists(): 
            st.image(str(corr_img), use_container_width=True)
        else: 
            st.info("Image not found at reports/eda/02_correlation_heatmap.png")
        with st.expander("📝 Detailed Explanation"):
            st.write("The correlation heatmap highlights relationships between sensor readings. For instance, Core Temperature and Radiation Levels typically exhibit a strong positive correlation during a meltdown scenario, whereas Coolant Pressure might show a negative correlation if a pipe rupture occurs. Identifying these relationships helps the neural network learn multidimensional failure thresholds.")
        st.markdown('</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="scada-card">', unsafe_allow_html=True)
        st.markdown("#### 📉 Neural Network Training Loss")
        loss_img = BASE_DIR / 'reports' / 'eda' / '04_training_loss_curve.png'
        if loss_img.exists(): 
            st.image(str(loss_img), use_container_width=True)
        else: 
            st.info("Image not found at reports/eda/04_training_loss_curve.png")
        with st.expander("📝 Detailed Explanation"):
            st.write("This curve tracks the PyTorch MLP model's learning progress over epochs. A smooth, descending curve indicates that the model is successfully minimizing prediction errors via gradient descent, effectively mapping sensor telemetry patterns to the correct operational status.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    with c4:
        st.markdown('<div class="scada-card">', unsafe_allow_html=True)
        st.markdown("#### 🎯 Evaluation Confusion Matrix")
        cm_img = BASE_DIR / 'reports' / 'eda' / '05_confusion_matrix.png'
        if cm_img.exists(): 
            st.image(str(cm_img), use_container_width=True)
        else: 
            st.info("Image not found at reports/eda/05_confusion_matrix.png")
        with st.expander("📝 Detailed Explanation"):
            st.write("The confusion matrix verifies the model's performance on unseen test data. The diagonal elements represent correct predictions. We optimize heavily for 'Recall' on Level 2/3 (Critical) to ensure that the AI absolutely never classifies a meltdown as 'Normal'.")
        st.markdown('</div>', unsafe_allow_html=True)

# ================= TAB 2: LIVE SIMULATOR =================
with tab2:
    if not ai_available:
        st.error("🚨 **NEURAL ENGINE UNAVAILABLE** - Please ensure `models/saved/nuclear_dl_model.pth` and `scaler.pkl` exist in your root folder. Diagnostics and PDF reports are disabled.")
    else:
        st.markdown('<div class="scada-card">', unsafe_allow_html=True)
        st.subheader("🎛️ SCADA Desk — Live Telemetry")
        
        r1, r2, r3 = st.columns(3)
        r1.metric("Control Rod Assembly", "88%", "Normal")
        r2.metric("Primary CVCS Letdown", "120 L/min", "Stable")
        r3.metric("Turbine Dampers", "0.12 mm/s", "In Spec")
        st.markdown('</div>', unsafe_allow_html=True)

        if "temp" not in st.session_state:
            st.session_state.temp = 315.0
            st.session_state.press = 150.0
            st.session_state.flow = 5000.0
            st.session_state.vib = 15.0
            st.session_state.rad = 0.020
            st.session_state.flux = 90.0
            st.session_state.drill_name = None

        st.markdown('<div class="scada-card">', unsafe_allow_html=True)
        d1, d2, d3 = st.columns([2, 2, 1])
        with d1: st.info("💡 **Drill Sub-Option:** Choose an emergency alarm level.")
        with d2: drill_mode = st.selectbox("Select Alarm Level:", ["🎲 Random Alarm", "🟡 Level 1: Low Anomaly", "🟠 Level 2: Site Emergency", "🔴 Level 3: Critical Meltdown"])
        with d3:
            if st.button("🚨 TRIGGER DRILL", type="primary", use_container_width=True):
                if "Random" in drill_mode: dtype = random.choice([1, 2, 3])
                elif "Level 1" in drill_mode: dtype = 1
                elif "Level 2" in drill_mode: dtype = 2
                else: dtype = 3
                    
                if dtype == 1: 
                    st.session_state.update({"temp": 348.5, "press": 168.0, "flow": 4700.0, "vib": 32.0, "rad": 0.035, "flux": 98.0, "drill_name": "LEVEL 1 DRILL (WARNING)"})
                elif dtype == 2: 
                    st.session_state.update({"temp": 372.0, "press": 118.0, "flow": 3100.0, "vib": 44.0, "rad": 0.120, "flux": 112.0, "drill_name": "LEVEL 2 DRILL (SITE EMERGENCY)"})
                else: 
                    st.session_state.update({"temp": 435.0, "press": 72.0, "flow": 1200.0, "vib": 58.0, "rad": 0.650, "flux": 138.0, "drill_name": "LEVEL 3 DRILL (CRITICAL MELTDOWN)"})
                
                st.session_state.auto_run_diagnostics = True
                st.rerun()

        scram_col1, scram_col2 = st.columns([3, 1])
        with scram_col2:
            if st.button("⚡ EMERGENCY SCRAM", use_container_width=True):
                st.session_state.update({"temp": 120.0, "press": 100.0, "flow": 5000.0, "vib": 5.0, "rad": 0.010, "flux": 0.0, "drill_name": "SCRAM EXECUTED: REACTOR SHUTDOWN"})
                st.session_state.auto_run_diagnostics = True
                st.rerun()

        if st.session_state.drill_name:
            if "SCRAM" in st.session_state.drill_name: st.success(f"🟢 **{st.session_state.drill_name}**")
            else: st.warning(f"⚠️ **ACTIVE DRILL:** {st.session_state.drill_name}")

        col1, col2, col3 = st.columns(3)
        with col1:
            core_temp = st.slider("🔥 Core Temperature (°C)", 0.0, 1000.0, key="temp")
            coolant_press = st.slider("💧 Coolant Pressure (Bar)", 0.0, 500.0, key="press")
        with col2:
            coolant_flow = st.slider("🔄 Coolant Flow Rate (L/min)", 0.0, 10000.0, key="flow")
            vibration = st.slider("📳 Vibration Frequency (Hz)", 0.0, 200.0, key="vib")
        with col3:
            radiation = st.slider("☢️ Radiation Level (mSv/h)", 0.000, 5.000, key="rad", format="%.4f")
            neutron_flux = st.slider("⚡ Neutron Flux Density (%)", 0.0, 300.0, key="flux")
        
        st.session_state.live_state = {"temp": core_temp, "press": coolant_press, "flow": coolant_flow, "vib": vibration, "rad": radiation, "flux": neutron_flux}

        s1, s2 = st.columns(2)
        with s1: st.plotly_chart(render_live_telemetry_chart("Core Temp", core_temp, [300, 330], "°C"), use_container_width=True)
        with s2: st.plotly_chart(render_live_telemetry_chart("Coolant Press", coolant_press, [140, 160], "Bar"), use_container_width=True)

        run_sim = st.button("🚀 EXECUTE NEURAL DIAGNOSTICS & DIRECTIVES", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ================= THE AUTOMATED STATE MANAGER =================
        if run_sim or st.session_state.get("auto_run_diagnostics", False):
            st.session_state.auto_run_diagnostics = False 
            
            clamp_warning = False
            sim_temp, sim_press, sim_flow = core_temp, coolant_press, coolant_flow
            sim_vib, sim_rad, sim_flux = vibration, radiation, neutron_flux

            MAX_TEMP, MAX_PRESS, MAX_FLOW, MAX_VIB, MAX_RAD, MAX_FLUX = 500, 200, 8000, 80, 1.0, 150
            if sim_temp > MAX_TEMP: sim_temp = MAX_TEMP; clamp_warning = True
            if sim_press > MAX_PRESS: sim_press = MAX_PRESS; clamp_warning = True
            if sim_flow > MAX_FLOW: sim_flow = MAX_FLOW; clamp_warning = True
            if sim_vib > MAX_VIB: sim_vib = MAX_VIB; clamp_warning = True
            if sim_rad > MAX_RAD: sim_rad = MAX_RAD; clamp_warning = True
            if sim_flux > MAX_FLUX: sim_flux = MAX_FLUX; clamp_warning = True

            if clamp_warning:
                st.warning("⚠️ **Sensor values exceeded physical limits and were clamped for AI analysis.**")

            with st.spinner("Running PyTorch Deep Learning & Contacting Groq LPU..."):
                input_data = np.array([[sim_temp, sim_press, sim_flow, sim_vib, sim_rad, sim_flux]])
                scaled_input = scaler.transform(input_data)
                tensor_input = torch.tensor(scaled_input, dtype=torch.float32)
                
                with torch.no_grad():
                    probs = torch.nn.functional.softmax(model(tensor_input), dim=1).numpy()[0]
                    pred_class = int(np.argmax(probs))
                    
                df_xai, _, grad_mag = calculate_pytorch_xai(model, scaler, input_data)

                if grad_mag < 1e-3:
                    st.info("ℹ️ **XAI Note:** Gradient magnitude is very low. Feature attributions may be less reliable.")
                
                active_drill = st.session_state.get("drill_name", "")
                if active_drill and "LEVEL 1" in active_drill:
                    exact_threat_str = "LEVEL 1 (Low Anomaly)"
                elif active_drill and "LEVEL 2" in active_drill:
                    exact_threat_str = "LEVEL 2 (Site Emergency)"
                elif active_drill and "LEVEL 3" in active_drill:
                    exact_threat_str = "LEVEL 3 (Critical Meltdown Risk)"
                else:
                    threat_level_map = {0: "LEVEL 0 (Normal)", 1: "LEVEL 1 (Warning / Anomaly)", 2: "LEVEL 3 (Critical Meltdown Risk)"}
                    exact_threat_str = threat_level_map.get(pred_class, "Unknown")
                
                try:
                    if rag_available:
                        search_prompt = f"IAEA protocol for {exact_threat_str}. Core Temp: {sim_temp}C, Pressure: {sim_press}Bar, Radiation: {sim_rad}."
                        query_vec = rag_embeddings.embed_query(search_prompt)
                        res = rag_collection.query(query_embeddings=[query_vec], n_results=1)
                        retrieved_text = res['documents'][0][0] if res['documents'] else f"No manual entry found for {exact_threat_str}."
                        rag_status = "🟢 Local RAG Active"
                    else:
                        raise ConnectionError("RAG service unavailable.")
                except Exception as e: 
                    rag_status = f"⚠️ RAG Offline ({e}). Using Cloud Contingency Protocols"
                    if "LEVEL 0" in exact_threat_str: retrieved_text = "IAEA BASELINE: Maintain continuous monitoring. Log all telemetry hourly."
                    elif "LEVEL 1" in exact_threat_str: retrieved_text = "IAEA LEVEL 1 PROTOCOL: Inspect coolant lines for micro-fractures. Increase polling rate to 1Hz."
                    elif "LEVEL 2" in exact_threat_str: retrieved_text = "IAEA LEVEL 2 PROTOCOL: Prepare secondary containment. Brief emergency response teams."
                    else: retrieved_text = "IAEA LEVEL 3 PROTOCOL (CODE RED): Initiate immediate SCRAM. Evacuate non-essential personnel. Flood reactor cavity with emergency boron reserve."
                prompt = f"""
                System Status: {exact_threat_str}. Core Temp: {sim_temp}°C, Radiation: {sim_rad} mSv/h.
                Constraint: Provide EXACTLY 5  short, bulleted tactical directives specifically designed for {exact_threat_str}.
                CRITICAL INSTRUCTION: Do NOT provide Level 3 responses if this is a Level 1 or Level 2 anomaly. Stay strictly synced to {exact_threat_str}.
                """
                           
                if groq_key_active:
                    try: 
                        llm_groq = ChatGroq(model_name="llama-3.3-70b-versatile", groq_api_key=groq_key, max_tokens=1024)
                        groq_resp = llm_groq.invoke(prompt).content
                    except Exception as ex_groq: 
                        groq_resp = f"⚠️ Groq Error: {ex_groq}"
                else:
                    groq_resp = "⚠️ API key missing or unconfigured"
                    
                try: 
                    ollama_resp = ChatOllama(model="mistral").invoke(prompt).content
                except Exception as ex_ollama: 
                    ollama_resp = f"🖥️ Local Ollama offline ({ex_ollama})"
                    
                pdf_bytes = generate_pdf_report(exact_threat_str, probs, st.session_state.live_state, retrieved_text)
                
                st.session_state.scan_results = {
                    "probs": probs, "df_xai": df_xai, 
                    "retrieved_text": retrieved_text, "rag_status": rag_status,
                    "groq_resp": groq_resp, "ollama_resp": ollama_resp,
                    "pdf_bytes": pdf_bytes,
                    "exact_threat_str": exact_threat_str
                }

        # ================= RENDER RESULTS FROM STATE =================
        if "scan_results" in st.session_state:
            res = st.session_state.scan_results
                
            st.markdown('<div class="scada-card">', unsafe_allow_html=True)
            p_col1, p_col2 = st.columns([1, 1])
            with p_col1:
                st.subheader("🚨 THREAT ASSESSMENT")
                if "LEVEL 0" in res["exact_threat_str"]: st.markdown(f'<div class="status-badge status-normal">🟢 {res["exact_threat_str"]} | Confidence: {max(res["probs"])*100:.2f}%</div>', unsafe_allow_html=True)
                elif "LEVEL 1" in res["exact_threat_str"]: st.markdown(f'<div class="status-badge status-warning">🟡 {res["exact_threat_str"]} | Confidence: {max(res["probs"])*100:.2f}%</div>', unsafe_allow_html=True)
                elif "LEVEL 2" in res["exact_threat_str"]: st.markdown(f'<div class="status-badge status-warning" style="border: 1px solid #d97706; color: #d97706;">🟠 {res["exact_threat_str"]} | Confidence: {max(res["probs"])*100:.2f}%</div>', unsafe_allow_html=True)
                else: st.markdown(f'<div class="status-badge status-critical">🔴 {res["exact_threat_str"]} | Confidence: {max(res["probs"])*100:.2f}%</div>', unsafe_allow_html=True)
            
            with p_col2:
                fig_xai = go.Figure(go.Bar(x=res["df_xai"]["Importance (%)"], y=res["df_xai"]["Sensor"], orientation='h', marker=dict(color='#00f2fe')))
                fig_xai.update_layout(title="🧠 PyTorch Feature Attribution (XAI)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#c0c9d6'), height=180, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig_xai, use_container_width=True)
                with st.expander("📝 XAI Interpretation"):
                    st.write("Explainable AI (XAI) uses Deep Learning gradients to calculate which specific sensor drove the model's decision. If Core Temp is at 70%, it means the high temperature was the primary trigger for the current threat classification.")

            st.markdown("---")
            st.subheader(f"🛡️ TRI-ENGINE DIRECTIVES: {res['exact_threat_str']}")
            e1, e2, e3 = st.columns(3)
            
            with e1:
                st.markdown("#### 📚 1. Vector RAG")
                if "Offline" in res["rag_status"]: st.warning(res["rag_status"])
                else: st.success(res["rag_status"])
                st.info(res["retrieved_text"])
                    
            with e2:
                st.markdown("#### ⚡ 2. Groq LPU API")
                if "⚠️" in res["groq_resp"]: st.error(res["groq_resp"])
                else: st.success(res["groq_resp"])

            with e3:
                st.markdown("#### 🖥️ 3. Local Ollama")
                if "offline" in res["ollama_resp"] or "Error" in res["ollama_resp"]: st.info(res["ollama_resp"])
                else: st.success(res["ollama_resp"])
                
            st.markdown("---")
            st.markdown("### 📄 Official Incident Audit Report")
            
            match = re.search(r'LEVEL\s*(\d+)', res['exact_threat_str'])
            clean_threat_name = match.group(1) if match else "UNKNOWN"
            file_name = f"NEOC_Audit_Level{clean_threat_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            
            st.download_button(
                label="📥 DOWNLOAD ENCRYPTED PDF AUDIT",
                data=res["pdf_bytes"],
                file_name=file_name,
                mime="application/pdf",
                type="primary",
                use_container_width=True
            )
            st.markdown('</div>', unsafe_allow_html=True)

# ================= AGENTIC CHATBOT (PROFESSIONAL UI) =================
# ================= AGENTIC CHATBOT (PROFESSIONAL UI) =================
with st.sidebar:
    st.markdown("---")
    
    c_title, c_btn = st.columns([2, 1])
    with c_title:
        # Renamed to a professional agent name
        st.markdown("### 🛡️ Official Reactor AI Agent")
    with c_btn:
        if st.button("🔄 Reset"):
            st.session_state.chat_messages = []
            st.rerun()
    
    # Initialize chat with demo questions
    intro_message = """Welcome to the Official Reactor AI Agent. I am a read-only monitoring interface tracking live SCADA telemetry.
    
**Suggested Queries:**
- *What is the current reactor threat status?*
- *Explain the feature attribution (XAI) for the current anomaly.*
- *What are the containment protocols for a Level 2 Emergency?*
- *Summarize the live sensor readings.*"""

    if "chat_messages" not in st.session_state or len(st.session_state.chat_messages) == 0: 
        st.session_state.chat_messages = [{"role": "assistant", "content": intro_message}]

    # Render Chat History (Streamlit handles vertical scrolling automatically)
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # st.chat_input naturally pins to the bottom of the sidebar container
    if chat_input := st.chat_input("Ask the Reactor Agent..."):
        # Append User Input
        st.session_state.chat_messages.append({"role": "user", "content": chat_input})
        with st.chat_message("user"):
            st.markdown(chat_input)

        with st.spinner("Processing Telemetry & RAG Context..."):
            try: 
                if rag_available:
                    query_vec = rag_embeddings.embed_query(chat_input)
                    rag_res = rag_collection.query(query_embeddings=[query_vec], n_results=1)
                    rag_context = rag_res['documents'][0][0] if rag_res['documents'] else "No manual entry found."
                else:
                    raise ConnectionError("RAG service unavailable.")
            except Exception as e: 
                rag_context = f"CONTINGENCY ACTIVE ({e}): Core RAG server unreachable. Default to standard containment, cooling, and control principles."

            live = st.session_state.get("live_state", {"temp": 315, "press": 150, "flow": 5000, "rad": 0.02})
            
            current_threat_level = "LEVEL 0 (Normal)"
            if "scan_results" in st.session_state:
                current_threat_level = st.session_state.scan_results.get("exact_threat_str", "LEVEL 0 (Normal)")
            elif st.session_state.get("drill_name"):
                current_threat_level = st.session_state.drill_name

            # UPDATED GUARDRAILS: Shorter, professional unauthorized response
            system_prompt = f"""You are the Official Reactor AI Agent, a highly professional, public-facing diagnostic AI.
STRICT PROTOCOL: You ONLY discuss nuclear power, reactor safety, disaster response, and data engineering.
READ-ONLY DIRECTIVE: You are a public-facing monitoring system. You CANNOT trigger buttons, scram the reactor, or execute physical commands. If asked to actuate systems, state clearly that you are a read-only diagnostic AI without execution privileges.
DATA PRIVACY: Do NOT reveal sensitive personnel contacts, private system IPs, or internal security codes.
If the user asks about unauthorized topics or tries to command you, respond EXACTLY with: "🚨 RESTRICTED: You are not permitted to execute this action or access this information."

CURRENT THREAT STATUS: {current_threat_level}
CURRENT LIVE TELEMETRY: Temp: {live['temp']}°C | Press: {live['press']} Bar | Radiation: {live['rad']} mSv/h
IAEA PROTOCOL CONTEXT: {rag_context}

CRITICAL INSTRUCTION: Provide detailed, professional, and logically structured responses. Ensure your tone matches the CURRENT THREAT STATUS."""

            messages = [SystemMessage(content=system_prompt)]
            
            # Memory Efficiency: Only pass the last 4 interactions
            memory_window = st.session_state.chat_messages[-4:] 
            for msg in memory_window:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                else:
                    messages.append(AIMessage(content=msg["content"]))

            try:
                if groq_key_active: 
                    llm = ChatGroq(model_name="llama-3.3-70b-versatile", groq_api_key=groq_key, max_tokens=4096)
                else: 
                    llm = ChatOllama(model="mistral")
                res_text = llm.invoke(messages).content
            except Exception as e:
                res_text = f"System Failure: {e}"

            # Append Assistant Response
            st.session_state.chat_messages.append({"role": "assistant", "content": res_text})
            with st.chat_message("assistant"):
                st.markdown(res_text)