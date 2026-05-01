from typing import Dict, List

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from model import crop_profiles, predict_best_crop

st.set_page_config(page_title="AgroAI - Smart Crop Intelligence System", page_icon="🌾", layout="centered")

SUPPORTED_CROPS = [
    "Rice", "Wheat", "Maize", "Chickpea", "Kidneybeans", "Pigeonpeas", "Mothbeans", "Mungbean", "Blackgram",
    "Lentil", "Pomegranate", "Banana", "Mango", "Grapes", "Watermelon", "Muskmelon", "Apple", "Orange",
    "Papaya", "Coconut", "Cotton", "Jute", "Coffee",
]

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
    "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
]

CROP_EMOJI = {
    "rice": "🍚", "wheat": "🌾", "maize": "🌽", "chickpea": "🫘", "kidneybeans": "🫘", "pigeonpeas": "🌱", "mothbeans": "🌿",
    "mungbean": "🌿", "blackgram": "🌱", "lentil": "🫘", "pomegranate": "🍎", "banana": "🍌", "mango": "🥭", "grapes": "🍇",
    "watermelon": "🍉", "muskmelon": "🍈", "apple": "🍎", "orange": "🍊", "papaya": "🍈", "coconut": "🥥", "cotton": "🧵",
    "jute": "🌾", "coffee": "☕",
}


def inject_css() -> None:
    st.markdown(
        """
        <style>
        #MainMenu, header[data-testid="stHeader"], footer {visibility: hidden;}
        html, body, [class*="css"], .stApp, .stMarkdown, p, span, label, div, input, button {
            font-size: 16px !important;
        }
        .stApp {
            background: #0a1f14 !important;
            color: #ffffff !important;
        }
        .main .block-container {
            max-width: 480px;
            padding-top: 1.1rem;
            padding-bottom: 2rem;
        }
        .app-header-title {
            color: #ffffff;
            font-weight: 800;
            font-size: 40px !important;
            line-height: 1.1;
        }
        .app-header-subtitle {
            color: #a8ffb0;
            font-weight: 600;
            font-size: 18px !important;
            margin-top: 4px;
        }
        .divider-line {
            margin: 12px 0 14px 0;
            height: 4px;
            border-radius: 999px;
            background: linear-gradient(90deg, #2ecc71 0%, #16a34a 100%);
        }
        .card {
            background: #132d1e;
            border: 1px solid rgba(46, 204, 113, 0.3);
            border-radius: 20px;
            padding: 16px;
            margin-bottom: 12px;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35);
        }
        .inner-card {
            background: #1a3d2b;
            border: 1px solid rgba(46, 204, 113, 0.3);
            border-radius: 18px;
            padding: 12px;
            margin-bottom: 10px;
        }
        .section-title {
            color: #ffffff;
            font-weight: 800;
            font-size: 24px !important;
            margin-bottom: 10px;
        }
        .field-label {
            color: #a8ffb0;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .value-badge {
            display: inline-block;
            background: #2ecc71;
            color: #ffffff;
            font-weight: 800;
            border-radius: 999px;
            padding: 4px 10px;
            margin-left: 8px;
        }
        .stSelectbox label, .stSlider label {
            color: #a8ffb0 !important;
            font-weight: 700 !important;
        }
        div[data-baseweb="select"] > div {
            background: #1a3d2b !important;
            border: 1px solid rgba(46, 204, 113, 0.3) !important;
            color: #ffffff !important;
        }
        div[data-baseweb="select"] * {
            color: #ffffff !important;
        }
        [data-baseweb="slider"] > div > div {
            background: #0a1f14 !important;
        }
        [data-baseweb="slider"] [role="slider"] {
            background: #2ecc71 !important;
            border: 2px solid #2ecc71 !important;
            box-shadow: 0 0 0 3px rgba(46, 204, 113, 0.25) !important;
        }
        [data-baseweb="slider"] [data-testid="stTickBar"] div {
            background: #2ecc71 !important;
        }
        .stButton > button {
            width: 100%;
            background: #2ecc71 !important;
            color: #ffffff !important;
            font-size: 20px !important;
            font-weight: 800 !important;
            padding: 15px !important;
            border: none !important;
            border-radius: 16px !important;
            transition: transform 0.2s ease, filter 0.2s ease;
        }
        .stButton > button:hover {
            transform: translateY(-1px);
            filter: brightness(1.08);
        }
        div[role="radiogroup"] {
            display: flex;
            gap: 8px;
        }
        div[role="radiogroup"] label {
            background: #1a3d2b !important;
            color: #a8ffb0 !important;
            border-radius: 999px !important;
            border: 1px solid rgba(46, 204, 113, 0.3) !important;
            padding: 8px 12px !important;
            font-weight: 700 !important;
        }
        div[role="radiogroup"] label:has(input:checked) {
            background: #2ecc71 !important;
            color: #ffffff !important;
        }
        .result-crop-name {
            color: #ffffff;
            font-size: 48px !important;
            font-weight: 800;
            text-align: center;
            line-height: 1.05;
            margin-top: 4px;
        }
        .result-emoji {
            text-align: center;
            font-size: 60px !important;
            margin-bottom: 6px;
        }
        .progress-track {
            width: 100%;
            background: #0a1f14;
            border-radius: 999px;
            height: 16px;
            overflow: hidden;
            border: 1px solid rgba(46, 204, 113, 0.3);
        }
        .progress-fill {
            height: 100%;
            background: #2ecc71;
            transition: width 0.9s ease;
        }
        .metric-line {
            color: #a8ffb0;
            font-size: 18px !important;
            font-weight: 700;
            margin-bottom: 6px;
        }
        .metric-value {
            color: #2ecc71;
            font-size: 24px !important;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .mini-info {
            background: #1a3d2b;
            border: 1px solid rgba(46, 204, 113, 0.3);
            border-radius: 14px;
            padding: 10px;
            text-align: center;
            color: #ffffff;
            font-weight: 700;
            min-height: 74px;
        }
        .tag {
            display: inline-block;
            background: #2ecc71;
            color: #ffffff;
            border-radius: 999px;
            padding: 6px 10px;
            font-weight: 700;
            margin: 4px 6px 0 0;
        }
        .recommend-box {
            background: #132d1e;
            color: #a8ffb0;
            border-left: 4px solid #2ecc71;
            border-radius: 12px;
            padding: 12px;
            line-height: 1.5;
        }
        .flash {
            background: rgba(46, 204, 113, 0.2);
            border: 1px solid #2ecc71;
            color: #a8ffb0;
            border-radius: 12px;
            padding: 10px;
            margin-bottom: 10px;
            animation: pulseGlow 1.2s ease;
        }
        @keyframes pulseGlow {
            0% { box-shadow: 0 0 0 rgba(46, 204, 113, 0.0); }
            50% { box-shadow: 0 0 18px rgba(46, 204, 113, 0.35); }
            100% { box-shadow: 0 0 0 rgba(46, 204, 113, 0.0); }
        }
        .footer-note {
            text-align: center;
            color: #2ecc71;
            font-weight: 700;
            margin-top: 14px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def soil_suitability_score(data: dict) -> float:
    ideal = {"N": 70, "P": 55, "K": 55, "ph": 6.8}
    penalties = (
        abs(data["N"] - ideal["N"]) / 140
        + abs(data["P"] - ideal["P"]) / 145
        + abs(data["K"] - ideal["K"]) / 205
        + abs(data["ph"] - ideal["ph"]) / 14.0
    )
    score = max(0.0, min(100.0, 100.0 - penalties * 35.0))
    return score


def render_header() -> None:
    st.markdown(
        """
        <div class="app-header-title">🌾 AgroAI</div>
        <div class="app-header-subtitle">Smart Crop Intelligence System</div>
        <div class="divider-line"></div>
        """,
        unsafe_allow_html=True,
    )


def crop_rulebook() -> Dict[str, Dict[str, object]]:
    # Offline rule base for all supported crops.
    return {
        "rice": {"price": "INR 2200-3000", "profit": "🟢 High", "fertilizer": "NPK 20:10:10 + Zinc", "season": "Kharif", "tips": ["Keep standing water 2-5 cm in vegetative phase.", "Use line transplanting for better tillers.", "Apply urea in split doses at tillering and panicle stages."]},
        "wheat": {"price": "INR 2100-2900", "profit": "🟡 Medium", "fertilizer": "NPK 12:32:16 + Urea", "season": "Rabi", "tips": ["Sow on time to avoid terminal heat.", "Irrigate at crown root initiation stage.", "Use rust-resistant certified seeds."]},
        "maize": {"price": "INR 1800-2600", "profit": "🟢 High", "fertilizer": "NPK 20:20:0 + Urea", "season": "Kharif", "tips": ["Ensure proper drainage during monsoon.", "Top-dress nitrogen before tasseling.", "Control stem borer early with IPM."]},
        "chickpea": {"price": "INR 5000-6800", "profit": "🟢 High", "fertilizer": "DAP + Rhizobium inoculation", "season": "Rabi", "tips": ["Use well-drained loam soil.", "Avoid over-irrigation after flowering.", "Treat seed against wilt before sowing."]},
        "kidneybeans": {"price": "INR 5200-7600", "profit": "🟢 High", "fertilizer": "NPK 12:32:16", "season": "Rabi", "tips": ["Sow at moderate moisture level.", "Avoid waterlogging in root zone.", "Harvest when pods mature uniformly."]},
        "pigeonpeas": {"price": "INR 5800-8000", "profit": "🟢 High", "fertilizer": "DAP + Sulphur", "season": "Kharif", "tips": ["Use wider row spacing.", "Apply micronutrients in deficient fields.", "Monitor pod borers from flowering stage."]},
        "mothbeans": {"price": "INR 4500-6200", "profit": "🟡 Medium", "fertilizer": "Low NPK + Biofertilizer", "season": "Kharif", "tips": ["Suitable for dryland farming.", "Use drought-tolerant varieties.", "Keep field weed-free first 30 days."]},
        "mungbean": {"price": "INR 6000-8200", "profit": "🟢 High", "fertilizer": "DAP + Rhizobium", "season": "Summer/Kharif", "tips": ["Ensure quick drainage after rain.", "Foliar spray at pre-flowering.", "Harvest in 2-3 pickings for quality."]},
        "blackgram": {"price": "INR 6200-8800", "profit": "🟢 High", "fertilizer": "NPK 12:24:12", "season": "Kharif", "tips": ["Use resistant seed varieties.", "Spray neem extract for sucking pests.", "Apply balanced phosphorus early."]},
        "lentil": {"price": "INR 5800-7600", "profit": "🟡 Medium", "fertilizer": "DAP + Potash", "season": "Rabi", "tips": ["Prefer residual moisture sowing.", "Avoid late sowing in heavy soils.", "Manage rust and wilt proactively."]},
        "pomegranate": {"price": "INR 7000-12000", "profit": "🟢 High", "fertilizer": "Organic manure + NPK 19:19:19", "season": "Year-round", "tips": ["Follow bahar treatment schedule.", "Use drip irrigation for fruit quality.", "Prune regularly for canopy health."]},
        "banana": {"price": "INR 800-1800", "profit": "🟢 High", "fertilizer": "NPK 19:19:19 + Potash", "season": "Year-round", "tips": ["Use tissue culture seedlings.", "Maintain regular fertigation schedule.", "Provide support to avoid wind damage."]},
        "mango": {"price": "INR 2500-6500", "profit": "🟢 High", "fertilizer": "FYM + NPK 10:26:26", "season": "Perennial", "tips": ["Control flower drop with micronutrients.", "Irrigate less during flowering stage.", "Prune dead branches post-harvest."]},
        "grapes": {"price": "INR 3500-9000", "profit": "🟢 High", "fertilizer": "Potash-rich NPK + micronutrients", "season": "Perennial", "tips": ["Train vines on proper trellis.", "Regulate bunch load for quality.", "Maintain disease spray schedule."]},
        "watermelon": {"price": "INR 1200-2800", "profit": "🟡 Medium", "fertilizer": "NPK 13:40:13 + Potash", "season": "Summer", "tips": ["Use mulch for moisture retention.", "Avoid irrigation before harvest.", "Maintain bee activity for pollination."]},
        "muskmelon": {"price": "INR 1500-3000", "profit": "🟡 Medium", "fertilizer": "NPK 12:32:16 + Organic compost", "season": "Summer", "tips": ["Keep spacing to reduce fungal issues.", "Pinch side shoots for fruit set.", "Apply calcium for fruit firmness."]},
        "apple": {"price": "INR 6000-14000", "profit": "🟢 High", "fertilizer": "FYM + NPK 10:10:10", "season": "Temperate season", "tips": ["Prune annually for sunlight penetration.", "Use dormant spray in winter.", "Thin fruits for better size."]},
        "orange": {"price": "INR 2500-5000", "profit": "🟡 Medium", "fertilizer": "NPK 19:19:19 + micronutrients", "season": "Perennial", "tips": ["Manage citrus greening early.", "Use basin irrigation with mulch.", "Apply zinc and boron as needed."]},
        "papaya": {"price": "INR 900-2200", "profit": "🟢 High", "fertilizer": "NPK 19:19:19 + FYM", "season": "Year-round", "tips": ["Select disease-free seedlings.", "Avoid water stagnation near roots.", "Support plants against strong winds."]},
        "coconut": {"price": "INR 2000-4500", "profit": "🟡 Medium", "fertilizer": "FYM + NPK 18:18:18", "season": "Perennial", "tips": ["Use basin mulching in summer.", "Intercrop for better returns.", "Apply common salt in deficient coastal soils."]},
        "cotton": {"price": "INR 6000-8500", "profit": "🟢 High", "fertilizer": "NPK 20:10:10 + Boron", "season": "Kharif", "tips": ["Adopt pink bollworm monitoring.", "Use drip and fertigation for uniform growth.", "Pick kapas at proper maturity only."]},
        "jute": {"price": "INR 4200-6500", "profit": "🟡 Medium", "fertilizer": "NPK 14:35:14", "season": "Kharif", "tips": ["Need warm and humid climate.", "Ensure proper retting water source.", "Harvest at flowering for fiber quality."]},
        "coffee": {"price": "INR 8000-14000", "profit": "🟢 High", "fertilizer": "NPK 17:17:17 + Organic compost", "season": "Perennial", "tips": ["Maintain partial shade management.", "Use blossom and backing irrigation.", "Timely berry borer control is critical."]},
    }


def region_tip(region: str) -> str:
    north = {"Punjab", "Haryana", "Uttar Pradesh", "Uttarakhand", "Himachal Pradesh"}
    south = {"Kerala", "Tamil Nadu", "Karnataka", "Andhra Pradesh", "Telangana"}
    east = {"West Bengal", "Bihar", "Jharkhand", "Odisha", "Assam"}
    if region in north:
        return "Use timely irrigation scheduling due to wider seasonal temperature swings."
    if region in south:
        return "Drip irrigation + mulching works well for heat and moisture management."
    if region in east:
        return "Strengthen drainage and fungal disease monitoring during humid periods."
    return "Use soil-test-based fertilization and rotate crops to maintain long-term soil health."


def offline_recommendation(crop: str, region: str) -> Dict[str, object]:
    rules = crop_rulebook().get(crop.lower(), {
        "price": "INR 2500-5000", "profit": "🟡 Medium", "fertilizer": "Balanced NPK",
        "season": "Depends on region", "tips": ["Maintain soil moisture balance.", "Apply fertilizer in split doses.", "Scout pests weekly."],
    })
    tips = [region_tip(region)] + [str(t) for t in rules["tips"]]
    return {
        "reason": f"{crop.title()} matches your farm profile and seasonal conditions in {region}.",
        "market_price": rules["price"],
        "profit": rules["profit"],
        "fertilizer": rules["fertilizer"],
        "season": rules["season"],
        "tips": tips[:3],
    }


def slider_field(label: str, value_text: str) -> None:
    st.markdown(
        f"<div class='field-label'>{label}<span class='value-badge'>{value_text}</span></div>",
        unsafe_allow_html=True,
    )


def render_input_page() -> None:
    st.markdown("<div class='card'><div class='section-title'>🌱 Farm Input Data</div>", unsafe_allow_html=True)
    defaults = st.session_state.get("input_defaults", {"N": 70, "P": 50, "K": 50, "ph": 6.5, "temperature": 28, "humidity": 70, "rainfall": 120})
    with st.form("input_form"):
        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Nitrogen (N)", f"{defaults['N']}")
        N = st.slider("Nitrogen", 0, 140, int(defaults["N"]), key="N", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Phosphorus (P)", f"{defaults['P']}")
        P = st.slider("Phosphorus", 0, 145, int(defaults["P"]), key="P", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Potassium (K)", f"{defaults['K']}")
        K = st.slider("Potassium", 0, 205, int(defaults["K"]), key="K", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Soil pH", f"{defaults['ph']:.1f}")
        ph = st.slider("Soil pH", 0.0, 14.0, float(defaults["ph"]), 0.1, key="ph", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Temperature (C)", f"{defaults['temperature']} C")
        temperature = st.slider("Temperature", 0, 50, int(defaults["temperature"]), key="temperature", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Humidity (%)", f"{defaults['humidity']}%")
        humidity = st.slider("Humidity", 0, 100, int(defaults["humidity"]), key="humidity", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='inner-card'>", unsafe_allow_html=True)
        slider_field("Rainfall (mm)", f"{defaults['rainfall']} mm")
        rainfall = st.slider("Rainfall", 0, 300, int(defaults["rainfall"]), key="rainfall", label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        region = st.selectbox("Region / State", INDIAN_STATES, index=11)
        predict = st.form_submit_button("🔍 Predict Best Crop")
    st.markdown("</div>", unsafe_allow_html=True)

    if predict:
        try:
            pred = predict_best_crop(float(N), float(P), float(K), float(ph), float(temperature), float(humidity), float(rainfall))
            st.session_state["latest_input"] = {"N": N, "P": P, "K": K, "ph": ph, "temperature": temperature, "humidity": humidity, "rainfall": rainfall, "region": region}
            st.session_state["prediction"] = pred
            st.session_state["recommendation"] = offline_recommendation(pred.crop, region)
        except Exception as exc:
            st.markdown(f"<div class='flash'>Unable to predict crop: {exc}</div>", unsafe_allow_html=True)

    if "prediction" in st.session_state:
        render_result_page()


def render_result_page() -> None:
    pred = st.session_state["prediction"]
    rec = st.session_state.get("recommendation", {})
    inp = st.session_state["latest_input"]
    crop = str(pred.crop).lower()
    crop_emoji = CROP_EMOJI.get(crop, "🌾")
    suitability = soil_suitability_score(inp)

    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.markdown("<div class='flash'>Prediction generated successfully</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='result-crop-name'>{pred.crop.title()}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='result-emoji'>{crop_emoji}</div>", unsafe_allow_html=True)

    st.markdown("<div class='metric-line'>Confidence Score</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-value'>{pred.confidence:.2f}%</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='progress-track'><div class='progress-fill' style='width:{min(100,max(0,pred.confidence)):.2f}%;'></div></div>",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-line'>Soil Suitability: {suitability:.1f}%</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='progress-track'><div class='progress-fill' style='width:{min(100,max(0,suitability)):.2f}%;'></div></div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"<div class='mini-info'>🌤️ Season<br>{rec.get('season', 'Varies')}</div>", unsafe_allow_html=True)
    with c2:
        yield_hint = f"{max(6, int(round(suitability / 5)))}-{max(10, int(round(suitability / 3.8)))} quintals/acre"
        st.markdown(f"<div class='mini-info'>📦 Yield<br>{yield_hint}</div>", unsafe_allow_html=True)

    st.markdown("<div class='metric-line' style='margin-top:10px;'>Top Alternatives:</div>", unsafe_allow_html=True)
    for alt, conf in pred.top_3:
        st.markdown(f"<span class='tag'>{alt.title()} {conf:.1f}%</span>", unsafe_allow_html=True)

    st.markdown("<div class='divider-line' style='margin-top:12px;margin-bottom:10px;'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-title' style='font-size:26px !important;'>🤖 AI Recommendation</div>", unsafe_allow_html=True)
    tips = rec.get("tips", [])
    tip1 = tips[0] if len(tips) > 0 else "Maintain balanced nutrients."
    tip2 = tips[1] if len(tips) > 1 else "Use irrigation efficiently."
    tip3 = tips[2] if len(tips) > 2 else "Monitor pests regularly."
    st.markdown(
        f"""
        <div class='recommend-box'>
        <b>Why this crop suits the region:</b> {rec.get("reason", "Profile match is strong for this crop.")}<br>
        <b>Market price:</b> {rec.get("market_price", "INR 2500-5000")} per quintal<br>
        <b>Profit potential:</b> {rec.get("profit", "🟡 Medium")}<br>
        <b>Best fertilizer:</b> {rec.get("fertilizer", "Balanced NPK")}<br>
        <b>3 farming tips:</b><br>
        1) {tip1}<br>
        2) {tip2}<br>
        3) {tip3}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_dashboard() -> None:
    st.markdown("<div class='card'><div class='section-title'>📊 Analytics Dashboard</div>", unsafe_allow_html=True)
    profiles = crop_profiles()
    crops = list(profiles.keys())[:10]
    ideal_rain = [int((profiles[c]["rainfall"][0] + profiles[c]["rainfall"][1]) / 2) for c in crops]
    bar = go.Figure([go.Bar(x=[c.title() for c in crops], y=ideal_rain, marker_color="#2ecc71")])
    bar.update_layout(
        title="Crop vs Ideal Rainfall",
        title_font=dict(color="#ffffff", size=20),
        xaxis=dict(color="#ffffff"),
        yaxis=dict(color="#ffffff", title="Rainfall (mm)"),
        paper_bgcolor="#132d1e",
        plot_bgcolor="#132d1e",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(bar, use_container_width=True)

    current = st.session_state.get("latest_input", {"N": 70, "P": 50, "K": 50, "ph": 6.5, "humidity": 70, "rainfall": 120})
    radar_labels = ["N", "P", "K", "pH", "Humidity", "Rainfall"]
    current_values = [current["N"], current["P"], current["K"], current["ph"] * 10, current["humidity"], current["rainfall"] / 3]
    ideal_values = [70, 55, 55, 68, 65, 45]
    radar = go.Figure()
    radar.add_trace(go.Scatterpolar(r=ideal_values + [ideal_values[0]], theta=radar_labels + [radar_labels[0]], fill="toself", name="Ideal", line_color="#7ee3a3"))
    radar.add_trace(go.Scatterpolar(r=current_values + [current_values[0]], theta=radar_labels + [radar_labels[0]], fill="toself", name="Current", line_color="#2ecc71"))
    radar.update_layout(
        title="Soil Nutrients Comparison",
        title_font=dict(color="#ffffff", size=20),
        paper_bgcolor="#132d1e",
        plot_bgcolor="#132d1e",
        font=dict(color="#ffffff"),
        polar=dict(bgcolor="#132d1e", radialaxis=dict(color="#ffffff", gridcolor="rgba(255,255,255,0.2)")),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(radar, use_container_width=True)

    temp_min = [profiles[c]["temperature"][0] for c in crops]
    temp_max = [profiles[c]["temperature"][1] for c in crops]
    line = go.Figure()
    line.add_trace(go.Scatter(x=[c.title() for c in crops], y=temp_min, mode="lines+markers", name="Min Temp", line=dict(color="#7ee3a3", width=3)))
    line.add_trace(go.Scatter(x=[c.title() for c in crops], y=temp_max, mode="lines+markers", name="Max Temp", line=dict(color="#2ecc71", width=3)))
    line.update_layout(
        title="Temperature Ranges per Crop",
        title_font=dict(color="#ffffff", size=20),
        xaxis=dict(color="#ffffff"),
        yaxis=dict(color="#ffffff", title="Temperature (C)"),
        paper_bgcolor="#132d1e",
        plot_bgcolor="#132d1e",
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(font=dict(color="#ffffff")),
    )
    st.plotly_chart(line, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_about() -> None:
    st.markdown("<div class='card'><div class='section-title'>ℹ️ About AgroAI</div>", unsafe_allow_html=True)
    st.markdown(
        "<div style='color:#a8ffb0;'>AgroAI is a fully offline smart crop intelligence app designed for fast and reliable crop guidance. "
        "It predicts crops with RandomForest and generates actionable recommendations without any API key.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div style='color:#ffffff; margin-top:8px;'><b>How it works:</b><br>"
        "1) Enter soil and weather values.<br>"
        "2) AgroAI predicts the best crop using trained ML model.<br>"
        "3) Dashboard and rule-based intelligence provide practical farming actions.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='color:#a8ffb0; margin-top:10px; font-weight:700;'>Supported Crops</div>", unsafe_allow_html=True)
    for crop in SUPPORTED_CROPS:
        st.markdown(f"<span class='tag'>{crop}</span>", unsafe_allow_html=True)
    st.markdown(
        "<div style='color:#ffffff; margin-top:12px;'><b>Tech Stack:</b> Python, Scikit-learn, Streamlit, Plotly, RandomForest</div>",
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    inject_css()
    render_header()
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["✏️ Input", "📊 Dashboard", "ℹ️ About"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if page.startswith("✏️"):
        render_input_page()
    elif page.startswith("📊"):
        render_dashboard()
    else:
        render_about()
    st.markdown("<div class='footer-note'>Powered by AI &amp; Machine Learning 🌾</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
