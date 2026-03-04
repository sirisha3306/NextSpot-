import os
import torch
import pandas as pd
import numpy as np
import streamlit as st
import pydeck as pdk
import warnings
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

import config
from LSTMModel import ConvLSTMModel
from DataPreprocessing import DataPreprocessing

device = 'cpu'
projectDir = config.PROJECT_DIR
SEQ_LEN_OFFSET = config.SEQ_LEN + 1

# Page Configuration for Premium Look
st.set_page_config(
    page_title="Nexus | Spatial-Temporal Intel",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Base64 Logo or generic icon
st.markdown("""
<style>
    /* Dark Premium Theme & Glassmorphism */
    [data-testid="stAppViewContainer"] {
        background-color: #0d1117;
        color: #c9d1d9;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #f0f6fc !important;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .metric-box {
        background: linear-gradient(145deg, rgba(22, 27, 34, 0.9), rgba(13, 17, 23, 0.9));
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        transition: transform 0.3s ease;
    }
    .metric-box:hover {
        transform: translateY(-5px);
        border-color: rgba(255, 255, 255, 0.2);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #58a6ff;
        margin: 10px 0;
        text-shadow: 0 0 10px rgba(88, 166, 255, 0.3);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-weight: 600;
    }
    div.stButton > button {
        background: linear-gradient(90deg, #238636, #2ea043) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
        width: 100%;
        box-shadow: 0 4px 15px rgba(46, 160, 67, 0.2) !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #2ea043, #3fb950) !important;
        box-shadow: 0 6px 20px rgba(46, 160, 67, 0.4) !important;
        transform: translateY(-2px);
    }
    .stSelectbox label, .stSlider label, .stDateInput label {
        color: #8b949e !important;
        font-weight: 500 !important;
    }
    .dataframe-container {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #30363d;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def loadDataset():
    dp = DataPreprocessing(projectDir)
    return dp.features, dp.labels, dp.data

@st.cache_resource
def loadLSTMModel():
    model_save_path = projectDir + '/Data/ModelWeights' + f'/BestModel__bs-({config.TRAIN_BATCH_SIZE})_threshold-({config.CLASS_THRESH})_weights-({config.BCE_WEIGHTS}).pt'
    if not os.path.exists(model_save_path):
        model_save_path = projectDir + '/Data/ModelWeights' + f'/CheckPoint__bs-({config.TRAIN_BATCH_SIZE})_threshold-({config.CLASS_THRESH})_weights-({config.BCE_WEIGHTS}).pt'
    
    model = torch.load(model_save_path, map_location=torch.device(device))
    LSTM_model = ConvLSTMModel(input_dim=config.CRIME_TYPE_NUM, hidden_dim=config.HIDDEN_DIM, kernel_size=config.KERNEL_SIZE, bias=True)
    LSTM_model.load_state_dict(model['model'])
    LSTM_model.eval()
    return LSTM_model

def getPredDataByDate(target_date, LSTMModel, features, labels, first_possible_prediction_date):
    if type(target_date) != datetime:
        target_date = datetime.combine(target_date, datetime.min.time())
    
    if target_date.date() < first_possible_prediction_date.date():
        st.error(f"⚠️ Prediction requires {config.SEQ_LEN} days of prior sequence. First valid date: {first_possible_prediction_date.date()}.")
        return None
        
    found_index = (target_date.date() - first_possible_prediction_date.date()).days

    if found_index < len(features):
        features_by_date = features[found_index]
        processed_features = torch.from_numpy(features_by_date).to(device).unsqueeze(0).float()
        with torch.no_grad():
            pred_data = LSTMModel(processed_features)[0][0]
        return pred_data
    else:
        # Autoregressive generation for future dates
        current_seq = torch.from_numpy(features[-1]).to(device).float()
        days_to_predict = found_index - len(features) + 1
        
        pred_data = None
        for _ in range(days_to_predict):
            with torch.no_grad():
                pred_data = LSTMModel(current_seq.unsqueeze(0))[0][0]
            
            # Predict binary mask for the next context frame
            pred_binary = (pred_data > config.CLASS_THRESH).float()
            current_seq = torch.cat([current_seq[1:], pred_binary.unsqueeze(0)], dim=0)
            
        return pred_data

def getPlotData(pred_data, type_num, threshold):
    plot_list = []
    
    # Use dynamic dimensions to avoid Out of Bounds if cache has older/different geometry
    actual_lat_grids = pred_data.shape[1]
    actual_lon_grids = pred_data.shape[2]
    
    for x in range(actual_lat_grids):
        for y in range(actual_lon_grids):
            val = pred_data[type_num][x][y].item()
            
            # Show ONLY problematic cities (above the risk threshold)
            if val >= threshold:
                weight = val
                lat, lon = config.grid2coord(x + 1, y + 1)
                if lat != 0:
                    city = config.GRID_TO_CITY.get((x + 1, y + 1), "Unknown")
                    
                    # Red-intensive Gradient for critical cities
                    r = 255
                    g = max(0, min(255, int((1-weight) * 100)))
                    b = 40
                    color = [r, g, b, 230]
                    
                    plot_list.append({
                        'city': city,
                        'lat': lat,
                        'lon': lon,
                        'weight': round(weight, 3),
                        'elevation': weight * 800000, # Amplified for visual impact
                        'color': color,
                        'is_critical': True
                    })

    return pd.DataFrame(plot_list)


def attach_explanations(chart_data, crimeData, target_date, crime_type_label):
    """
    Attach simple, human-readable explanations to each predicted hotspot.

    Explanation strategy (model-agnostic):
    - Look at the last 7 days of incidents for the same city and crime type.
    - Compare to the previous 7 days to describe the trend.
    - Optionally surface basic demographics for the recent incidents.
    """
    if chart_data.empty or crimeData is None:
        return chart_data

    # Ensure we are working with a datetime.date
    if isinstance(target_date, datetime):
        target_day = target_date.date()
    else:
        target_day = target_date

    # Parse crimeData dates robustly
    df = crimeData.copy()
    try:
        date_series = df["date"]
        if not np.issubdtype(date_series.dtype, np.datetime64):
            date_series = pd.to_datetime(date_series, errors="coerce")
    except Exception:
        date_series = pd.to_datetime(df["date"], errors="coerce")

    df["date_parsed"] = date_series.dt.date

    # Filter by crime type of interest
    df_type = df[df["TYPE"].str.lower() == str(crime_type_label).lower()]

    last_week_start = target_day - timedelta(days=7)
    prev_week_start = target_day - timedelta(days=14)

    explanations = []
    for _, row in chart_data.iterrows():
        city = row["city"]
        city_df = df_type[df_type["city"] == city]

        last_week = city_df[
            (city_df["date_parsed"] >= last_week_start)
            & (city_df["date_parsed"] < target_day)
        ]
        prev_week = city_df[
            (city_df["date_parsed"] >= prev_week_start)
            & (city_df["date_parsed"] < last_week_start)
        ]

        recent_cnt = int(len(last_week))
        prev_cnt = int(len(prev_week))

        if prev_cnt == 0 and recent_cnt == 0:
            trend_text = "no recent incidents recorded in the last 14 days"
        elif prev_cnt == 0 and recent_cnt > 0:
            trend_text = "new emerging hotspot (no incidents in the previous week)"
        elif recent_cnt > prev_cnt:
            trend_text = "rising activity compared to the previous week"
        elif recent_cnt < prev_cnt:
            trend_text = "declining activity compared to the previous week"
        else:
            trend_text = "stable activity compared to the previous week"

        avg_age = float(last_week["age"].mean()) if not last_week.empty else np.nan
        try:
            dominant_gender = (
                last_week["gender"].mode().iloc[0] if not last_week.empty else None
            )
        except Exception:
            dominant_gender = None

        explanations.append(
            {
                "city": city,
                "recent_incidents": recent_cnt,
                "prev_week_incidents": prev_cnt,
                "trend_text": trend_text,
                "avg_age_recent": avg_age,
                "dominant_gender_recent": dominant_gender,
            }
        )

    expl_df = pd.DataFrame(explanations)
    return chart_data.merge(expl_df, on="city", how="left")

def run():
    st.markdown("<h1>🛡️ Nexus Intelligence</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8b949e; font-size:1.1rem; margin-top:-10px; margin-bottom: 2rem;'>Advanced Spatio-Temporal Anomaly Detection & Predictive Matrix via ConvLSTM Networks.</p>", unsafe_allow_html=True)
    
    features, labels, crimeData = loadDataset()
    LSTMModel = loadLSTMModel()

    start_dt = datetime.strptime(config.START_DATE.strip("'"), '%Y-%m-%d')
    first_prediction_date = start_dt + timedelta(days=SEQ_LEN_OFFSET)
    
    with st.sidebar:
        st.markdown("<h3 style='margin-bottom: 1rem;'>🎯 Operations Hub</h3>", unsafe_allow_html=True)
        
        # Free inputs for future dates without boundaries
        dateChosen = st.date_input("Target Date Horizon", value=first_prediction_date.date())
        if (dateChosen - first_prediction_date.date()).days >= len(features):
            st.info("🔮 Date is beyond dataset scope. Initiating Autoregressive Temporal Simulation.")
            
        st.markdown("<br>", unsafe_allow_html=True)
        typeChosen = st.selectbox("Intelligence Vector", [c.capitalize() for c in config.CRIME_TYPE])
        type_num = [c.lower() for c in config.CRIME_TYPE].index(typeChosen.lower())
        
        st.markdown("<br>", unsafe_allow_html=True)
        threshold = st.slider("Signal Confidence Threshold", 0.0, 1.0, 0.45, 0.05)
        
        st.markdown("<br><hr style='border-color:#30363d; opacity:0.5;'><br>", unsafe_allow_html=True)
        submitted = st.button("Initialize Deep Scan 🚀")
        st.markdown("<p style='text-align:center; font-size:0.75rem; color:#8b949e; margin-top:10px;'>System Version: 2.4.1 (Neural Build)</p>", unsafe_allow_html=True)

    if not submitted:
        # Default empty map with India basemap
        st.pydeck_chart(pdk.Deck(
            map_style=None,
            initial_view_state=pdk.ViewState(latitude=22.5937, longitude=78.9629, zoom=4.2, pitch=50, bearing=15),
            layers=[
                pdk.Layer(
                    "TileLayer",
                    data="https://c.tile.openstreetmap.org/{z}/{x}/{y}.png",
                    min_zoom=0,
                    max_zoom=19,
                    tile_size=256,
                )
            ],
        ))
        st.info("Status: System Idle. Awaiting parameters from the Operations Hub to compute spatio-temporal dynamics.")
        
    else:
        with st.spinner('Neural Network computing predictive dynamics across India...'):
            pred_data = getPredDataByDate(dateChosen, LSTMModel, features, labels, first_prediction_date)
            
            if pred_data is not None:
                chart_data = getPlotData(pred_data, type_num, threshold)
                chart_data = attach_explanations(chart_data, crimeData, dateChosen, typeChosen)
            
            if chart_data.empty:
                st.success(f"System Check Complete: No high-risk nodes (above threshold) detected for {dateChosen.strftime('%b %d, %Y')}.")
                st.pydeck_chart(pdk.Deck(
                    map_style=None,
                    initial_view_state=pdk.ViewState(latitude=22.5937, longitude=78.9629, zoom=4.2, pitch=45, bearing=15),
                    layers=[
                        pdk.Layer(
                            "TileLayer",
                            data="https://c.tile.openstreetmap.org/{z}/{x}/{y}.png",
                            min_zoom=0,
                            max_zoom=19,
                            tile_size=256,
                        )
                    ],
                ))
            else:
                # Key Metrics Display Feature
                col1, col2, col3 = st.columns(3)
                high_risk = len(chart_data)
                avg_conf = chart_data['weight'].mean() * 100
                if np.isnan(avg_conf): 
                    avg_conf = 0.0
                    
                risk_color = "#ff7b72" if high_risk > 5 else "#d2a8ff"
                
                col1.markdown(f"""
                    <div class="metric-box">
                        <div class="metric-label">Target Horizon</div>
                        <div class="metric-value" style="color:#79c0ff">{dateChosen.strftime('%b %d, %Y')}</div>
                    </div>
                """, unsafe_allow_html=True)
                
                col2.markdown(f"""
                    <div class="metric-box">
                        <div class="metric-label">Critical Zones</div>
                        <div class="metric-value" style="color:{risk_color}">{high_risk} Nodes</div>
                    </div>
                """, unsafe_allow_html=True)
                
                col3.markdown(f"""
                    <div class="metric-box">
                        <div class="metric-label">Mean Signal Probability</div>
                        <div class="metric-value" style="color:#7ee787">{avg_conf:.1f}%</div>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br><br>", unsafe_allow_html=True)

                # Pydeck Map Visualization with India basemap
                st.pydeck_chart(pdk.Deck(
                    map_style=None,
                    initial_view_state=pdk.ViewState(latitude=22.5937, longitude=78.9629, zoom=4.2, pitch=45, bearing=15),
                    layers=[
                        pdk.Layer(
                            "TileLayer",
                            data="https://c.tile.openstreetmap.org/{z}/{x}/{y}.png",
                            min_zoom=0,
                            max_zoom=19,
                            tile_size=256,
                        ),
                        pdk.Layer(
                            'ColumnLayer',
                            data=chart_data,
                            get_position='[lon, lat]',
                            get_elevation='elevation',
                            elevation_scale=1,
                            radius=25000,
                            get_fill_color='color',
                            pickable=True,
                            auto_highlight=True,
                        ),
                        pdk.Layer(
                            'TextLayer',
                            data=chart_data[chart_data['is_critical']],
                            get_position='[lon, lat]',
                            get_text='city',
                            get_size=15,
                            get_color=[255, 255, 255, 255],
                            get_alignment_baseline='"bottom"',
                        )
                    ],
                    tooltip={
                        "html": (
                            "<div style='background:#161b22; padding:10px; border-radius:5px;'>"
                            "<b style='color:#58a6ff; font-size:1.1em;'>{city}</b><br/>"
                            "Risk Coefficient: <b style='color:#ff7b72;'>{weight}</b><br/>"
                            "Last 7 days incidents: <b>{recent_incidents}</b><br/>"
                            "Trend: <b>{trend_text}</b>"
                            "</div>"
                        ),
                        "style": {"backgroundColor": "transparent", "boxShadow": "none", "border": "none"}
                    }
                ))
                
            st.markdown("<br><hr style='border-color:#30363d;'><br>", unsafe_allow_html=True)

            # Explanations for predicted hotspots
            if not chart_data.empty:
                st.markdown("<h3 style='font-size: 1.5rem;'>🧠 Why these nodes are hotspots?</h3>", unsafe_allow_html=True)
                explain_cols = [
                    "city",
                    "weight",
                    "recent_incidents",
                    "prev_week_incidents",
                    "trend_text",
                ]
                st.dataframe(
                    chart_data[explain_cols].sort_values("weight", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )

            # Ground Truth Display Dataframes
            st.markdown("<h3 style='font-size: 1.5rem;'>📊 Ground Truth Archive</h3>", unsafe_allow_html=True)
            if (dateChosen - first_prediction_date.date()).days < len(features):
                try:
                    daily_data = crimeData[crimeData['date'].dt.date == dateChosen]
                except AttributeError:
                    # Fallback for string matching if dt accessor fails
                    daily_data = crimeData[crimeData['date'] == dateChosen.strftime('%Y-%m-%d')]

                if not daily_data.empty:
                    st.markdown("<div class='dataframe-container'>", unsafe_allow_html=True)
                    st.dataframe(daily_data[['city', 'TYPE', 'age', 'gender']], use_container_width=True, hide_index=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("Dataset timeframe matched, but zero recorded anomalies in source records for this date.")
            else:
                st.warning("Prediction vector is beyond the limits of primary truth dataset. Rendering entirely synthetic AI extrapolation sequence based on structural temporal dynamics.")

if __name__ == "__main__":
    run()
