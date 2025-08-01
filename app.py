import streamlit as st
from PIL import Image
from ultralytics import YOLO
import numpy as np
import uuid

# Load model once
@st.cache_resource
def load_model():
    model = YOLO("path_to_best.pt...")
    model.to("cpu")  # Move model to CPU
    return model

model = load_model()

# Recyclable items and metrics
recyclable_items = [
    1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 17, 20, 21, 23, 24, 25, 26,
    27, 28, 30, 33, 34, 36, 43, 50
]
non_recyclable_items = list(set(range(0, 60)) - set(recyclable_items))

impact_metrics = {
    1: {"co2": 150, "landfill": 0.1},  2: {"co2": 100, "landfill": 0.05},  3: {"co2": 2500, "landfill": 0.3},
    7: {"co2": 82, "landfill": 0.5},   8: {"co2": 100, "landfill": 0.8},   10: {"co2": 90, "landfill": 0.2},
    11: {"co2": 70, "landfill": 0.25}, 12: {"co2": 130, "landfill": 0.3},  13: {"co2": 110, "landfill": 0.4},
    14: {"co2": 95, "landfill": 0.3},  17: {"co2": 140, "landfill": 0.35}, 20: {"co2": 200, "landfill": 0.6},
    21: {"co2": 180, "landfill": 0.5}, 23: {"co2": 50, "landfill": 0.2},   24: {"co2": 90, "landfill": 0.3},
    25: {"co2": 60, "landfill": 0.05}, 26: {"co2": 65, "landfill": 0.05},  27: {"co2": 50, "landfill": 0.2},
    28: {"co2": 85, "landfill": 0.35}, 30: {"co2": 80, "landfill": 0.3},   33: {"co2": 60, "landfill": 0.05},
    34: {"co2": 55, "landfill": 0.2},  36: {"co2": 40, "landfill": 0.02},  43: {"co2": 70, "landfill": 0.1},
    50: {"co2": 90, "landfill": 0.2}
}

custom_points = {
    1: 3, 2: 2, 3: 5, 7: 2, 8: 3, 10: 1, 11: 1, 12: 3, 13: 2, 14: 2, 17: 3,
    20: 3, 21: 2, 23: 1, 24: 2, 25: 2, 26: 2, 27: 2, 28: 2, 30: 2, 33: 1,
    34: 2, 36: 1, 43: 2, 50: 2
}

# --- UI ---

st.markdown("<h1 style='text-align: center; color: green;'>♻️ Scrappy</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image and let AI tell you what's recyclable — and how much impact you're making 🌍</p>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📸 Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    
    with st.spinner("🔍 Analyzing image..."):
        results = model(image)

    # Display original + annotated
    res_img = results[0].plot()

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="🖼️ Original Image", use_container_width=True)

    with col2:
        st.image(res_img, caption="✅ Detected Objects", use_container_width=True)
    # Initialize totals
    points = 0
    total_co2_saved = 0
    total_landfill_saved = 0

    recyclable_detected = []
    non_recyclable_detected = []

    # Process results
    boxes = results[0].boxes
    for box, cls, conf in zip(boxes.xyxy, boxes.cls, boxes.conf):
        class_num = int(cls)
        class_name = model.names[class_num]
        conf_val = float(conf)

        if class_num in recyclable_items:
            impact = impact_metrics.get(class_num, {"co2": 0, "landfill": 0})
            points += custom_points.get(class_num, 1)
            total_co2_saved += impact["co2"]
            total_landfill_saved += impact["landfill"]
            recyclable_detected.append(
                f"🟢 **{class_name}** ({conf_val:.2f})  \n"
                f"💨 CO₂ Saved: `{impact['co2']}g`  \n"
                f"🗑️ Landfill Saved: `{impact['landfill']}L`"
            )
        else:
            non_recyclable_detected.append(f"🔴 **{class_name}** ({conf_val:.2f})")

    # --- Optional: Manually add an item ---
    # --- Optional: Manually add a recyclable item ---
    st.markdown("### ➕ Manually Add a Recyclable Item")

    all_class_names = {i: name for i, name in model.names.items() if i in recyclable_items}
    manual_item = st.selectbox(
        "Select an item you want to add manually:",
        options=["None"] + list(all_class_names.values()),
        key="manual_recyclable_selectbox"
    )

    if manual_item != "None":
        if st.button("➕ Add"):
            # Reverse lookup to get class ID from name
            for class_id, name in all_class_names.items():
                if name == manual_item:
                    # Add the item manually
                    impact = impact_metrics.get(class_id, {"co2": 0, "landfill": 0})
                    points += custom_points.get(class_id, 1)
                    total_co2_saved += impact["co2"]
                    total_landfill_saved += impact["landfill"]
                    recyclable_detected.append(
                        f"🟢 **{manual_item}** (manual)  \n"
                        f"💨 CO₂ Saved: `{impact['co2']}g`  \n"
                        f"🗑️ Landfill Saved: `{impact['landfill']}L`"
                    )
                    break

    # Display in columns
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### ♻️ Recyclable Items")
        if recyclable_detected:
            for item in recyclable_detected:
                st.success(item)
        else:
            st.info("No recyclable items detected.")

    with col2:
        st.markdown("### 🚫 Non-Recyclable Items")
        if non_recyclable_detected:
            for item in non_recyclable_detected:
                st.warning(item)
        else:
            st.info("No non-recyclable items detected.")

    # Impact metrics in 3 columns
    st.markdown("### 📊 Environmental Impact")
    col1, col2, col3 = st.columns(3)
    col1.metric("♻️ Points Earned", f"{points}")
    col2.metric("🌍 CO₂ Saved", f"{total_co2_saved}g")
    col3.metric("🗑️ Landfill Saved", f"{total_landfill_saved:.2f} L")

    st.markdown("---")
    st.markdown("<p style='text-align: center; font-size: 12px;'>Every item counts. Keep recycling! 🌱</p>", unsafe_allow_html=True)
