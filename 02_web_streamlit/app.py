import streamlit as st
import folium
from streamlit_folium import st_folium
from folium.features import DivIcon
from PIL import Image
import base64
import io
from datetime import datetime
import requests
from folium import Element
import os

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "https://api.blue-wave.software"
)

# --- 1. HÀM HỖ TRỢ ---
def get_image_base64(image, max_width=800):
    buffered = io.BytesIO()
    w_percent = (max_width / float(image.size[0]))
    h_size = int((float(image.size[1]) * float(w_percent)))
    img_resized = image.resize((max_width, h_size), Image.Resampling.LANCZOS)
    if img_resized.mode in ("RGBA", "P"):
        img_resized = img_resized.convert("RGB")
    img_resized.save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"

def load_image_safe(image_path):
    if not image_path:
        return None
    full_url = BACKEND_URL + image_path
    try:
        resp = requests.get(full_url, timeout=5)
        resp.raise_for_status()

        image = Image.open(io.BytesIO(resp.content))
        return get_image_base64(image)

    except Exception as e:
        print(f"[WARN] Không tải được ảnh {full_url}: {e}")
        return None

def delete_log_backend_by_coords(lat, lon, device_id):
    try:
        resp = requests.delete(
            f"{BACKEND_URL}/api/delete-log-by-coords/",
            params={"lat": lat, "lon": lon, "device_id": device_id}  # dùng params
        )
        if resp.status_code == 200:
            return True
        else:
            st.error(f"Xóa thất bại: {resp.json().get('detail', resp.text)}")
            return False
    except Exception as e:
        st.error(f"Lỗi kết nối server: {e}")
        return False

def load_logo_base64(logo_source, max_width=200):
    try:
        if logo_source.startswith("http"):
            resp = requests.get(logo_source, stream=True, timeout=5)
            resp.raise_for_status()
            image = Image.open(resp.raw)
        else:
            image = Image.open(logo_source)

        return get_image_base64(image, max_width=max_width)
    except Exception as e:
        print(f"[WARN] Không load được logo {logo_source}: {e}")
        return None


# --- 2. CẤU HÌNH TRANG & CSS ---
st.set_page_config(page_title="BLUE WAVE",
                   page_icon="🌊",
                   layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
html, body {
    margin: 0 !important;
    padding: 0 !important;
    height: 100% !important;
    overflow: hidden !important;
}

[data-testid="stAppViewContainer"] {
    padding: 0 !important;
    margin: 0 !important;
    height: 100vh !important;
}

.block-container {
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
}

header {
    height: 0px !important;
    visibility: hidden !important;
}

footer {
    height: 0px !important;
    visibility: hidden !important;
}
.crop-image-container {
    width: 100%;
    height: 200px;
    overflow: hidden;
    border-radius: 40px;
    border: 1px solid #ddd;
    display: flex;
    justify-content: center;
    align-items: center;
    background-color: #f0f2f6;
}

.crop-image-container img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
}
</style>
""", unsafe_allow_html=True)

logo_dut  = load_logo_base64(r"/home/vu/PyCharmMiscProject/Tech_Project/02_web_streamlit/logo/DUT_logo.png", max_width=60)
logo_bluewave = load_logo_base64(r"/home/vu/PyCharmMiscProject/Tech_Project/02_web_streamlit/logo/BlueWave.png", max_width=120)
logo_grab = load_logo_base64(r"/home/vu/PyCharmMiscProject/Tech_Project/02_web_streamlit/logo/Grab_UDN.jpg", max_width=180)
st.markdown(f"""
<style>
.floating-logo {{
    position: fixed;
    top: 20px;
    right: 20px;
    z-index: 10000;

    background: transparent;
    padding: 0;
    box-shadow: none;

    display: flex;
    align-items: center;
    gap: 10px;
}}

.floating-logo img {{
    height: 42px;
    width: auto;
    cursor: pointer;
    transition: transform 0.2s ease, opacity 0.2s ease;
}}

.floating-logo img:hover {{
    transform: scale(1.05);
    opacity: 0.9;
}}
</style>
<div class="floating-logo">
    <img src="{logo_dut}" title="Danang University of Science and Technology">
    <img src="{logo_bluewave}"  title="BlueWave Team">
    <img src="{logo_grab}">
</div>
""", unsafe_allow_html=True)

# --- 3. KHỞI TẠO STATE - KHOI TAO SESSION ---
if 'flood_points' not in st.session_state:
    st.session_state.flood_points = []
if not st.session_state.flood_points:
    try:
        response = requests.get(f"{BACKEND_URL}/api/logs/")
        if response.status_code == 200:
            logs = response.json()

            # print("===== RAW LOGS FROM BACKEND =====")
            # print(logs[:3])  # in thử 3 phần tử đầu
            # print("================================")
            for log in logs:
                image_path = log.get("image_path")
                original_path = log.get("original_image_path")

                new_point = {
                    "log_id": log.get("id"),
                    "lat": log.get("latitude"),
                    "lon": log.get("longitude"),
                    "label_level": log.get("label_level"),
                    "flood_score": log.get("flood_score"),
                    "note": log.get("comment", "Điểm cũ"),
                    "time": log.get("created_at", "Chưa có"),
                    "image_path_ref": image_path,
                    "original_path_ref": original_path,
                    "image_b64": None,
                    "original_image_b64": None
                }
                st.session_state.flood_points.append(new_point)
        elif response.status_code == 400:
            try:
                detail = response.json().get("detail", "Ảnh không hợp lệ")
            except:
                detail = "Ảnh không hợp lệ"
            st.error(f"{detail}")
        else:
            st.error("Lỗi server, vui lòng thử lại sau")
    except Exception as e:
        st.error(f"Lỗi load dữ liệu cũ từ server: {e}")

if 'map_center' not in st.session_state:
    st.session_state.map_center = [16.0610, 108.2270]
if 'map_zoom' not in st.session_state:
    st.session_state.map_zoom = 13
if 'last_processed_popup' not in st.session_state:
    st.session_state.last_processed_popup = None
if 'last_processed_click' not in st.session_state:
    st.session_state.last_processed_click = None

# --- 4. CÁC HÀM DIALOG ---

@st.dialog("📝 NHẬP DỮ LIỆU ĐIỂM NGẬP")
def show_add_dialog(lat, lon):
    st.info(f"📍 Tọa độ: {lat:.5f}, {lon:.5f}")

    col1, col2 = st.columns(2)
    with col1:
        uploader_key = f"uploader_{lat}_{lon}_{st.session_state.get('uploader_nonce', 0)}"
        img_file = st.file_uploader(
            "Ảnh minh chứng",
            type=['jpg', 'png', 'jpeg'],
            key=uploader_key
        )
    with col2:
        st.info("Mức ngập sẽ được hệ thống xử lý tự động.")

    note = st.text_input("Ghi chú", placeholder="VD: Trước cổng trường ĐHBK")

    if st.button("LƯU DỮ LIỆU", type="primary", use_container_width=True):
        if img_file:
            files = {"file": img_file}
            data = {
                "lat": lat,
                "lon": lon,
                "comment": note if note else "Điểm mới"
            }

            response = requests.post(f"{BACKEND_URL}/api/report-manual/", data=data, files=files)

            if response.status_code == 200:
                res = response.json()

                log_id = res.get("log_id")
                ai_level = res.get("ai_result")
                image_url = res.get("image_url")
                flood_score = res.get("flood_score")
                original_image = res.get("original_image")

                # Tải ảnh output từ backend để hiển thị
                full_image_url = BACKEND_URL + image_url
                image = Image.open(requests.get(full_image_url, stream=True).raw)
                image_b64 = get_image_base64(image)

                # Tải ảnh original từ backend để hiển thị
                full_original_image = BACKEND_URL + original_image
                image = Image.open(requests.get(full_original_image, stream=True).raw)
                original_image_b64 = get_image_base64(image)

                new_point = {
                    "log_id": log_id,
                    "lat": lat,
                    "lon": lon,
                    "label_level": ai_level,
                    "flood_score": flood_score,
                    "note": note if note else "Điểm mới",
                    "time": datetime.now().strftime("%d/%m/%Y %H:%M"),

                    "image_path_ref": image_url,
                    "original_path_ref": original_image,

                    "image_b64": image_b64,
                    "original_image_b64": original_image_b64
                }

                st.session_state.flood_points.append(new_point)
                st.success("Đã lưu báo cáo!")
                st.session_state.map_center = [
                    new_point["lat"],
                    new_point["lon"]
                ]
                st.session_state.map_zoom = max(st.session_state.map_zoom, 18)

                st.session_state.last_processed_click = None
                st.session_state.last_processed_popup = None

                for p in st.session_state.flood_points:
                    p["image_b64"] = None
                    p["original_image_b64"] = None
                st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
                st.rerun()
            elif response.status_code == 400:
                st.error("Ảnh không hợp lệ!!!")
            else:
                st.error("Không gửi được dữ liệu lên server!")

@st.dialog("ℹ️ CHI TIẾT THÔNG TIN ĐIỂM NGẬP")
def show_info_dialog(index):
    if index >= len(st.session_state.flood_points):
        st.error("Dữ liệu điểm này không còn tồn tại.")
        if st.button("Đóng"): st.rerun()
        return

    for i, p in enumerate(st.session_state.flood_points):
        if i != index:
            p['image_b64'] = None
            p['original_image_b64'] = None

    point = st.session_state.flood_points[index]

    if point['image_b64'] is None and point.get('image_path_ref'):
        with st.spinner("Đang tải ảnh..."):
            point['image_b64'] = load_image_safe(point['image_path_ref'])
            # Cập nhật ngược lại vào session
            st.session_state.flood_points[index]['image_b64'] = point['image_b64']

    display_img = point['image_b64'] if point['image_b64'] else "https://via.placeholder.com/400x300?text=No+Image"

    st.markdown(f"""
        <div class="crop-image-container" style="height: 300px;">
            <img src="{display_img}">
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"### {point['note']}")
    st.markdown(f"Cập nhật: {point['time']}*")

    c1, c2 = st.columns(2)
    score = point.get("flood_score", None)
    if score is None:
        c1.metric("Mức ngập", "Chưa xác định")
    else:
        c1.metric("Mức ngập", f"{score:.2f} cm")
    c2.write(f"📍 Lat: {point['lat']:.5f}\n"
             f"\n📍 Lon: {point['lon']:.5f}")

    st.markdown("---")
    col_del, col_close = st.columns(2)
    with col_del:
        if st.button("🗑️ XÓA ĐIỂM NÀY", type="primary"):
            if delete_log_backend_by_coords(point['lat'], point['lon'], point.get("device_id", "")):
                st.session_state.flood_points.pop(index)
                st.session_state.last_processed_popup = None
                st.success("Đã xóa điểm!")
                st.rerun()
    with col_close:
        if st.button("Đóng", use_container_width=True):
            st.rerun()


@st.dialog("📷 ẢNH GỐC CHẤT LƯỢNG CAO")
def show_full_image(point_index):
    point = st.session_state.flood_points[point_index]

    if point['original_image_b64'] is None and point.get('original_path_ref'):
        with st.spinner("Đang tải ảnh gốc độ phân giải cao..."):
            point['original_image_b64'] = load_image_safe(point['original_path_ref'])
            st.session_state.flood_points[point_index]['original_image_b64'] = point['original_image_b64']

    original_img = point['original_image_b64']

    if not original_img:
        st.warning("Không có ảnh gốc hoặc tải thất bại.")
        return

    st.markdown(
        f"""
        <div style="width:100%; height:80vh; display:flex; justify-content:center; align-items:center; background:#f0f2f6;">
            <img src="{original_img}" style="max-width:100%; max-height:100%; object-fit:contain; border-radius:40px;">
        </div>
        """,
        unsafe_allow_html=True
    )

# --- BẢN ĐỒ ---
st.markdown("""
<style>
iframe {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    border: none !important;
}
</style>

""", unsafe_allow_html=True)
st.markdown("""
<style>
    .floating-legend {
        position: fixed;
        top: 80px;
        right: 20px;
        z-index: 9999;
        background: white;
        padding: 12px 14px;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        border: 1px solid #e0e0e0;
        width: 200px;
        font-family: Arial, sans-serif;
    }
    .legend-title {
        font-size: 15px;
        font-weight: bold;
        margin-bottom: 8px;
        text-align: center;
        color: #333;
    }
    .legend-item {
        display: grid;
        grid-template-columns: 18px 1fr;
        align-items: center;
        gap: 10px;
        margin-bottom: 6px;
        font-size: 15px;
        color: #333;
    }
    .legend-item:last-child {
        margin-bottom: 0;
    }
    .dot {
        width: 14px;
        height: 14px;
        border-radius: 50%;
        border: 1px solid rgba(0,0,0,0.15);
    }
    .legend-text {
        display: flex;
        justify-content: space-between;
    }
    .legend-label {
        font-weight: 600;
    }
    .legend-range {
        color: #666;
        font-size: 15px;
    }
    .leaflet-popup {
        display: none !important;
        opacity: 0 !important;
        pointer-events: none !important;
        box-shadow: none !important;
    }
    .leaflet-popup-content-wrapper, .leaflet-popup-tip {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    .leaflet-popup-content {
        margin: 0 !important;
        width: 0px !important;
        height: 0px !important;
        overflow: hidden !important;
    }
    .leaflet-pane.leaflet-popup-pane {
        opacity: 0 !important;
        pointer-events: none !important;
        visibility: hidden !important;
    }
    .leaflet-popup-content-wrapper {
        display: none !important;
    }
    .leaflet-popup-tip {
        display: none !important;
    }
    .leaflet-popup-close-button {
        display: none !important;
    }
    .leaflet-popup-shadow {
        display: none !important;
    }
</style>
<div class="floating-legend">
    <div class="legend-title">MỨC ĐỘ NGẬP</div>
    <div class="legend-item">
        <div class="dot" style="background-color:#2ecc71;"></div>
        <div class="legend-text">
            <span class="legend-label">An toàn</span>
            <span class="legend-range">0–4 cm</span>
        </div>
    </div>
    <div class="legend-item">
        <div class="dot" style="background-color:#f39c12;"></div>
        <div class="legend-text">
            <span class="legend-label">Vừa</span>
            <span class="legend-range">5–14 cm</span>
        </div>
    </div>
    <div class="legend-item">
        <div class="dot" style="background-color:#e74c3c;"></div>
        <div class="legend-text">
            <span class="legend-label">Sâu</span>
            <span class="legend-range">15–30 cm</span>
        </div>
    </div>
    <div class="legend-item">
        <div class="dot" style="background-color:#8e44ad;"></div>
        <div class="legend-text">
            <span class="legend-label">Nguy hiểm</span>
            <span class="legend-range">&gt; 30 cm</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

m = folium.Map(
    location=st.session_state.map_center,
    zoom_start=st.session_state.map_zoom,
    control_scale=False,
    prefer_canvas=True
)

for i, point in enumerate(st.session_state.flood_points):
    level = point['label_level']
    score = point.get("flood_score", None)
    if level == "SAFE":
        color_hex = '#2ecc71'  # xanh
    elif level == "HIGH":
        color_hex = '#f39c12'  # vàng
    elif level == "DEEP":
        color_hex = '#e74c3c'  # cam
    elif level == "DANGEROUS":
        color_hex = '#8e44ad'  # đỏ
    else:
        color_hex = '#7f8c8d'  # fallback

    display_score = int(score) if score is not None else ""
    icon_html = f"""
    <div style="background-color: {color_hex}; width: 30px; height: 30px;
    border-radius: 50%; display: flex; align-items: center; justify-content: center;
    color: white; font-weight: bold; font-family: Arial; font-size: 12px;
    border: 2px solid white; box-shadow: 2px 2px 5px rgba(0,0,0,0.3);">
        {display_score}
    </div>
    """

    folium.Marker(
        location=[point['lat'], point['lon']],
        popup=str(i + 1),
        icon=DivIcon(icon_size=(30, 30),
                     icon_anchor=(15, 15),
                     html=icon_html)
    ).add_to(m)

custom_css = """
<style>
    /* 1. Ẩn khung trắng nội dung */
    .leaflet-popup-content-wrapper {
        display: none !important;
        opacity: 0 !important;
    }

    /* 2. Ẩn mũi nhọn phía dưới */
    .leaflet-popup-tip {
        display: none !important;
        opacity: 0 !important;
    }

    /* 3. Ẩn bóng đổ */
    .leaflet-popup-shadow {
        display: none !important;
    }

    /* 4. Đảm bảo container không chặn chuột */
    .leaflet-popup {
        pointer-events: none !important;
    }
</style>
"""
m.get_root().html.add_child(Element(custom_css))

# Lấy dữ liệu tương tác từ bản đồ
map_data = st_folium(
    m,
    height=1100,
    use_container_width=True,
    returned_objects=[
        "last_clicked",
        "last_object_clicked_popup"
    ]
)

if map_data:
    current_click = map_data.get("last_clicked")
    current_popup = map_data.get("last_object_clicked_popup")

    print("====== CLICK DEBUG ======")
    print("current_click:", current_click)
    print("current_popup:", current_popup)
    print("last_processed_click:", st.session_state.last_processed_click)
    print("last_processed_popup:", st.session_state.last_processed_popup)

    # CASE 1: CLICK MAP (ƯU TIÊN)
    if current_click is not None and current_click != st.session_state.last_processed_click:
        print("➡️ CASE: CLICK MAP")

        st.session_state.last_processed_click = current_click
        st.session_state.last_processed_popup = None  # 🔥 reset popup

        show_add_dialog(
            current_click["lat"],
            current_click["lng"]
        )

    # CASE 2: CLICK MARKER
    elif current_popup is not None and current_popup != st.session_state.last_processed_popup:
        print("➡️ CASE: CLICK MARKER")

        st.session_state.last_processed_popup = current_popup
        st.session_state.last_processed_click = None  # optional

        try:
            idx = int(current_popup) - 1
            show_info_dialog(idx)
        except Exception as e:
            print("❌ Lỗi popup:", e)

    print("=========================")