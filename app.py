import streamlit as st
import cv2
import numpy as np
import os
import time
import threading
import re

# Apple Silicon cihazlarda MPS üzerinde desteklenmeyen tekil bir işlem çıkarsa
# PyTorch'un güvenli biçimde CPU'ya düşmesine izin verir. Windows/Linux'ta etkisizdir.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from datetime import datetime
from collections import deque
from ultralytics import YOLO

# ============================================================
# 1. SAYFA AYARLARI
# ============================================================

st.set_page_config(
    page_title="AKILLI İSG VE KKD DENETİM SİSTEMİ",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. ÖZEL TEMA VE CSS
# ============================================================

st.markdown("""
<style>
.stApp {
    background-color: #f8f9fa;
}

[data-testid="stMetric"] {
    background-color: #1a1d24 !important;
    border: 2px solid #2ea043 !important;
    border-radius: 10px !important;
    padding: 12px 15px !important;
}

[data-testid="stMetricLabel"] {
    color: #8b949e !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 1.4rem !important;
    font-weight: bold !important;
}

[data-testid="stMetricDelta"] {
    color: #3fb950 !important;
}

h1, h2, h3 {
    color: #1f2328;
}

section[data-testid="stSidebar"] {
    background-color: #f0f2f5;
    border-right: 1px solid #d0d7de;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. KLASÖR VE SESSION STATE
# ============================================================

SAVE_DIR = "ihlal_kayitlari"
os.makedirs(SAVE_DIR, exist_ok=True)

if "running" not in st.session_state:
    st.session_state.running = False

# Her ihlal türünü ayrı ayrı 5 kare boyunca izliyoruz.
if "violation_votes" not in st.session_state:
    st.session_state.violation_votes = {
        "YELEK_YOK": deque(maxlen=5),
        "BARET_YOK": deque(maxlen=5),
        "AYAKKABI_YOK": deque(maxlen=5),
    }

if "last_snapshot_time" not in st.session_state:
    st.session_state.last_snapshot_time = 0

if "violation_count" not in st.session_state:
    st.session_state.violation_count = 0

# Pozitif PPE tespiti birkaç kare kaçırsa bile anlık yanlış karar vermemek için
# kişinin gövdesinde "ekipman görünmedi" durumunu kısa süreli takip ederiz.
if "ppe_absence_history" not in st.session_state:
    st.session_state.ppe_absence_history = {
        "vest": deque(maxlen=7),
        "helmet": deque(maxlen=7),
    }

# Yelek tespiti birkaç kareliğine kaybolduğunda tek bir NO-VEST tahminiyle
# yanlış ihlal üretmemek için son pozitif yelek gözlemlerini kısa süre tutarız.
# Bu koruma yalnızca tek kişi varken kullanılır; çoklu kişide ID takibi olmadığı
# için bir kişinin yeleği diğer kişiyi yanlışlıkla korumamalıdır.
if "vest_positive_memory" not in st.session_state:
    st.session_state.vest_positive_memory = deque(maxlen=5)

# Güçlü NO-VEST tahminlerini kısa süreli ayrı takip ederiz. Böylece tek bir
# yanlış negatif kare ihlal üretmez; gerçek yeleksizlikte ise karar gereksiz
# yere uzun süre beklemez.
if "vest_negative_memory" not in st.session_state:
    st.session_state.vest_negative_memory = deque(maxlen=3)


# ============================================================
# 4. DONANIM / PERFORMANS AYARLARI
# ============================================================

def select_inference_device():
    """CUDA -> Apple MPS -> CPU sırasıyla en uygun aygıtı otomatik seçer."""
    if torch.cuda.is_available():
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        return "cuda", "NVIDIA CUDA"

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps", "Apple Metal (MPS)"

    return "cpu", "CPU"


INFERENCE_DEVICE, DEVICE_LABEL = select_inference_device()


def get_performance_profile(mode, device):
    """Farklı bilgisayarlarda güvenli ve taşınabilir performans profili döndürür."""
    profiles = {
        "Kalite": {
            "imgsz": 640,
            "camera_width": 1280,
            "camera_height": 720,
        },
        "Dengeli": {
            "imgsz": 512,
            "camera_width": 960,
            "camera_height": 540,
        },
        "Hızlı": {
            "imgsz": 416,
            "camera_width": 854,
            "camera_height": 480,
        },
    }

    if mode in profiles:
        return profiles[mode]

    # Otomatik mod: güçlü NVIDIA GPU'da kalite, Apple GPU'da dengeli,
    # yalnızca CPU bulunan bilgisayarda hızlı profil.
    if device == "cuda":
        return profiles["Kalite"]
    if device == "mps":
        return profiles["Dengeli"]
    return profiles["Hızlı"]


# ============================================================
# 5. MODEL YÜKLEME
# ============================================================

@st.cache_resource
def load_models():
    ppe_model = YOLO("best.pt")
    person_model = YOLO("yolov8n.pt")
    return ppe_model, person_model


# ============================================================
# 6. YARDIMCI FONKSİYONLAR
# ============================================================

def normalize_label(label):
    return (
        str(label)
        .lower()
        .replace("-", " ")
        .replace("_", " ")
        .replace("/", " ")
        .strip()
    )


def get_model_labels(model):
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        values = names.values()
    else:
        values = names
    return {normalize_label(x) for x in values}


def save_violation(frame, violation_types):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    violation_name = "_".join(violation_types) if violation_types else "KKD"
    filename = f"ihlal_{violation_name}_{timestamp}.jpg"
    filepath = os.path.join(SAVE_DIR, filename)

    frame_to_save = frame.copy()
    saved_ok = cv2.imwrite(filepath, frame_to_save)

    if not saved_ok:
        raise RuntimeError(f"İhlal görüntüsü kaydedilemedi: {filepath}")

    return filepath, timestamp


def point_inside_box(cx, cy, box):
    x1, y1, x2, y2 = box
    return x1 <= cx <= x2 and y1 <= cy <= y2


def box_area(box):
    x1, y1, x2, y2 = box
    return max(1, x2 - x1) * max(1, y2 - y1)


def overlap_area(box1, box2):
    x1, y1, x2, y2 = box1
    a1, b1, a2, b2 = box2

    ix1 = max(x1, a1)
    iy1 = max(y1, b1)
    ix2 = min(x2, a2)
    iy2 = min(y2, b2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0

    return (ix2 - ix1) * (iy2 - iy1)


def box_iou(box1, box2):
    inter = overlap_area(box1, box2)
    union = box_area(box1) + box_area(box2) - inter
    return inter / max(1, union)


def clamp_box(box, frame_w, frame_h):
    x1, y1, x2, y2 = box
    x1 = max(0, min(frame_w - 1, int(x1)))
    y1 = max(0, min(frame_h - 1, int(y1)))
    x2 = max(0, min(frame_w - 1, int(x2)))
    y2 = max(0, min(frame_h - 1, int(y2)))
    return [x1, y1, x2, y2]


def expand_box(box, frame_w, frame_h, pad_ratio=0.08):
    x1, y1, x2, y2 = box
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)

    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)

    return clamp_box(
        [x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y],
        frame_w,
        frame_h,
    )


def filter_person_detections(candidates, frame_w, frame_h):
    """Küçük/yanlış personel tespitlerini ve tekrar kutularını azaltır."""
    frame_area = max(1, frame_w * frame_h)
    filtered = []

    for person in candidates:
        x1, y1, x2, y2 = person["box"]
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)

        area_ratio = (w * h) / frame_area
        aspect_ratio = h / w

        if area_ratio < 0.015:
            continue

        if area_ratio < 0.10 and person["score"] < 0.40:
            continue

        if area_ratio < 0.07 and aspect_ratio < 1.20:
            continue

        filtered.append(person)

    filtered.sort(key=lambda p: p["score"], reverse=True)

    kept = []
    for person in filtered:
        if any(box_iou(person["box"], x["box"]) >= 0.50 for x in kept):
            continue
        kept.append(person)

    return kept


def determine_posture(person_box, frame_h, frame_w):
    """
    Pose modeli olmadan yalnızca güçlü 'ayakta' kanıtı varsa AYAKTA der.
    Emin olunmayan/kısmi görünümde oturan-kısmi kabul edilir; böylece
    görünmeyen ayaklardan yanlış ayakkabı ihlali üretilmez.
    """
    x1, y1, x2, y2 = person_box
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)

    aspect_ratio = h / w
    height_ratio = h / max(1, frame_h)
    reaches_lower_frame = y2 >= frame_h * 0.80

    strong_standing = (
        aspect_ratio >= 1.55
        and height_ratio >= 0.42
        and reaches_lower_frame
    )

    return strong_standing


def feet_are_visible(person_box, frame_h):
    """
    Ayakkabı kontrolü için kişinin alt kısmının kadrajda gerçekten bulunup
    bulunmadığını kontrol eder. Kutu alt kenarda kesiliyorsa ayakkabı kararı verilmez.
    """
    _, _, _, y2 = person_box
    # Kişi kutusunun altı kadrajın çok dışına/kenarına dayanıyorsa ayaklar
    # kesilmiş olabilir. Bir miktar tolerans bırakıyoruz.
    return y2 <= frame_h * 0.985


def check_work_boots_fallback(person_crop, shoe_sensitivity):
    """
    DENEYSEL fallback.
    Bu gerçek 'iş ayakkabısı' sınıflandırması değildir. Modelde shoe/boot
    sınıfları yoksa ancak kullanıcı özellikle açarsa çalışır.
    """
    if person_crop.size == 0:
        return None, 0.0

    h, w = person_crop.shape[:2]
    if h < 80 or w < 30:
        return None, 0.0

    feet_area = person_crop[int(h * 0.80):h, :]
    if feet_area.size == 0:
        return None, 0.0

    gray = cv2.cvtColor(feet_area, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, 90, 255, cv2.THRESH_BINARY_INV)

    kernel = np.ones((3, 3), np.uint8)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, kernel)

    dark_ratio = (
        cv2.countNonZero(dark_mask)
        / max(1, feet_area.shape[0] * feet_area.shape[1])
    )

    required_ratio = 0.08 + (shoe_sensitivity * 0.18)
    return dark_ratio >= required_ratio, dark_ratio


def canonical_ppe_type(label):
    """Farklı veri setlerindeki sınıf adlarını ortak isimlere çevirir."""
    lbl = normalize_label(label)

    positive_vest = {
        "safety vest", "vest", "reflective vest", "high visibility vest",
        "high vis vest", "hi vis vest"
    }
    negative_vest = {
        "no safety vest", "no vest", "novest", "without vest",
        "no reflective vest"
    }

    positive_helmet = {
        "hardhat", "hard hat", "helmet", "safety helmet"
    }
    negative_helmet = {
        "no hardhat", "no hard hat", "no helmet", "nohat",
        "without helmet"
    }

    positive_shoe = {
        "safety shoe", "safety shoes", "work boot", "work boots",
        "safety boot", "safety boots", "boots", "shoe", "shoes"
    }
    negative_shoe = {
        "no safety shoe", "no safety shoes", "no work boot",
        "no work boots", "no boots", "no shoe", "no shoes",
        "without shoes"
    }

    if lbl in positive_vest:
        return "vest_yes"
    if lbl in negative_vest:
        return "vest_no"
    if lbl in positive_helmet:
        return "helmet_yes"
    if lbl in negative_helmet:
        return "helmet_no"
    if lbl in positive_shoe:
        return "shoe_yes"
    if lbl in negative_shoe:
        return "shoe_no"

    return None


def new_person_state(box, score):
    return {
        "box": box,
        "score": score,

        "vest_yes": 0.0,
        "vest_no": 0.0,

        "helmet_yes": 0.0,
        "helmet_no": 0.0,

        "shoe_yes": 0.0,
        "shoe_no": 0.0,
    }


def add_ppe_evidence(person, evidence_type, score):
    if evidence_type is None:
        return
    person[evidence_type] = max(person[evidence_type], float(score))


def assign_item_to_person(item, people):
    """
    PPE nesnesini en uygun kişiye atar.
    Sadece merkez noktası yerine PPE kutusunun kişi içinde kalma oranını da kullanır.
    """
    ix1, iy1, ix2, iy2 = item["box"]
    center_x = (ix1 + ix2) / 2
    center_y = (iy1 + iy2) / 2
    item_area = box_area(item["box"])

    best_person = None
    best_score = 0.0

    for person in people:
        p_box = person["box"]

        inter = overlap_area(item["box"], p_box)
        containment = inter / max(1, item_area)
        center_inside = point_inside_box(center_x, center_y, p_box)

        # PPE nesnesinin büyük kısmı kişiye ait olmalı.
        if not center_inside and containment < 0.45:
            continue

        association_score = containment + (0.25 if center_inside else 0.0)

        if association_score > best_score:
            best_score = association_score
            best_person = person

    return best_person


def decide_presence(positive_score, negative_score, threshold, margin=0.06):
    """
    Üç durum döndürür:
      True  -> ekipman VAR
      False -> ekipman YOK
      None  -> model kararsız / yeterli kanıt yok

    Kritik değişiklik: "VAR tespit edilmedi" artık otomatik olarak "YOK" değildir.
    """
    pos_ok = positive_score >= threshold
    neg_ok = negative_score >= threshold

    if pos_ok and not neg_ok:
        return True

    if neg_ok and not pos_ok:
        return False

    if pos_ok and neg_ok:
        if positive_score >= negative_score + margin:
            return True
        if negative_score >= positive_score + margin:
            return False
        return None

    return None


def torso_is_visible(person_box, frame_w, frame_h):
    """
    Yelek kararı verebilmek için kişinin gövdesinin yeterince görünür olup
    olmadığını kontrol eder. Kişinin sadece başı/çok küçük kısmı görünüyorsa
    'yelek yok' sonucu üretmeyiz.
    """
    x1, y1, x2, y2 = person_box
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)

    area_ratio = (w * h) / max(1, frame_w * frame_h)
    height_ratio = h / max(1, frame_h)

    # Gövdeyi değerlendirmek için kişi yeterince büyük olmalı.
    return area_ratio >= 0.055 and height_ratio >= 0.30


def hybrid_presence_decision(
    positive_score,
    negative_score,
    threshold,
    visible_for_check,
    absence_history_key,
    margin=0.06,
):
    """
    Hibrit karar:
    - Pozitif sınıf güçlü ise VAR.
    - Negatif sınıf güçlü ise YOK.
    - İkisi çelişiyorsa skor farkına bak.
    - İkisi de yoksa, ancak ilgili vücut bölgesi net görünüyorsa ve pozitif
      tespit art arda yeterince kare gelmediyse YOK kabul et.
    - Görüntü yetersizse None (kararsız).

    Bu mantık, "bir kare vest kaçtı => yelek yok" hatasını engellerken,
    gerçek yeleksizlikte model NO-VEST sınıfını kaçırsa bile karar verebilir.
    """
    pos_ok = positive_score >= threshold
    neg_ok = negative_score >= threshold

    if pos_ok and not neg_ok:
        st.session_state.ppe_absence_history[absence_history_key].clear()
        return True

    if neg_ok and not pos_ok:
        st.session_state.ppe_absence_history[absence_history_key].append(True)
        return False

    if pos_ok and neg_ok:
        if positive_score >= negative_score + margin:
            st.session_state.ppe_absence_history[absence_history_key].clear()
            return True
        if negative_score >= positive_score + margin:
            st.session_state.ppe_absence_history[absence_history_key].append(True)
            return False

        # Çelişkili güçlü tespit: kararsız.
        st.session_state.ppe_absence_history[absence_history_key].clear()
        return None

    if not visible_for_check:
        st.session_state.ppe_absence_history[absence_history_key].clear()
        return None

    # Bölge net görünürken pozitif ekipman tespiti gelmediyse "yok" yönünde oy.
    hist = st.session_state.ppe_absence_history[absence_history_key]
    hist.append(True)

    # En az 5 gözlem ve bunların en az 4'ünde ekipman görünmediyse eksik say.
    if len(hist) >= 5 and sum(hist) >= 4:
        return False

    return None



def decide_vest_state(
    positive_score,
    negative_score,
    threshold,
    visible_for_check,
    use_absence_fallback=True,
    use_positive_memory=True,
):
    """
    Dengeli yelek karar mekanizması.

    Tek kişi:
    - Safety Vest pozitif tespiti önceliklidir.
    - Yakın pozitif hafıza kısa süreli NO-VEST sapmalarını bastırır.
    - Güçlü NO-VEST iki ardışık analizde doğrulanır.
    - Sınıf tespiti yoksa görünür gövdede kontrollü absence fallback kullanılabilir.

    Çoklu kişi:
    - Kişi kimliği/tracking olmadığı için global yelek hafızası kullanılmaz.
    - Her kişi yalnızca kendi mevcut karedeki PPE skorlarıyla değerlendirilir.
    - Güçlü NO-VEST mevcut karede ihlal adayı yapar; nihai alarmı
      update_temporal_votes birkaç analiz karesi boyunca ayrıca doğrular.
    """
    pos_ok = positive_score >= threshold
    neg_ok = negative_score >= threshold

    # NO-VEST için sıradan eşikten daha güçlü bir kanıt isteriz.
    # vest_conf=0.15 iken pratik minimum 0.28 olur.
    strong_negative_threshold = max(0.28, threshold + 0.10)
    neg_strong = negative_score >= strong_negative_threshold

    # Bu iki parametrenin False olması analyze_frame içinde çoklu kişi modunu gösterir.
    multi_person_mode = (not use_absence_fallback) and (not use_positive_memory)

    absence_hist = st.session_state.ppe_absence_history["vest"]
    neg_memory = st.session_state.vest_negative_memory

    recent_positive = False
    if use_positive_memory:
        positive_memory = st.session_state.vest_positive_memory
        positive_memory.append(bool(pos_ok))
        # Son 3 analiz karesinde yelek gerçekten görülmüşse kısa koruma uygula.
        recent_positive = any(list(positive_memory)[-3:])

    # 1) Bu karede gerçek Safety Vest tespiti varsa yelek VAR.
    if pos_ok:
        # Hafıza yalnızca tek kişide anlamlıdır.
        if not multi_person_mode:
            absence_hist.clear()
            neg_memory.clear()

        # Aynı karede NO-VEST çok aşırı baskınsa güvenli tarafta kararsız kal.
        # Normal küçük skor farklarında pozitif yelek önceliklidir.
        if neg_ok and negative_score >= positive_score + 0.35:
            return None

        return True

    # 2) Gövde görünmüyorsa yelek kararı verme.
    if not visible_for_check:
        if not multi_person_mode:
            absence_hist.clear()
            neg_memory.clear()
        return None

    # 3) ÇOKLU KİŞİ MODU
    # Global vest_negative_memory kullanmak burada hatalı olur; çünkü kişi A'nın
    # negatif tahmini kişi B'nin tahminiyle birleşip iki ardışık gözlem sanılabilir.
    # Bu yüzden kişiyi yalnızca mevcut karedeki güçlü explicit NO-VEST kanıtıyla
    # ihlal adayı yapıyoruz. Nihai kırmızı alarm yine 3 ardışık analiz gözlemiyle
    # update_temporal_votes içinde doğrulanır.
    if multi_person_mode:
        if neg_strong:
            return False
        return None

    # 4) TEK KİŞİ - güçlü explicit NO-VEST tespiti.
    if neg_strong:
        neg_memory.append(True)

        # Yelek az önce görülmüşse tek negatif kareyi bastır. Ancak iki ardışık
        # güçlü NO-VEST gelirse, kişi yeleği gerçekten çıkarmış olabilir.
        if recent_positive and not (
            len(neg_memory) >= 2
            and sum(list(neg_memory)[-2:]) == 2
        ):
            absence_hist.clear()
            return None

        # İki ardışık güçlü NO-VEST, gerçek yeleksizliği hızlı doğrular.
        if (
            len(neg_memory) >= 2
            and sum(list(neg_memory)[-2:]) == 2
        ):
            absence_hist.append(True)
            return False

        return None

    # Güçlü negatif yoksa ardışık negatif seri bozulur.
    neg_memory.clear()

    # 5) Zayıf NO-VEST varsa bunu tek başına ihlal kabul etme.
    if neg_ok:
        return None

    # 6) Yakın geçmişte yelek görülmüşse sınıfsız birkaç kareyi tolere et.
    if recent_positive:
        absence_hist.clear()
        return None

    # 7) Tek kişi + gövde net + hiçbir yelek sınıfı görünmüyor.
    if not use_absence_fallback:
        return None

    absence_hist.append(True)

    if len(absence_hist) >= 5 and sum(absence_hist) >= 4:
        return False

    return None

def detect_ppe_on_image(
    image,
    ppe_model,
    base_conf,
    inference_device,
    inference_imgsz,
):
    result = ppe_model.predict(
        image,
        conf=base_conf,
        imgsz=inference_imgsz,
        device=inference_device,
        half=(inference_device == "cuda"),
        verbose=False
    )[0]

    items = []

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        label = normalize_label(result.names[class_id])

        if label == "person":
            continue

        coords = list(map(int, box.xyxy[0].tolist()))
        evidence_type = canonical_ppe_type(label)

        if evidence_type is not None:
            items.append({
                "label": label,
                "type": evidence_type,
                "box": coords,
                "score": score
            })

    return items


def update_temporal_votes(current_missing):
    """
    Nihai alarm için kısa zamansal doğrulama uygular.

    YELEK_YOK: 3 ardışık doğrulanmış ihlal gözleminde alarm.
    Diğer ihlaller: mevcut 3 ardışık kare davranışı korunur.

    Böylece yelek false-positive'leri filtrelenir fakat V3'teki gibi gerçek
    yeleksizlikte gereksiz uzun bekleme oluşmaz.
    """
    stable_missing = []

    for key, history in st.session_state.violation_votes.items():
        is_missing_now = key in current_missing
        history.append(is_missing_now)

        if not is_missing_now:
            if key in ("YELEK_YOK", "BARET_YOK"):
                history.clear()
            continue

        if key == "YELEK_YOK":
            # En az 3 mevcut ihlal gözlemi isteriz. Deque 5 karelik olduğu için
            # kısa bir false-positive sıçraması alarm üretmez.
            if len(history) >= 3 and sum(history) >= 3:
                stable_missing.append(key)
        else:
            if len(history) >= 3 and sum(history) >= 3:
                stable_missing.append(key)

    return stable_missing

def crop_evidence(frame, box):
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = expand_box(box, frame_w, frame_h, pad_ratio=0.10)
    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return frame.copy()

    return crop.copy()


# ============================================================
# 6. GÖRÜNTÜ ANALİZİ
# ============================================================

def analyze_frame(
    frame,
    ppe_model,
    person_model,
    general_conf,
    vest_conf,
    helmet_conf,
    shoe_conf,
    inference_device,
    inference_imgsz,
    experimental_shoe_fallback=False,
):
    frame_h, frame_w = frame.shape[:2]

    # --------------------------------------------------------
    # A) PERSON TESPİTİ
    # --------------------------------------------------------

    person_results = person_model.predict(
        frame,
        conf=max(0.10, general_conf),
        imgsz=inference_imgsz,
        classes=[0],
        device=inference_device,
        half=(inference_device == "cuda"),
        verbose=False
    )[0]

    person_candidates = []

    for box in person_results.boxes:
        score = float(box.conf[0].item())
        coords = clamp_box(
            list(map(int, box.xyxy[0].tolist())),
            frame_w,
            frame_h
        )
        person_candidates.append(new_person_state(coords, score))

    people = filter_person_detections(
        person_candidates,
        frame_w,
        frame_h
    )

    stats = {
        "people": len(people),
        "vest": 0,
        "no_vest": 0,
        "vest_unknown": 0,
        "helmet": 0,
        "no_helmet": 0,
        "helmet_unknown": 0,
        "boots": 0,
        "no_boots": 0,
        "shoe_unknown": 0,
        "standing": 0,
        "seated": 0,
    }

    if len(people) == 0:
        # Kadraj boşaldığında önceki kişinin yelek hafızasını yeni kişiye taşımayız.
        st.session_state.ppe_absence_history["vest"].clear()
        st.session_state.vest_positive_memory.clear()
        st.session_state.vest_negative_memory.clear()
        stable_missing = update_temporal_votes(set())

        status_text = "PERSONEL TESPIT EDILEMEDI"
        status_color = (0, 165, 255)

        cv2.rectangle(frame, (20, 20), (690, 72), status_color, -1)
        cv2.putText(
            frame,
            status_text,
            (35, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2
        )

        return frame, False, [], stats, frame.copy(), set()

    # --------------------------------------------------------
    # B) PPE TESPİTİ - TAM KARE
    # --------------------------------------------------------

    ppe_base_conf = max(
        0.06,
        min(general_conf, vest_conf, helmet_conf, shoe_conf)
    )

    full_items = detect_ppe_on_image(
        frame,
        ppe_model,
        ppe_base_conf,
        inference_device,
        inference_imgsz,
    )

    for item in full_items:
        person = assign_item_to_person(item, people)

        if person is not None:
            add_ppe_evidence(
                person,
                item["type"],
                item["score"]
            )

    # --------------------------------------------------------
    # C) PPE TESPİTİ - KİŞİ CROP İKİNCİ GEÇİŞ
    # --------------------------------------------------------
    # Özellikle yelek/baret küçük kaldığında tüm karede kaçan tespitleri
    # kişi crop'unda tekrar arıyoruz.

    for person in people:
        px1, py1, px2, py2 = person["box"]

        crop = frame[py1:py2, px1:px2]
        if crop.size == 0:
            continue

        crop_items = detect_ppe_on_image(
            crop,
            ppe_model,
            max(0.06, ppe_base_conf * 0.90),
            inference_device,
            inference_imgsz,
        )

        crop_h, crop_w = crop.shape[:2]

        for item in crop_items:
            ix1, iy1, ix2, iy2 = item["box"]

            # Crop içindeki kutunun merkezi mantıklı bir bölgede olmalı.
            cx = (ix1 + ix2) / 2
            cy = (iy1 + iy2) / 2

            # Çok taşan/garip nesneleri filtrele.
            if not (0 <= cx <= crop_w and 0 <= cy <= crop_h):
                continue

            add_ppe_evidence(
                person,
                item["type"],
                item["score"]
            )

    # Modelin ayakkabı sınıfı desteğini çalışma anında tespit et.
    labels = get_model_labels(ppe_model)
    shoe_supported = any(
        canonical_ppe_type(lbl) in {"shoe_yes", "shoe_no"}
        for lbl in labels
    )

    # Çoklu kişi moduna geçildiğinde tek kişiden kalmış global yelek hafızalarını
    # temizle. Böylece tekrar tek kişiye dönüldüğünde eski kişinin geçmişi taşınmaz.
    if len(people) != 1:
        st.session_state.ppe_absence_history["vest"].clear()
        st.session_state.vest_positive_memory.clear()
        st.session_state.vest_negative_memory.clear()

    current_missing = set()
    violating_people = []
    current_confirmed_present = set()

    # --------------------------------------------------------
    # D) KİŞİ BAZLI KARAR
    # --------------------------------------------------------

    for person in people:
        px1, py1, px2, py2 = person["box"]

        is_standing = determine_posture(
            person["box"],
            frame_h,
            frame_w
        )

        if is_standing:
            stats["standing"] += 1
        else:
            stats["seated"] += 1

        # YELEK - oturan + ayakta
        vest_state = decide_vest_state(
            person["vest_yes"],
            person["vest_no"],
            vest_conf,
            torso_is_visible(person["box"], frame_w, frame_h),
            use_absence_fallback=(len(people) == 1),
            use_positive_memory=(len(people) == 1),
        )

        if vest_state is True:
            stats["vest"] += 1
            current_confirmed_present.add("YELEK")
        elif vest_state is False:
            stats["no_vest"] += 1
        else:
            stats["vest_unknown"] += 1

        # BARET - yalnızca güçlü ayakta kanıtı olan kişide
        if is_standing:
            if len(people) == 1:
                helmet_state = hybrid_presence_decision(
                    person["helmet_yes"],
                    person["helmet_no"],
                    helmet_conf,
                    True,
                    "helmet",
                )
            else:
                # Çoklu kişide ID tracking olmadığı için global geçmiş
                # kullanılmaz; yalnızca bu karedeki gerçek sınıf kanıtına bakılır.
                helmet_state = decide_presence(
                    person["helmet_yes"],
                    person["helmet_no"],
                    helmet_conf,
                    margin=0.10,
                )

            if helmet_state is True:
                stats["helmet"] += 1
                current_confirmed_present.add("BARET")
            elif helmet_state is False:
                stats["no_helmet"] += 1
            else:
                stats["helmet_unknown"] += 1
        else:
            helmet_state = None

        # AYAKKABI - yalnızca ayakta + ayak bölgesi görünürken
        shoe_state = None
        shoe_score = 0.0

        if is_standing and feet_are_visible(person["box"], frame_h):

            if shoe_supported:
                shoe_state = decide_presence(
                    person["shoe_yes"],
                    person["shoe_no"],
                    shoe_conf
                )

            elif experimental_shoe_fallback:
                person_crop = frame[py1:py2, px1:px2]
                shoe_state, shoe_score = check_work_boots_fallback(
                    person_crop,
                    shoe_conf
                )

            if shoe_state is True:
                stats["boots"] += 1
            elif shoe_state is False:
                stats["no_boots"] += 1
            else:
                stats["shoe_unknown"] += 1

        elif is_standing:
            stats["shoe_unknown"] += 1

        # Bu kişideki doğrulanmış ihlaller
        person_missing = []

        if vest_state is False:
            person_missing.append("YELEK")
            current_missing.add("YELEK_YOK")

        if is_standing and helmet_state is False:
            person_missing.append("BARET")
            current_missing.add("BARET_YOK")

        if is_standing and shoe_state is False:
            person_missing.append("AYAKKABI")
            current_missing.add("AYAKKABI_YOK")

        # Görsel etiket
        if person_missing:
            color = (0, 0, 255)
            violating_people.append(person)

            posture_text = "AYAKTA" if is_standing else "OTURAN/KISMI"
            label_text = (
                f"IHLAL [{posture_text}]: "
                + ", ".join(person_missing)
                + " YOK"
            )

        else:
            # Kararsızlık varsa yeşil 'KKD TAM' demiyoruz.
            unknown_parts = []

            if vest_state is None:
                unknown_parts.append("YELEK?")

            if is_standing and helmet_state is None:
                unknown_parts.append("BARET?")

            if is_standing and shoe_state is None:
                unknown_parts.append("AYAKKABI?")

            if unknown_parts:
                color = (0, 165, 255)
                posture_text = "AYAKTA" if is_standing else "OTURAN/KISMI"
                label_text = (
                    f"KONTROL [{posture_text}]: "
                    + ", ".join(unknown_parts)
                )
            else:
                color = (0, 180, 0)

                if is_standing:
                    label_text = "GUVENLI [AYAKTA]: KONTROL TAM"
                else:
                    label_text = "GUVENLI [OTURAN/KISMI]: YELEK VAR"

        cv2.rectangle(
            frame,
            (px1, py1),
            (px2, py2),
            color,
            3
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness = 2

        (tw, th), _ = cv2.getTextSize(
            label_text,
            font,
            font_scale,
            thickness
        )

        label_y1 = max(0, py1 - th - 12)

        cv2.rectangle(
            frame,
            (px1, label_y1),
            (min(frame_w - 1, px1 + tw + 10), py1),
            color,
            -1
        )

        cv2.putText(
            frame,
            label_text,
            (px1 + 5, max(18, py1 - 7)),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )

    # --------------------------------------------------------
    # E) HER İHLAL TÜRÜ İÇİN 3/5 ZAMANSAL DOĞRULAMA
    # --------------------------------------------------------

    # Ek emniyet: tek kişilik karede Safety Vest açıkça doğrulandıysa,
    # aynı kare hiçbir koşulda YELEK_YOK alarmı taşımasın.
    if len(people) == 1 and "YELEK" in current_confirmed_present:
        current_missing.discard("YELEK_YOK")

    if "YELEK" in current_confirmed_present and "YELEK_YOK" not in current_missing:
        st.session_state.violation_votes["YELEK_YOK"].clear()
        st.session_state.ppe_absence_history["vest"].clear()

    if "BARET" in current_confirmed_present and "BARET_YOK" not in current_missing:
        st.session_state.violation_votes["BARET_YOK"].clear()
        st.session_state.ppe_absence_history["helmet"].clear()

    stable_missing = update_temporal_votes(current_missing)
    stable_violation = len(stable_missing) > 0

    # --------------------------------------------------------
    # F) ÜST DURUM BANDI
    # --------------------------------------------------------

    if stable_violation:
        short_missing = ", ".join(
            x.replace("_YOK", "")
            for x in stable_missing
        )

        status_text = f"KKD UYGUNSUZLUGU: {short_missing} YOK"
        status_color = (0, 0, 255)

    elif current_missing:
        status_text = "KKD IHLALI DOGRULANIYOR..."
        status_color = (0, 165, 255)

    else:
        unknown_total = (
            stats["vest_unknown"]
            + stats["helmet_unknown"]
            + stats["shoe_unknown"]
        )

        if unknown_total > 0:
            status_text = "KKD KONTROLU DEVAM EDIYOR..."
            status_color = (0, 165, 255)
        else:
            status_text = "SISTEM NORMAL"
            status_color = (0, 150, 0)

    cv2.rectangle(
        frame,
        (20, 20),
        (min(frame_w - 20, 970), 72),
        status_color,
        -1
    )

    cv2.putText(
        frame,
        status_text,
        (35, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.66,
        (255, 255, 255),
        2
    )

    # İhlal kanıtında mümkünse yalnızca ihlali yapan kişiyi kaydet.
    if violating_people:
        evidence_frame = crop_evidence(
            frame,
            violating_people[0]["box"]
        )
    else:
        evidence_frame = frame.copy()

    return (
        frame,
        stable_violation,
        stable_missing,
        stats,
        evidence_frame,
        current_missing
    )

# ============================================================
# 8. DÜŞÜK GECİKMELİ KAMERA OKUYUCU
# ============================================================

class LatestFrameCamera:
    """
    Kamerayı ayrı bir thread'de sürekli okur ve yalnızca en güncel kareyi tutar.

    Böylece YOLO analizi kameranın FPS'inden yavaş kaldığında eski kareler kuyrukta
    birikmez. Özellikle RTSP/IP kamerada saniyelerce geriden gelme problemini azaltır.
    """

    def __init__(self, source, width=None, height=None):
        self.capture = cv2.VideoCapture(source)
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_ok = False
        self.frame_id = 0
        self.stopped = False
        self.thread = None

        # Destekleyen backend'lerde OpenCV tamponunu minimumda tut.
        try:
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if width:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        if height:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    def is_opened(self):
        return self.capture.isOpened()

    def start(self):
        if not self.is_opened():
            return self

        self.thread = threading.Thread(
            target=self._reader_loop,
            daemon=True,
            name="isg-camera-reader",
        )
        self.thread.start()
        return self

    def _reader_loop(self):
        while not self.stopped:
            ok, frame = self.capture.read()

            if not ok or frame is None:
                time.sleep(0.01)
                continue

            with self.lock:
                self.latest_ok = True
                self.latest_frame = frame
                self.frame_id += 1

    def read_latest(self):
        with self.lock:
            if not self.latest_ok or self.latest_frame is None:
                return False, None, -1
            return True, self.latest_frame.copy(), self.frame_id

    def stop(self):
        self.stopped = True

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=0.8)

        self.capture.release()



# ============================================================
# 9. İHLAL KAYITLARI DASHBOARD YARDIMCILARI
# ============================================================

def parse_violation_record(file_name):
    """
    ihlal_YELEK_YOK_2026-08-25_14-46-37.jpg gibi kayıt adlarından
    ihlal türü, tarih ve saat bilgisini çıkarır.
    """
    file_path = os.path.join(SAVE_DIR, file_name)

    match = re.match(
        r"^ihlal_(.+)_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})\.(jpg|jpeg|png)$",
        file_name,
        flags=re.IGNORECASE,
    )

    if match:
        raw_type = match.group(1)
        date_iso = match.group(2)
        time_file = match.group(3)

        try:
            dt = datetime.strptime(
                f"{date_iso}_{time_file}",
                "%Y-%m-%d_%H-%M-%S"
            )
        except ValueError:
            dt = datetime.fromtimestamp(os.path.getmtime(file_path))
    else:
        raw_type = "KKD"
        dt = datetime.fromtimestamp(os.path.getmtime(file_path))

    detected_types = []
    raw_upper = raw_type.upper()

    if "YELEK_YOK" in raw_upper:
        detected_types.append("Yelek Yok")
    if "BARET_YOK" in raw_upper:
        detected_types.append("Baret Yok")
    if "AYAKKABI_YOK" in raw_upper:
        detected_types.append("Ayakkabı Yok")

    if not detected_types:
        detected_types.append(
            raw_type.replace("_", " ").title()
        )

    return {
        "file_name": file_name,
        "file_path": file_path,
        "datetime": dt,
        "date_iso": dt.strftime("%Y-%m-%d"),
        "date_tr": dt.strftime("%d.%m.%Y"),
        "time": dt.strftime("%H:%M:%S"),
        "types": detected_types,
        "type_text": " + ".join(detected_types),
    }


def get_violation_records():
    records = []

    for file_name in os.listdir(SAVE_DIR):
        if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        try:
            records.append(parse_violation_record(file_name))
        except Exception:
            # Tek bir bozuk/eski dosya dashboard'un tamamını durdurmasın.
            continue

    records.sort(
        key=lambda record: record["datetime"],
        reverse=True
    )

    return records


def render_violation_dashboard():
    records = get_violation_records()

    st.title("📚 İhlal Kayıtları Dashboard")
    st.caption(
        "Kaydedilen KKD ihlallerini fotoğraf, ihlal türü, tarih ve saat bilgileriyle görüntüleyin."
    )

    st.divider()

    today_iso = datetime.now().strftime("%Y-%m-%d")
    today_count = sum(
        1 for record in records
        if record["date_iso"] == today_iso
    )

    vest_count = sum(
        1 for record in records
        if "Yelek Yok" in record["types"]
    )

    helmet_count = sum(
        1 for record in records
        if "Baret Yok" in record["types"]
    )

    metric_1, metric_2, metric_3, metric_4 = st.columns(4)

    with metric_1:
        st.metric(
            "📸 Toplam İhlal",
            len(records)
        )

    with metric_2:
        st.metric(
            "📅 Bugünkü Kayıt",
            today_count
        )

    with metric_3:
        st.metric(
            "🦺 Yelek İhlali",
            vest_count
        )

    with metric_4:
        st.metric(
            "⛑️ Baret İhlali",
            helmet_count
        )

    st.divider()

    if not records:
        st.info("Henüz kayıtlı ihlal görüntüsü bulunmuyor.")
        return

    filter_col_1, filter_col_2 = st.columns(2)

    all_types = sorted({
        violation_type
        for record in records
        for violation_type in record["types"]
    })

    with filter_col_1:
        selected_type = st.selectbox(
            "🚨 İhlal Türü",
            ["Tümü"] + all_types
        )

    available_dates = sorted(
        {record["date_iso"] for record in records},
        reverse=True
    )

    date_labels = {
        date_iso: datetime.strptime(
            date_iso,
            "%Y-%m-%d"
        ).strftime("%d.%m.%Y")
        for date_iso in available_dates
    }

    with filter_col_2:
        selected_date_label = st.selectbox(
            "📅 Tarih",
            ["Tüm Tarihler"]
            + [date_labels[x] for x in available_dates]
        )

    selected_date_iso = None
    if selected_date_label != "Tüm Tarihler":
        selected_date_iso = next(
            (
                date_iso
                for date_iso, label in date_labels.items()
                if label == selected_date_label
            ),
            None
        )

    filtered_records = []

    for record in records:
        if (
            selected_type != "Tümü"
            and selected_type not in record["types"]
        ):
            continue

        if (
            selected_date_iso is not None
            and record["date_iso"] != selected_date_iso
        ):
            continue

        filtered_records.append(record)

    st.caption(
        f"🔎 Gösterilen kayıt: {len(filtered_records)} / {len(records)}"
    )

    if records:
        latest = records[0]
        st.info(
            f"🕒 Son ihlal: **{latest['type_text']}** — "
            f"{latest['date_tr']} {latest['time']}"
        )

    if not filtered_records:
        st.warning("Seçilen filtrelere uygun ihlal kaydı bulunamadı.")
        return

    st.divider()

    # Üç sütunlu görsel kayıt kartları.
    for start_index in range(0, len(filtered_records), 3):
        row_records = filtered_records[
            start_index:start_index + 3
        ]
        columns = st.columns(3)

        for column, record in zip(columns, row_records):
            with column:
                st.image(
                    record["file_path"],
                    width="stretch"
                )

                st.markdown(
                    f"**🚨 {record['type_text']}**"
                )

                st.caption(
                    f"📅 {record['date_tr']}  •  "
                    f"🕒 {record['time']}"
                )

                with st.expander("Dosya bilgisi"):
                    st.code(record["file_name"])


# ============================================================
# 9. SOL MENÜ (KONTROL PANELİ)
# ============================================================

st.sidebar.header("⚙️ Kontrol Paneli")

active_page = st.sidebar.radio(
    "🧭 Görünüm",
    [
        "📹 Canlı İzleme",
        "📚 İhlal Kayıtları"
    ],
    index=0
)

if active_page == "📚 İhlal Kayıtları":
    render_violation_dashboard()
    st.stop()

st.sidebar.divider()

camera_type = st.sidebar.radio(
    "📹 Kamera Kaynağı",
    [
        "Dahili / USB Kamera",
        "IP Kamera"
    ]
)

if camera_type == "Dahili / USB Kamera":
    camera_id = st.sidebar.number_input(
        "Kamera İndeksi",
        min_value=0,
        max_value=5,
        value=0,
        step=1
    )

    camera_source = int(camera_id)

else:
    camera_source = st.sidebar.text_input(
        "IP Kamera / RTSP Adresi",
        value="rtsp://kullanici:sifre@192.168.1.50:554/stream1",
        help=(
            "Kameranın RTSP veya OpenCV tarafından okunabilen HTTP "
            "canlı yayın adresini girin."
        )
    )

    if "ip_test_result" not in st.session_state:
        st.session_state.ip_test_result = None

    if st.sidebar.button(
        "🔌 Bağlantıyı Test Et",
        width="stretch"
    ):
        if not camera_source.strip():
            st.session_state.ip_test_result = {
                "ok": False,
                "message": "Kamera adresi boş bırakılamaz."
            }

        else:
            test_camera = None

            try:
                with st.sidebar.spinner(
                    "Kamera bağlantısı test ediliyor..."
                ):
                    test_camera = cv2.VideoCapture(
                        camera_source
                    )

                    # Destekleyen OpenCV/FFmpeg sürümlerinde bağlantının
                    # uzun süre takılı kalmasını azaltır.
                    try:
                        test_camera.set(
                            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                            5000
                        )
                        test_camera.set(
                            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                            5000
                        )
                    except Exception:
                        pass

                    opened = test_camera.isOpened()

                    if opened:
                        success, test_frame = test_camera.read()
                    else:
                        success = False
                        test_frame = None

                if opened and success and test_frame is not None:
                    test_h, test_w = test_frame.shape[:2]

                    st.session_state.ip_test_result = {
                        "ok": True,
                        "message": (
                            f"Kamera bağlantısı başarılı. "
                            f"Görüntü: {test_w}×{test_h}"
                        )
                    }

                elif opened:
                    st.session_state.ip_test_result = {
                        "ok": False,
                        "message": (
                            "Kameraya bağlanıldı ancak görüntü alınamadı. "
                            "Stream yolu, kullanıcı adı/şifre veya codec'i kontrol edin."
                        )
                    }

                else:
                    st.session_state.ip_test_result = {
                        "ok": False,
                        "message": (
                            "Kamera açılamadı. RTSP/HTTP adresini, ağ bağlantısını, "
                            "portu ve giriş bilgilerini kontrol edin."
                        )
                    }

            except Exception as e:
                st.session_state.ip_test_result = {
                    "ok": False,
                    "message": f"Bağlantı testi hatası: {e}"
                }

            finally:
                if test_camera is not None:
                    test_camera.release()

    if st.session_state.ip_test_result is not None:
        if st.session_state.ip_test_result["ok"]:
            st.sidebar.success(
                "✅ " + st.session_state.ip_test_result["message"]
            )
        else:
            st.sidebar.error(
                "❌ " + st.session_state.ip_test_result["message"]
            )

# ------------------------------------------------------------
# AYRI HASSASİYET AYARLARI
# ------------------------------------------------------------

general_conf = st.sidebar.slider(
    "🎯 Yapay Zeka Hassasiyeti (Genel)",
    min_value=0.10,
    max_value=0.90,
    value=0.20,
    step=0.05
)

vest_conf = st.sidebar.slider(
    "🦺 Yelek Algılama Hassasiyeti",
    min_value=0.10,
    max_value=0.90,
    value=0.15,
    step=0.05,
    help=(
        "Düşük değer gerçek yeleği kaçırma riskini azaltır. "
        "Teslim/demo için önerilen başlangıç: 0.15."
    )
)

helmet_conf = st.sidebar.slider(
    "⛑️ Baret Algılama Hassasiyeti",
    min_value=0.10,
    max_value=0.90,
    value=0.20,
    step=0.05
)

shoe_conf = st.sidebar.slider(
    "🥾 Ayakkabı Yakalama Hassasiyeti",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05
)

performance_mode = st.sidebar.selectbox(
    "⚡ Performans Modu",
    ["Otomatik", "Kalite", "Dengeli", "Hızlı"],
    index=0,
    help=(
        "Otomatik: bilgisayarın donanımına göre seçim yapar. "
        "Kalite 640px, Dengeli 512px, Hızlı 416px analiz kullanır."
    )
)

performance_profile = get_performance_profile(
    performance_mode,
    INFERENCE_DEVICE,
)

inference_imgsz = performance_profile["imgsz"]
camera_width = performance_profile["camera_width"]
camera_height = performance_profile["camera_height"]

st.sidebar.caption(
    f"⚡ Donanım: {DEVICE_LABEL} | "
    f"Analiz: {inference_imgsz}px | "
    f"Kamera hedefi: {camera_width}×{camera_height}"
)

experimental_shoe_fallback = st.sidebar.toggle(
    "🧪 Deneysel ayakkabı fallback",
    value=False,
    help=(
        "best.pt içinde ayakkabı sınıfı yoksa yalnızca demo amaçlı "
        "görüntü işleme fallback'ini açar. Gerçek iş ayakkabısı sınıflandırması değildir."
    )
)

cooldown = st.sidebar.slider(
    "⏱️ Fotoğraf Bekleme (Sn)",
    min_value=1,
    max_value=60,
    value=5,
    step=1
)

st.sidebar.divider()

is_running = st.sidebar.toggle(
    "🔴 CANLI YAYINI BAŞLAT",
    value=st.session_state.running
)

st.session_state.running = is_running

st.sidebar.divider()

st.sidebar.subheader("📊 Sistem Durumu")

st.sidebar.success(
    f"Yapay Zeka Motoru: Aktif (YOLO + OpenCV)\n\n"
    f"⚡ İşlem Aygıtı: {DEVICE_LABEL}\n\n"
    "👤 Personel: Genel YOLO ile algılanır\n\n"
    "🪑 Oturan/Kısmi: Yelek kontrolü\n\n"
    "🚶 Ayakta: Yelek + Baret; ayakkabı yalnızca model destekliyorsa kesin kontrol edilir"
)

st.sidebar.info(
    "ℹ️ Karar sistemi birkaç kareyi birlikte değerlendirir. "
    "Kararsız tek kareler ihlal olarak kaydedilmez."
)

# ============================================================
# 10. MODELİ YÜKLE
# ============================================================

try:
    ppe_model, person_model = load_models()

    model_labels = sorted(get_model_labels(ppe_model))
    model_has_shoe_classes = any(
        canonical_ppe_type(lbl) in {"shoe_yes", "shoe_no"}
        for lbl in model_labels
    )

    with st.sidebar.expander("🧠 PPE Model Sınıfları"):
        st.write(", ".join(model_labels))
        st.caption(
            "Bu model: Hardhat, NO-Hardhat, Safety Vest, "
            "NO-Safety Vest, Person ve Safety Cone sınıflarıyla çalışır."
        )

    if not model_has_shoe_classes:
        st.sidebar.warning(
            "⚠️ Mevcut best.pt dosyasında ayakkabı/iş ayakkabısı sınıfı görünmüyor. "
            "Bu nedenle kesin AYAKKABI YOK ihlali için modelin shoe/no-shoe sınıflarıyla "
            "yeniden eğitilmesi gerekir."
        )

except Exception as e:
    st.error("❌ Model yüklenemedi.")
    st.code(str(e))
    st.stop()

# ============================================================
# 11. ANA SAYFA VE ÜST METRİKLER
# ============================================================

st.title("🛡️ AKILLI İSG VE KKD DENETİM SİSTEMİ")

st.caption(
    "Yapay Zeka & Görüntü İşleme Destekli "
    "Canlı KKD İhlal Denetim Paneli"
)

st.divider()

saved_images = [
    f
    for f in os.listdir(SAVE_DIR)
    if f.lower().endswith(
        (
            ".jpg",
            ".jpeg",
            ".png"
        )
    )
]

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        "🛡️ Güvenlik Skoru",
        "%92.8",
        "↑ KKD Denetimi"
    )

with m2:
    st.metric(
        "👥 Sahadaki Personel",
        "Canlı Tarama",
        "↑ Aktif"
    )

with m3:
    st.metric(
        "⚠️ Kayıtlı İhlal",
        f"{len(saved_images)} Fotoğraf",
        "↑ Arşivlendi"
    )

with m4:
    status_str = "CANLI" if is_running else "BEKLEMEDE"

    st.metric(
        "📹 Kamera Durumu",
        status_str,
        "↑ Saha-01"
    )

st.divider()

# ============================================================
# 12. ANA DÜZEN
# ============================================================

col_left, col_right = st.columns(
    [2.2, 1]
)

with col_left:
    st.subheader(
        "📹 Canlı Saha Analiz Yayını"
    )

    frame_placeholder = st.empty()
    capture_status_placeholder = st.empty()

with col_right:
    st.subheader(
        "📸 Anlık İhlal & Kanıt Logları"
    )

    # Her kanıt için ayrı dinamik slot.
    # Bu yapı canlı kamera döngüsünde yeni fotoğraf kaydedildiğinde
    # sağ panelin gerçekten güncellenmesini sağlar.
    log_slot_1 = st.empty()
    log_slot_2 = st.empty()
    log_slot_3 = st.empty()

log_slots = [
    log_slot_1,
    log_slot_2,
    log_slot_3
]

# ============================================================
# 13. DİKEY LOG GÜNCELLEME
# ============================================================

def render_right_logs():
    saved_files = [
        f
        for f in os.listdir(SAVE_DIR)
        if f.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png"
            )
        )
    ]

    latest_files = sorted(
        saved_files,
        reverse=True
    )[:3]

    for index, slot in enumerate(log_slots):
        slot.empty()

        if index < len(latest_files):
            file_name = latest_files[index]

            file_path = os.path.join(
                SAVE_DIR,
                file_name
            )

            time_info = (
                file_name
                .replace("ihlal_", "")
                .replace(".jpg", "")
                .replace(".jpeg", "")
                .replace(".png", "")
            )

            with slot.container():
                st.image(
                    file_path,
                    width="stretch"
                )

                st.caption(
                    f"🚨 İhlal Kaydı: {time_info}"
                )

                st.divider()

        elif index == 0:
            with slot.container():
                st.info(
                    "Henüz kayıtlı bir ihlal kaydı bulunmuyor."
                )

render_right_logs()

# ============================================================
# 14. CANLI KAMERA DÖNGÜSÜ
# ============================================================

if is_running:

    camera = LatestFrameCamera(
        camera_source,
        width=camera_width,
        height=camera_height,
    )

    if not camera.is_opened():
        frame_placeholder.error(
            "❌ Kamera açılamadı. Kamera kaynağını kontrol edin."
        )

        st.session_state.running = False

    else:
        camera.start()

        # Thread'in ilk gerçek kareyi alması için çok kısa bir başlangıç süresi.
        first_frame_deadline = time.time() + 3.0
        last_frame_id = -1

        while (
            st.session_state.running
            and time.time() < first_frame_deadline
        ):
            success, frame, frame_id = camera.read_latest()
            if success:
                last_frame_id = frame_id
                break
            time.sleep(0.02)

        while st.session_state.running:

            success, frame, frame_id = camera.read_latest()

            if not success:
                time.sleep(0.01)
                continue

            # Aynı kamera karesini birden fazla kez analiz etmeyelim.
            if frame_id == last_frame_id:
                time.sleep(0.005)
                continue

            last_frame_id = frame_id

            try:
                (
                    analyzed_frame,
                    violation,
                    missing_types,
                    stats,
                    evidence_frame,
                    current_missing_now
                ) = analyze_frame(
                    frame,
                    ppe_model,
                    person_model,
                    general_conf,
                    vest_conf,
                    helmet_conf,
                    shoe_conf,
                    INFERENCE_DEVICE,
                    inference_imgsz,
                    experimental_shoe_fallback
                )

                current_time = time.time()

                active_stable_missing = [
                    x for x in missing_types
                    if x in current_missing_now
                ]

                if (
                    violation
                    and active_stable_missing
                    and
                    (
                        current_time
                        - st.session_state.last_snapshot_time
                        >= cooldown
                    )
                ):

                    saved_path, saved_timestamp = save_violation(
                        evidence_frame,
                        active_stable_missing
                    )

                    st.session_state.last_snapshot_time = (
                        current_time
                    )

                    st.session_state.violation_count += 1

                    capture_status_placeholder.success(
                        f"📸 İhlal görüntüsü kaydedildi: {os.path.basename(saved_path)}"
                    )

                    # Sağdaki kanıt panelini anında yenile.
                    render_right_logs()

                rgb = cv2.cvtColor(
                    analyzed_frame,
                    cv2.COLOR_BGR2RGB
                )

                frame_placeholder.image(
                    rgb,
                    channels="RGB",
                    width="stretch"
                )

            except Exception as e:
                st.error(
                    f"Analiz Hatası: {e}"
                )

        camera.stop()

else:
    frame_placeholder.info(
        "💡 Sistem beklemede. Canlı yayını başlatmak için "
        "sol menüdeki **'🔴 CANLI YAYINI BAŞLAT'** anahtarını açın."
    )

# ============================================================
# 15. ALT BİLGİ
# ============================================================

st.divider()

st.caption(
    "Akıllı İSG KKD Denetim Merkezi | "
    "YOLO + OpenCV + Streamlit"
)