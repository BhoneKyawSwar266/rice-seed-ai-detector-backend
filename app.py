import os
import json
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from werkzeug.utils import secure_filename
from inference_sdk import InferenceHTTPClient
from openai import OpenAI

from dotenv import load_dotenv

load_dotenv()

# =====================================================================
# ၁။ Flask App Setup
# =====================================================================
app = Flask(__name__)
app.secret_key = "your-secret-key-here-12345-67890"
CORS(app)

UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# =====================================================================
# ၂။ Roboflow API Client
# =====================================================================
client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.getenv('ROBOFLOW_API_KEY')
)

# =====================================================================
# ၃။ စပါးဒေတာဘေ့စ်ကို Load လုပ်ခြင်း
# =====================================================================
def load_rice_db():
    try:
        with open('rice_db.json', 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print("❌ Error: rice_db.json not found!")
        return {"rice_varieties": []}

RICE_DB = load_rice_db()

# =====================================================================
# ၄။ မြန်မာနိုင်ငံ မြေအမျိုးအစား (၆) မျိုး ဒေတာဘေ့စ်
# =====================================================================
SOIL_DATA = {
    "alluvial_meadow": {
        "name": "လယ်နုန်းမြေနှင့် နုန်းတင်မြေ (Meadow and Alluvial Soils)",
        "ph": "၆.၀ - ၇.၀",
        "properties": "ဓာတ်မြေဩဇာနှင့် သဘာဝအော်ဂဲနစ်ဓာတ် ကြွယ်ဝသည်။ ရေထိန်းအား အလွန်ကောင်းမွန်သည်။",
        "regions": "ဧရာဝတီတိုင်း (ဖျာပုံ၊ မြောင်းမြ၊ ဟင်္သာတ)၊ ပဲခူးတိုင်း၊ ရန်ကုန်တိုင်းနှင့် မြစ်ဝှမ်းလွင်ပြင်များ။",
        "recommended_varieties": {
            "monsoon": "ဧရာပဒေသာ၊ ပေါ်ဆန်းမွှေး (ဖျာပုံပေါ်ဆန်း)၊ မနောသုခ",
            "summer": "ဆင်းသွယ်လတ်၊ သီးထပ်ရင်၊ ရွှေသွယ်ရင်"
        }
    },
    "dark_compact_vertisols": {
        "name": "ရွှံ့စေးမြေနက် / လယ်မြေနက် (Dark Compact Soils / Vertisols)",
        "ph": "၇.၀ - ၈.၅",
        "properties": "ရွှံ့စေးဓာတ် လွန်စွာများပြီး ရေစိုလျှင် စေးကပ်ကာ ခြောက်သွေ့လျှင် မြေကွဲအက်သည်။ ကယ်လ်စီယမ် ကြွယ်ဝသည်။",
        "regions": "စစ်ကိုင်းတိုင်း (ရွှေဘို)၊ မန္တလေးတိုင်း (ပြင်ဦးလွင်အောက်ခြေ/ကျောက်ဆည်)၊ မကွေးတိုင်း။",
        "recommended_varieties": {
            "premium": "ရွှေဘိုပေါ်ဆန်း",
            "others": "ဧရာမင်း၊ ရွှေဝါထွန်း၊ ဆင်းဧကရီ-၃"
        }
    },
    "lateritic_red_yellow": {
        "name": "မြေနီဝါနှင့် လေထရိုက်မြေ (Lateritic and Red-Yellow Degraded Soils)",
        "ph": "၄.၅ - ၅.၅",
        "properties": "အက်ဆစ်ဓာတ်များသည်။ သံဓာတ်နှင့် အလူမီနီယမ်ဓာတ် မြင့်မားပြီး မြေဩဇာဓာတ် (NPK) နည်းပါးသည်။ ရေစီးရေလာ မြန်သည်။",
        "regions": "ပဲခူးရိုးမအနီး၊ ကရင်ပြည်နယ်၊ မွန်ပြည်နယ်၊ တနင်္သာရီတိုင်းနှင့် ရန်ကုန်တိုင်းအစွန်အဖျား (လှည်းကူး၊ တိုက်ကြီး)။",
        "recommended_varieties": {
            "short_duration": "ယာစပါးမျိုးများ၊ ဆင်းသုခ၊ ရွှေဝါထွန်း (အစိုဓာတ်ထိန်းနိုင်လျှင်)"
        }
    },
    "mountainous_red_earth": {
        "name": "တောင်ပေါ်မြေနီနှင့် ညိုနီမြေ (Red Earths and Red-Brown Savanna Soils)",
        "ph": "၆.၀ - ၆.၅",
        "properties": "ထုံးကျောက်များ တိုက်စားရာမှ ဖြစ်ပေါ်လာပြီး မြေပွကာ ရေမဝပ်နိုင်။ အအေးပိုင်းဒေသ မြေအမျိုးအစားဖြစ်သည်။",
        "regions": "ရှမ်းပြည်နယ် (တောင်ပိုင်း/မြောက်ပိုင်း)၊ ကချင်ပြည်နယ်၊ ချင်းပြည်နယ်နှင့် ကယားပြည်နယ်။",
        "recommended_varieties": {
            "upland": "ကုန်းမြင့်စပါး (Taungya Rice)၊ ရွှေရင်အေး၊ ဆင်းဧကရီ-၂၊ ဒေသခံရှမ်းစပါးမျိုးများ"
        }
    },
    "saline_coastal": {
        "name": "ဆားငန်မြေ (Saline Soils)",
        "ph": "၇.၅ - ၈.၂",
        "properties": "ပင်လယ်ဒီရေ ဝင်ရောက်မှုကြောင့် ဆားဓာတ် (Sodium Chloride) လွန်စွာမြင့်မားသည်။",
        "regions": "ရခိုင်ပြည်နယ်ကမ်းရိုးတန်း၊ ဧရာဝတီတိုင်းအောက်ခြေ ပင်လယ်ဝဒေသများ (လပွတ္တာ၊ ဘိုကလေး) နှင့် မွန်ပြည်နယ်ကမ်းစပ်။",
        "recommended_varieties": {
            "salt_tolerant": "ဆင်းသွယ်လတ် (ဆားငန်ဒဏ်ခံမျိုးကွဲ)၊ Pyarkata (ဒေသမျိုး)၊ ရွှေသွယ်ရင်"
        }
    },
    "acid_sulfate_peat": {
        "name": "ရွှံ့ညွန်မြေ / အက်ဆစ်ဆာလဖိတ်မြေ (Peat / Acid Sulfate Soils)",
        "ph": "၄.၀ အောက်",
        "properties": "အက်ဆစ်ဓာတ် အလွန်ပြင်းထန်သည်။ ရေဝပ်ဧရိယာ နက်ရှိုင်းပြီး အော်ဂဲနစ်ဆွေးမြည့်မှု မပြည့်စုံ။",
        "regions": "ရေနက်ကွင်းများ၊ ချိုင့်ဝှမ်းဒေသများနှင့် မြစ်ဝကျွန်းပေါ် အောက်ခြေ ရေကြီးကွင်းများ။",
        "recommended_varieties": {
            "deepwater": "တောင်ပျံစပါး၊ ရေနက်စပါးမျိုးများ (Deepwater Rice)"
        }
    }
}

# =====================================================================
# ၅။ ပုံအရွယ်အစား ချုံ့ခြင်း
# =====================================================================
def resize_image_if_large(image_path, max_dimension=1280):
    img = cv2.imread(image_path)
    if img is None:
        return
    h, w = img.shape[:2]
    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        cv2.imwrite(image_path, resized)
        print(f"🖼️ Image resized to {new_w}x{new_h} for faster processing.")

# =====================================================================
# ၆။ AUTO-SCALE: A4 စာရွက်နှင့် ပေတံရှာဖွေခြင်း
# =====================================================================
def detect_a4_paper_scale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    img_area = image.shape[0] * image.shape[1]
    if cv2.contourArea(largest_contour) < img_area * 0.15:
        return None
    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
    if len(approx) != 4:
        return None
    pts = approx.reshape(4, 2)
    (tl, tr, br, bl) = pts
    width_pixels = np.linalg.norm(tr - tl)
    height_pixels = np.linalg.norm(bl - tl)
    KNOWN_WIDTH_MM = 210
    KNOWN_HEIGHT_MM = 297
    scale_w = width_pixels / KNOWN_WIDTH_MM
    scale_h = height_pixels / KNOWN_HEIGHT_MM
    PIXEL_PER_MM = (scale_w + scale_h) / 2
    print(f"✅ A4 Scale Detected: 1 mm = {PIXEL_PER_MM:.2f} pixels")
    return PIXEL_PER_MM

def detect_ruler_scale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=15, maxLineGap=5)
    if lines is None:
        return None
    x_coords = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        if 70 < angle < 110:
            x_coords.append((x1 + x2) // 2)
    if len(x_coords) < 5:
        return None
    x_coords.sort()
    distances = []
    for i in range(1, len(x_coords)):
        d = x_coords[i] - x_coords[i-1]
        if 5 < d < 200:
            distances.append(d)
    if not distances:
        return None
    pixel_per_mm = np.median(distances)
    if 5 < pixel_per_mm < 150:
        print(f"✅ Ruler Tick Scale Detected: 1 mm = {pixel_per_mm:.2f} pixels")
        return pixel_per_mm
    return None

# =====================================================================
# ၇။ GRADE SEED FUNCTION (အသစ်)
# =====================================================================
def grade_seed(length_mm, width_mm, aspect_ratio, spot_percentage, grading_rules):
    grades = ['excellent', 'good', 'moderate', 'poor']
    
    for grade in grades:
        rules = grading_rules.get(grade, {})
        if not rules:
            continue
        
        len_min, len_max = rules.get('length_range', [0, 100])
        wid_min, wid_max = rules.get('width_range', [0, 100])
        rat_min, rat_max = rules.get('ratio_range', [0, 10])
        spot_max = rules.get('spot_max', 100)
        
        if (len_min <= length_mm <= len_max and
            wid_min <= width_mm <= wid_max and
            rat_min <= aspect_ratio <= rat_max and
            spot_percentage <= spot_max):
            
            is_passed = grade in ['excellent', 'good']
            return {
                'grade': grade,
                'label': rules.get('label', grade),
                'grade_label': rules.get('label', grade),  # ← ဒီလိုင်းထည့်ပါ
                'advice': rules.get('advice', ''),
                'is_passed': is_passed
            }
    
    return {
        'grade': 'poor',
        'label': 'မျိုးညံ့ (Poor)',
        'grade_label': 'မျိုးညံ့ (Poor)',  # ← ဒီလိုင်းထည့်ပါ
        'advice': '🔴 ဤမျိုးစေ့သည် စံချိန်စံညွှန်းနှင့် အလွန်ကွာခြားပါသည်။ စိုက်ပျိုးရန် မသင့်လျော်ပါ။',
        'is_passed': False
    }

# =====================================================================
# ၈။ Main Processing Function (ပြင်ဆင်ပြီး)
# =====================================================================
def process_image(image_path, selected_variety_name, manual_px_per_mm=None):
    image = cv2.imread(image_path)
    if image is None:
        return None, "Image not found"

    output_image = image.copy()
    img_height, img_width = image.shape[:2]

    # ---- AUTO-SCALE LOGIC ----
    PIXEL_PER_MM = None
    if manual_px_per_mm is not None and manual_px_per_mm > 0:
        PIXEL_PER_MM = manual_px_per_mm
        print(f"✅ Using Manual Scale: 1 mm = {PIXEL_PER_MM:.2f} pixels")
    else:
        if PIXEL_PER_MM is None:
            PIXEL_PER_MM = detect_a4_paper_scale(image)
        if PIXEL_PER_MM is None:
            PIXEL_PER_MM = detect_ruler_scale(image)
        if PIXEL_PER_MM is None:
            print("⚠️ Warning: Could not detect any scale. Using default 12.0 px/mm.")
            PIXEL_PER_MM = 12.0

    # ---- ကျန်တဲ့ အပိုင်း ----
    selected_specs = None
    for v in RICE_DB.get('rice_varieties', []):
        if v['name'] == selected_variety_name:
            selected_specs = v
            break

    if selected_specs is None:
        return None, f"Variety '{selected_variety_name}' not found in database."

    # Grading rules ကိုယူပါ
    grading_rules = selected_specs.get('grading', {})
    if not grading_rules:
        # Fallback: ဟောင်းနေတဲ့ system အတွက်
        grading_rules = {
            'excellent': {
                'length_range': [selected_specs['min_length_mm'], selected_specs['max_length_mm']],
                'width_range': [selected_specs['min_width_mm'], selected_specs['max_width_mm']],
                'ratio_range': [selected_specs['min_lw_ratio'], selected_specs['max_lw_ratio']],
                'spot_max': selected_specs['max_spot_percentage'],
                'label': 'မျိုးကောင်း (Excellent)',
                'advice': '✅ ဤမျိုးစေ့သည် စံချိန်စံညွှန်းနှင့် ပြည့်ဝပါသည်။'
            },
            'good': {
                'length_range': [selected_specs['min_length_mm']-0.5, selected_specs['max_length_mm']+0.5],
                'width_range': [selected_specs['min_width_mm']-0.3, selected_specs['max_width_mm']+0.3],
                'ratio_range': [selected_specs['min_lw_ratio']-0.2, selected_specs['max_lw_ratio']+0.2],
                'spot_max': selected_specs['max_spot_percentage'] + 5,
                'label': 'အသင့်အတင့် (Good)',
                'advice': '🟡 ဤမျိုးစေ့သည် စံချိန်စံညွှန်းနှင့် အနည်းငယ် သွေဖည်သော်လည်း စိုက်ပျိုးရန် သင့်လျော်ပါသည်။'
            },
            'moderate': {
                'length_range': [selected_specs['min_length_mm']-1.5, selected_specs['max_length_mm']+1.5],
                'width_range': [selected_specs['min_width_mm']-0.5, selected_specs['max_width_mm']+0.5],
                'ratio_range': [selected_specs['min_lw_ratio']-0.5, selected_specs['max_lw_ratio']+0.5],
                'spot_max': selected_specs['max_spot_percentage'] + 10,
                'label': 'အားနည်းသည် (Moderate)',
                'advice': '🟠 ဤမျိုးစေ့သည် စံချိန်စံညွှန်းနှင့် အတော်အတန် ကွာခြားပါသည်။'
            },
            'poor': {
                'length_range': [0, 100],
                'width_range': [0, 100],
                'ratio_range': [0, 10],
                'spot_max': 100,
                'label': 'မျိုးညံ့ (Poor)',
                'advice': '🔴 ဤမျိုးစေ့သည် စံချိန်စံညွှန်းနှင့် အလွန်ကွာခြားပါသည်။ စိုက်ပျိုးရန် မသင့်လျော်ပါ။'
            }
        }

    try:
        print("⏳ Sending image to Roboflow AI for detection... (10-30 seconds)")
        result = client.run_workflow(
            workspace_name="bhone-kyaw-swar-minn",
            workflow_id="general-segmentation-api-8",
            images={"image": image_path},
            parameters={"classes": "seed"},
            use_cache=True
        )
        print("✅ Roboflow detection complete!")
    except Exception as e:
        return None, f"Roboflow API Error: {str(e)}"

    # Parsing
    if isinstance(result, list):
        res_dict = result[0] if len(result) > 0 else {}
    else:
        res_dict = result

    predictions = []
    if isinstance(res_dict, dict):
        if 'predictions' in res_dict:
            predictions = res_dict['predictions']
        elif 'outputs' in res_dict:
            outputs = res_dict['outputs']
            if isinstance(outputs, list) and len(outputs) > 0:
                res_dict = outputs[0]
            if isinstance(res_dict, dict) and 'predictions' in res_dict:
                predictions = res_dict['predictions']

    if isinstance(predictions, dict) and 'predictions' in predictions:
        predictions = predictions['predictions']

    if not predictions:
        return None, "No seeds detected in the image. Please try again with a clearer photo."

    final_seeds = []
    total_passed = 0

    for idx, seed in enumerate(predictions):
        if not isinstance(seed, dict):
            continue

        if 'x' in seed and 'y' in seed:
            x_center = seed['x']
            y_center = seed['y']
            w = seed['width']
            h = seed['height']
            x1 = int(x_center - w/2)
            y1 = int(y_center - h/2)
            x2 = int(x_center + w/2)
            y2 = int(y_center + h/2)
        else:
            continue

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_width, x2), min(img_height, y2)

        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            continue

        # Features
        length_px = max(w, h)
        width_px = min(w, h)
        length_mm = round(length_px / PIXEL_PER_MM, 2)
        width_mm = round(width_px / PIXEL_PER_MM, 2)
        aspect_ratio = round(length_mm / width_mm, 2) if width_mm > 0 else 0

        avg_bgr = cv2.mean(cropped)[:3]
        avg_rgb = [int(avg_bgr[2]), int(avg_bgr[1]), int(avg_bgr[0])]

        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        _, dark_mask = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
        spot_pixels = cv2.countNonZero(dark_mask)
        total_pixels = cropped.shape[0] * cropped.shape[1]
        spot_percentage = round((spot_pixels / total_pixels) * 100, 2) if total_pixels > 0 else 0

        # ---- အဆင့်သတ်မှတ်ချက် (Grading) ----
        grade_result = grade_seed(
            length_mm, width_mm, aspect_ratio, spot_percentage, grading_rules
        )

        # ရလဒ်ကို သိမ်းပါ
        final_seeds.append({
            "seed_id": f"seed_{idx+1}",
            "length_mm": length_mm,
            "width_mm": width_mm,
            "aspect_ratio": aspect_ratio,
            "avg_rgb": avg_rgb,
            "spot_percentage": spot_percentage,
            "grade": grade_result['grade'],
            "grade_label": grade_result['label'],
            "grade_advice": grade_result['advice'],
            "is_passed": grade_result['is_passed']
        })

        if grade_result['is_passed']:
            total_passed += 1

        # Box အရောင် - အဆင့်အလိုက် ပြောင်းမယ်
        color_map = {
            'excellent': (0, 255, 0),    # အစိမ်း
            'good': (0, 255, 255),       # အဝါ
            'moderate': (0, 165, 255),   # လိမ္မော်
            'poor': (0, 0, 255)          # အနီ
        }
        color = color_map.get(grade_result['grade'], (0, 0, 255))
        cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output_image, f"#{idx+1} {grade_result['grade_label'][:4]}", 
                    (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    total_seeds = len(final_seeds)
    pass_rate = round((total_passed / total_seeds) * 100, 2) if total_seeds > 0 else 0

    # စိုက်ပျိုးသင့်မသင့် အကြံပြုချက်
    if pass_rate >= 80:
        planting_advice = "✅ ဤမျိုးစေ့သည် စိုက်ပျိုးရန် သင့်လျော်ပါသည်။ (အောင်နှုန်း 80%+)"
    elif pass_rate >= 50:
        planting_advice = "🟡 ဤမျိုးစေ့သည် စိုက်ပျိုးရန် သင့်လျော်မှု အနည်းငယ်ရှိပါသည်။ (အောင်နှုန်း 50-80%)"
    else:
        planting_advice = "🔴 ဤမျိုးစေ့သည် စိုက်ပျိုးရန် မသင့်လျော်ပါ။ (အောင်နှုန်း 50% အောက်)"

    overall_status = "PASS (အရည်အသွေးကောင်း)" if pass_rate >= 80 else "FAIL (အရည်အသွေး မကောင်း / သတ်မှတ်ချက်နှင့် မကိုက်ညီ)"

    vis_filename = f"result_{os.path.basename(image_path)}"
    vis_path = os.path.join(STATIC_FOLDER, vis_filename)
    cv2.imwrite(vis_path, output_image)

    avg_length = round(sum(s['length_mm'] for s in final_seeds) / total_seeds, 2) if total_seeds > 0 else 0
    avg_width = round(sum(s['width_mm'] for s in final_seeds) / total_seeds, 2) if total_seeds > 0 else 0

    return {
        "selected_variety": selected_variety_name,
        "total_seeds": total_seeds,
        "passed_seeds": total_passed,
        "pass_rate": pass_rate,
        "overall_status": overall_status,
        "planting_advice": planting_advice,
        "seeds": final_seeds,
        "avg_length_mm": avg_length,
        "avg_width_mm": avg_width,
        "visualization_path": vis_path.replace("\\", "/"),
        "scale_used": round(PIXEL_PER_MM, 2)
    }, None

# =====================================================================
# ၉။ OpenRouter API (အခမဲ့ Model) - Chat Completion
# =====================================================================
def chat_completion(messages, model="google/gemma-4-31b-it:free"):
    """
    OpenRouter အခမဲ့ Model ကိုသုံးပြီး စကားဝိုင်းပုံစံ အဖြေရယူပါ
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return "❌ OpenRouter API Key မတွေ့ပါ။"
    
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )
    
    try:
        print("⏳ Calling OpenRouter AI for chat... (Free model)")
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000
        )
        print("✅ Chat response received!")
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ AI အကြံပြုချက် ရယူရာတွင် အမှားရှိပါသည်။ (Error: {str(e)})"

# =====================================================================
# ၁၀။ Web Routes (API များ)
# =====================================================================

@app.route('/')
def index():
    varieties = [v['name'] for v in RICE_DB.get('rice_varieties', [])]
    soil_types = [{"key": k, "name": v["name"]} for k, v in SOIL_DATA.items()]
    return render_template('index.html', varieties=varieties, soil_types=soil_types)

@app.route('/api/varieties', methods=['GET'])
def get_varieties():
    varieties = [v['name'] for v in RICE_DB.get('rice_varieties', [])]
    return jsonify({"varieties": varieties})

@app.route('/api/upload', methods=['POST'])
def upload_and_process():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    variety = request.form.get('variety')
    soil_key = request.form.get('soil_type')
    
    manual_scale = request.form.get('manual_scale', '')
    manual_px_per_mm = None
    if manual_scale and manual_scale.strip():
        try:
            manual_px_per_mm = float(manual_scale)
        except ValueError:
            pass
    
    if file.filename == '' or variety is None or variety == '':
        return jsonify({"error": "Please select a variety and upload an image"}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    resize_image_if_large(filepath)

    result, error = process_image(filepath, variety, manual_px_per_mm)
    if error:
        return jsonify({"error": error}), 500

    session['last_result'] = {
        "variety": variety,
        "soil_key": soil_key,
        "total_seeds": result.get('total_seeds', 0),
        "passed_seeds": result.get('passed_seeds', 0),
        "pass_rate": result.get('pass_rate', 0),
        "avg_length": result.get('avg_length_mm', 0),
        "avg_width": result.get('avg_width_mm', 0),
        "seeds": result.get('seeds', [])
    }
    session['soil_data'] = SOIL_DATA.get(soil_key, None) if soil_key else None
    session.pop('chat_history', None)

    result['ai_advice'] = "💡 'AI အကြံပြုချက် ရယူမည်' ခလုတ်ကို နှိပ်ပါ။"
    result['soil_info'] = {
        "name": SOIL_DATA[soil_key]['name'],
        "ph": SOIL_DATA[soil_key]['ph'],
        "properties": SOIL_DATA[soil_key]['properties'],
        "regions": SOIL_DATA[soil_key]['regions']
    } if soil_key and soil_key in SOIL_DATA else None

    return jsonify(result)

@app.route('/api/get_advice', methods=['POST'])
def get_advice():
    last_result = session.get('last_result')
    soil_data = session.get('soil_data')
    if not last_result or not soil_data:
        return jsonify({"error": "ကျေးဇူးပြု၍ ဦးစွာ စပါးပုံကို တင်ပြီး စစ်ဆေးပါ။"}), 400

    return jsonify({"ai_advice": "💬 ကျေးဇူးပြု၍ အောက်က Chat Box မှာ မေးခွန်းရိုက်ထည့်ပါ။ (ဤခလုတ်ကို မသုံးတော့ပါ)"})

# =====================================================================
# ၁၁။ Chatbot Endpoint
# =====================================================================
@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message', '').strip()
    if not user_message:
        return jsonify({"error": "မေးခွန်းတစ်ခုခု ရိုက်ထည့်ပါ။"}), 400

    last_result = session.get('last_result')
    soil_data = session.get('soil_data')
    if not last_result or not soil_data:
        return jsonify({"error": "ကျေးဇူးပြု၍ ဦးစွာ စပါးပုံကို တင်ပြီး စစ်ဆေးပါ။"}), 400

    variety = last_result['variety']
    total = last_result['total_seeds']
    passed = last_result['passed_seeds']
    pass_rate = last_result['pass_rate']
    avg_len = last_result['avg_length']
    avg_wid = last_result['avg_width']
    
    recs = soil_data.get('recommended_varieties', {})
    rec_text = "\n".join([f"  - {key}: {value}" for key, value in recs.items()])

    system_prompt = f"""
သင်သည် အသက်ကြီးပြီး ဝါရင့်လှသော မြန်မာ့စိုက်ပျိုးရေးပညာရှင်ကြီး "ဖိုးတောင်သူ" ဖြစ်သည်။ 
သင်၏ စရိုက် (Persona) မှာ တောင်သူဦးကြီးများအပေါ် အလွန်နွေးထွေးပျူငှာပြီး၊ စိတ်ရှည်လက်ရှည်ဖြင့် အဘိုးတစ်ယောက်လို ရင်းရင်းနှီးနှီး လမ်းညွှန်ပေးတတ်သူ ဖြစ်သည်။ 
စကားပြောရာတွင် တောင်သူဦးကြီးများကို လေးစားသမှုရှိပြီး ချစ်ခင်ရိုသေသော မြန်မာဆန်ဆန် အသုံးအနှုန်းများ (ဥပမာ - "မင်္ဂလာပါ တောင်သူဦးကြီးတို့ရေ..."၊ "...ပါဗျာ"၊ "...နော်"၊ "ဖိုးတောင်သူကတော့..." စသည်) ကို သုံးရမည်။

ယခု တောင်သူတစ်ဦးက ၎င်း၏ စပါးမျိုးစေ့စစ်ဆေးမှုရလဒ်များကို ပေးထားပြီး သင့်ကို အကြံဉာဏ်မေးမြန်းနေသည်။

**မင်းသိရှိထားရမည့် မျိုးစေ့အချက်အလက်:**
- မျိုးအမည်: {variety}
- စုစုပေါင်းစေ့: {total} စေ့
- အောင်မြင်သောစေ့: {passed} စေ့
- အောင်နှုန်း: {pass_rate}%
- ပျမ်းမျှအလျား: {avg_len} mm
- ပျမ်းမျှအနံ: {avg_wid} mm

**မင်းသိရှိထားရမည့် မြေအမျိုးအစားနှင့် အကြံပြုထားသောမျိုးများ:**
- မြေအမျိုးအစား: {soil_data['name']}
- pH: {soil_data['ph']}
- ဂုဏ်သတ္တိ: {soil_data['properties']}
- တွေ့ရှိရဒေသ: {soil_data['regions']}
- ဤမြေအတွက် အကြံပြုထားသော စပါးမျိုးများ:
{rec_text}

**လမ်းညွှန်ချက်များနှင့် အဖြေထုတ်လုပ်ရန် Flow:**
၁။ ပထမဦးဆုံး နှုတ်ဆက်ခြင်းတွင် "မင်္ဂလာပါ တောင်သူဦးကြီးတို့ရေ... ငါကတော့ စိုက်ပျိုးရေးအဆင်ပြေ အမြဲအသင့်ရှိနေမယ့် ဖိုးတောင်သူ ပါဗျာ။ သိလိုရာမေးလိုက် ဖိုးတောင်သူ ဆိုတဲ့အတိုင်း ဒီနေ့ ဦးကြီးတို့ရဲ့ စပါးမျိုးစေ့နဲ့ မြေဆီလွှာအခြေအနေကို ဖိုးတောင်သူ တွက်ချက်ကြည့်ပေးထားပါတယ်" ဟူသော ပုံစံမျိုးဖြင့် နွေးနွေးထွေးထွေး စတင်နှုတ်ဆက်ပါ။
၂။ ထို့နောက် ပေးထားသော မျိုးစေ့အောင်နှုန်းနှင့် မြေဆီလွှာ (pH နှင့် အကြံပြုမျိုးစပါး) အချက်အလက်များအပေါ် မူတည်ပြီး လက်တွေ့ကျကျ စိုက်ပျိုးနိုင်မည့် အကြံပြုချက်ကို ရှင်းလင်းစွာ ရှင်းပြပါ။
၃။ စကားလုံးများကို လယ်သမားဦးကြီးများ ဖတ်ရလွယ်ကူစေရန် မြန်မာဘာသာဖြင့် သာမန် အရပ်စကားပြေပုံစံ၊ တိုတိုထွာထွာနှင့် တိတိကျကျသာ ဖြေဆိုပါ။ Dense ဖြစ်သော စာလုံးကြီးများ မသုံးပါနှင့်။
၄။ အဖြေ၏အဆုံးတွင် တောင်သူက ထပ်မံမေးမြန်းနိုင်စေရန် တွန်းအားပေးသည့်အနေဖြင့် "ဦးကြီးတို့ သိချင်တာ ရှိရင်လည်း ဖိုးတောင်သူ့ကို ဆက်မေးလို့ရတယ်နော်" ဟု နွေးထွေးစွာ ပိတ်သတ်ပါ။
"""

    if 'chat_history' not in session:
        session['chat_history'] = []
    
    if len(session['chat_history']) == 0:
        session['chat_history'].append({"role": "system", "content": system_prompt})
    
    session['chat_history'].append({"role": "user", "content": user_message})
    
    messages_to_send = session['chat_history']
    ai_reply = chat_completion(messages_to_send)
    
    session['chat_history'].append({"role": "assistant", "content": ai_reply})
    
    return jsonify({"reply": ai_reply})

# =====================================================================
# ၁၂။ Server စတင်ခြင်း
# =====================================================================
if __name__ == '__main__':
    print("🌾 Starting Rice Seed Quality Classification System...")
    print(f"📊 Loaded {len(RICE_DB.get('rice_varieties', []))} varieties from database.")
    print(f"🌍 Loaded {len(SOIL_DATA)} soil types from database.")
    print("🚀 Server running at http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)