import cv2
import numpy as np
import json
from inference_sdk import InferenceHTTPClient

# =====================================================================
# ၁။ ROBOFLOW WORKFLOW API မှ DATA တောင်းခြင်း
# =====================================================================

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="ZnKJoTUB2pSFcJg5MhqI"
)

image_path = "test.jpg"  # တောင်သူ ရိုက်ပို့လိုက်မည့်ပုံ လမ်းကြောင်း (e.g., "paddy.jpg")

result = client.run_workflow(
    workspace_name="bhone-kyaw-swar-minn",
    workflow_id="general-segmentation-api-8",
    images={
        "image": image_path
    },
    parameters={
        "classes": "seed"
    },
    use_cache=True
)

# =====================================================================
# ၂။ OPENCV ဖြင့် ပုံကိုဖတ်ပြီး SEGMENTATION MASK/POLYGONS ကို SAFE PARSING လုပ်ခြင်း
# =====================================================================

image = cv2.imread(image_path)
if image is None:
    print(f"Error: Could not load image from path '{image_path}'. Please check the file name.")
    exit()

output_image = image.copy()
PIXEL_PER_MM = 12.0  # 1mm မှာ 12 pixels ရှိသည်ဟု ယူဆချက်

# API List Response ကို ဖြည်ထုတ်ခြင်း
if isinstance(result, list):
    res_dict = result[0] if len(result) > 0 else {}
else:
    res_dict = result

predictions = []

# Workflow Response ထဲက Mask/Polygon predictions များကို ဒိုင်နမစ် ရှာဖွေခြင်း
if isinstance(res_dict, dict):
    if 'predictions' in res_dict:
        predictions = res_dict['predictions']
    elif 'outputs' in res_dict:
        outputs = res_dict['outputs']
        if isinstance(outputs, list) and len(outputs) > 0:
            res_dict = outputs[0]
        elif isinstance(outputs, dict):
            # ပထမဆုံးအလုပ်လုပ်တဲ့ block ကနေ prediction ရှာခြင်း
            first_block = list(outputs.keys())[0] if outputs.keys() else None
            if first_block:
                res_dict = outputs[first_block]

    # တကယ်လို့ ရလဒ်ထဲမှာ 'predictions' သို့မဟုတ် 'value' ထဲက predictions ရှိရင် ယူမယ်
    if isinstance(res_dict, dict):
        if 'predictions' in res_dict:
            predictions = res_dict['predictions']
        elif 'value' in res_dict and isinstance(res_dict['value'], dict):
            predictions = res_dict['value'].get('predictions', [])

final_seed_database = []

# =====================================================================
# ၃။ SEGMENTATION DATA မှတစ်ဆင့် FEATURES များ တွက်ထုတ်ခြင်း
# =====================================================================

# တကယ်လို့ predictions က dict ဖြစ်နေပြီး အထဲမှာ polygons ရှိနေတတ်တဲ့ Roboflow version အတွက် Safe ဖြစ်အောင် ထိန်းခြင်း
if isinstance(predictions, dict) and 'predictions' in predictions:
    predictions = predictions['predictions']

# အကယ်၍ predictions သည် list မဟုတ်သေးဘဲ 'polygons' စသည့် key များအောက်တွင် ရှိနေပါက
if isinstance(predictions, dict):
    for key in ['polygons', 'mask', 'objects']:
        if key in predictions and isinstance(predictions[key], list):
            predictions = predictions[key]
            break

for idx, seed in enumerate(predictions):
    
    # --- [အဓိကပြင်ဆင်ချက်] တစ်စေ့ချင်းစီဟာ Dictionary ဟုတ်မဟုတ် သေချာစစ်ဆေးခြင်း ---
    if not isinstance(seed, dict):
        continue

    # ၁။ တည်နေရာနှင့် ဘောင် (Bounding Box) ရှာဖွေခြင်း
    # Segmentation ဖြစ်စေ၊ Object Detection ဖြစ်စေ 'x', 'y' က ဗဟို သို့မဟုတ် 'points' ရှိတတ်သည်
    if 'x' in seed and 'y' in seed:
        x_center = seed['x']
        y_center = seed['y']
        w = seed['width']
        h = seed['height']
        
        x1 = int(x_center - w/2)
        y1 = int(y_center - h/2)
        x2 = int(x_center + w/2)
        y2 = int(y_center + h/2)
    
    # တစ်ခါတစ်ရံ Segmentation က x, y မပေးဘဲ 'points' (Polygon တည်နေရာများ) ပဲ ပေးတတ်ပါသည်
    elif 'points' in seed and isinstance(seed['points'], list):
        pts = np.array([[p['x'], p['y']] for p in seed['points']], dtype=np.int32)
        x1, y1, w, h = cv2.boundingRect(pts)
        x2, y2 = x1 + w, y1 + h
    else:
        continue # တည်နေရာ ရှာမရလျှင် ကျော်သွားမည်

    # ဓာတ်ပုံဘောင်အပြင်ဘက်သို့ မကျော်စေရန် ကာကွယ်ခြင်း
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)

    # စပါးစေ့တစ်စေ့ချင်းစီကို ကွက်တိ ဖြတ်ထုတ်ခြင်း (Crop)
    cropped_seed = image[y1:y2, x1:x2]
    if cropped_seed.size == 0:
        continue

    # (က) အလျား နှင့် အနံကို မီလီမီတာ (mm) ပြောင်းလဲတွက်ချက်ခြင်း
    length_mm = round(max(w, h) / PIXEL_PER_MM, 2)
    width_mm = round(min(w, h) / PIXEL_PER_MM, 2)
    
    # (ခ) အလျား/အနံ အချိုးဖြင့် ပုံသဏ္ဍာန် (Shape) သတ်မှတ်ခြင်း
    aspect_ratio = length_mm / width_mm if width_mm > 0 else 0
    if aspect_ratio > 3.0:
        shape = "Slender/Long (ရှည်မျောမျော)"
    elif aspect_ratio >= 2.0:
        shape = "Medium (မတ်လတ်)"
    else:
        shape = "Round/Short (ခပ်ဝိုင်းဝိုင်း)"

    # (ဂ) စပါးစေ့၏ ပျမ်းမျှအခွံအရောင် (Average Color) ရှာဖွေခြင်း
    avg_bgr = cv2.mean(cropped_seed)[:3]
    avg_rgb = (int(avg_bgr[2]), int(avg_bgr[1]), int(avg_bgr[0]))

    # (ဃ) အမည်းစက် သို့မဟုတ် မှိုစွဲခြင်း (Dark Spots) ရှိမရှိ စစ်ဆေးခြင်း
    gray_seed = cv2.cvtColor(cropped_seed, cv2.COLOR_BGR2GRAY)
    _, dark_spots_mask = cv2.threshold(gray_seed, 60, 255, cv2.THRESH_BINARY_INV)
    spot_pixels = cv2.countNonZero(dark_spots_mask)
    total_pixels = cropped_seed.shape[0] * cropped_seed.shape[1]
    spot_percentage = round((spot_pixels / total_pixels) * 100, 2) if total_pixels > 0 else 0
    
    has_spots = True if spot_percentage > 5.0 else False

    # (င) စပါးစေ့တစ်စေ့ချင်းစီ၏ ဒေတာများကို စနစ်တကျ စုဆောင်းခြင်း
    confidence = seed.get('confidence', 1.0)
    seed_profile = {
        "seed_id": f"seed_{idx+1}",
        "confidence": round(confidence, 2),
        "measurements": {
            "length_mm": length_mm,
            "width_mm": width_mm,
            "shape": shape
        },
        "visual_features": {
            "average_rgb": avg_rgb,
            "has_dark_spots": has_spots,
            "spot_percentage": spot_percentage
        }
    }
    final_seed_database.append(seed_profile)

    # ပုံပေါ်တွင် စာသားနှင့် Box လေးများဆွဲခြင်း
    cv2.rectangle(output_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(output_image, f"#{idx+1}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

# =====================================================================
# ၄။ ရလဒ်အားလုံးကို JSON Format ထုတ်ခြင်း
# =====================================================================

output_json = {
    "status": "success",
    "total_seeds_detected": len(final_seed_database),
    "seeds": final_seed_database
}

print(json.dumps(output_json, indent=2, ensure_ascii=False))

# သရုပ်ပြပုံရိပ်ကို ကွန်ပျူတာထဲတွင် သိမ်းဆည်းခြင်း
cv2.imwrite("output_result_visualization.jpg", output_image)
print("\n[Processing Complete] Processed data saved successfully!")