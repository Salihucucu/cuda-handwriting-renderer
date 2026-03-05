import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
import os
import json
import math

def replace_turkish_chars(text):
    translation_table = str.maketrans("ıİşŞğĞçÇöÖüÜ", "iIsSgGcCoOuU")
    return text.translate(translation_table)

def get_corners_interactively(image_path, max_display_height=800):
    selected_points = []
    scaling_factor = 1.0
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal selected_points, scaling_factor
        clone = param['image']
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(selected_points) < 4:
                selected_points.append((int(x / scaling_factor), int(y / scaling_factor)))
                cv2.circle(clone, (x, y), 5, (0, 0, 255), -1)
                cv2.imshow("Kose Secimi", clone)

    original_image = cv2.imread(image_path)
    if original_image is None: raise FileNotFoundError(f"Görsel bulunamadı: {image_path}")

    h, w = original_image.shape[:2]
    scaling_factor = max_display_height / h if h > max_display_height else 1.0
    display_image = cv2.resize(original_image, (int(w * scaling_factor), int(h * scaling_factor)))
    
    clone = display_image.copy()
    cv2.namedWindow("Kose Secimi")
    cv2.setMouseCallback("Kose Secimi", mouse_callback, param={'image': clone})
    
    while True:
        cv2.imshow("Kose Secimi", clone)
        if len(selected_points) == 4 or (cv2.waitKey(1) & 0xFF == ord("q")):
            cv2.waitKey(500)
            break
    cv2.destroyAllWindows()
    return selected_points

def pixel_based_wrap_with_paragraphs(text, font, max_pixel_width):
    paragraphs = text.split('\n')
    lines = []
    for paragraph in paragraphs:
        if not paragraph.strip(): 
            lines.append("")
            continue
        words = paragraph.split()
        current_line = []
        for word in words:
            test_line = " ".join(current_line + [word])
            bbox = font.getbbox(test_line)
            width = bbox[2] - bbox[0]
            if width <= max_pixel_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(" ".join(current_line))
                    current_line = [word]
                else:
                    lines.append(word)
                    current_line = []
        if current_line: lines.append(" ".join(current_line))
    return lines

def build_texture_atlas(unique_chars, font, output_atlas_path):
    """Orijinal +30 padding matematiği ile Doku Atlası oluşturur."""
    atlas_map = {}
    total_width = 0
    max_height = 0
    
    for char in unique_chars:
        bbox = font.getbbox(char)
        char_w = bbox[2] - bbox[0]
        char_h = bbox[3] - bbox[1]
        box_w = int(char_w) + 30
        box_h = int(char_h) + 30
        total_width += box_w
        if box_h > max_height: max_height = box_h
            
    atlas_img = Image.new("RGBA", (total_width, max_height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(atlas_img)
    
    current_x = 0
    for char in unique_chars:
        bbox = font.getbbox(char)
        char_w = bbox[2] - bbox[0]
        char_h = bbox[3] - bbox[1]
        box_w = int(char_w) + 30
        box_h = int(char_h) + 30
        
        draw.text((current_x + 10, 10), char, font=font, fill=(255, 255, 255, 255))
        
        atlas_map[char] = {"x": current_x, "y": 0, "w": box_w, "h": box_h}
        current_x += box_w
        
    atlas_img.save(output_atlas_path)
    return atlas_map

def generate_render_plan(title_content, text_content, font_path, corners, bg_image_name, atlas_image_name, output_json_path, canvas_w=1240, canvas_h=1754, font_size=45, line_spacing=1.5):
    font = ImageFont.truetype(font_path, font_size)
    
    full_text = (title_content + "\n" + text_content) if title_content else text_content
    filtered_full_text = replace_turkish_chars(full_text)
    unique_chars = list(set(filtered_full_text.replace("\n", "").replace(" ", "")))
    
    atlas_map = build_texture_atlas(unique_chars, font, atlas_image_name)
    
    margin_left = int(canvas_w * 0.05)
    margin_right = int(canvas_w * 0.005) 
    current_y = int(canvas_h * 0.05)
    max_pixel_width = canvas_w - margin_left - margin_right
    space_width = font.getlength(" ")
    
    glyphs_data = []

    if title_content:
        title_clean = replace_turkish_chars(title_content)
        title_w = font.getlength(title_clean)
        title_start_x = margin_left + max(0, (max_pixel_width - title_w) / 2)
        current_x = title_start_x
        words = title_clean.split(" ")
        
        for word in words:
            for char in word:
                if char not in atlas_map: continue
                ink_base = random.randint(15, 30)
                a_val = random.randint(190, 230)
                x_offset = current_x + random.randint(-1, 1)
                y_offset = current_y + random.randint(-2, 2)
                angle_rad = random.uniform(-1.2, 1.2) * (math.pi / 180.0)
                
                char_rect = atlas_map[char]
                glyphs_data.append({
                    "char": char, "atlas_rect": char_rect,
                    "dest_pos": {"x": int(x_offset), "y": int(y_offset)},
                    "angle_rad": round(angle_rad, 5),
                    "color": {"r": ink_base, "g": ink_base, "b": ink_base, "a": a_val}
                })
                bbox = font.getbbox(char)
                current_x += (bbox[2] - bbox[0])
            current_x += space_width + random.uniform(-1.0, 1.5)
        current_y += int(font_size * line_spacing * 2)

    filtered_text = replace_turkish_chars(text_content)
    lines = pixel_based_wrap_with_paragraphs(filtered_text, font, max_pixel_width)

    for line in lines:
        if not line: 
            current_y += int(font_size * line_spacing)
            continue

        current_x = margin_left + random.randint(-4, 4) 
        words = line.split(" ")
        
        for word in words:
            for char in word:
                if char not in atlas_map: continue
                ink_base = random.randint(15, 30)
                a_val = random.randint(190, 230)
                x_offset = current_x + random.randint(-1, 1)
                y_offset = current_y + random.randint(-2, 2)
                angle_rad = random.uniform(-1.2, 1.2) * (math.pi / 180.0)

                char_rect = atlas_map[char]
                glyphs_data.append({
                    "char": char, "atlas_rect": char_rect,
                    "dest_pos": {"x": int(x_offset), "y": int(y_offset)},
                    "angle_rad": round(angle_rad, 5),
                    "color": {"r": ink_base, "g": ink_base, "b": ink_base, "a": a_val}
                })
                bbox = font.getbbox(char)
                current_x += (bbox[2] - bbox[0])
            current_x += space_width + random.uniform(-1.0, 1.5)
        current_y += int(font_size * line_spacing)

    render_plan = {
        "config": {
            "background_image": bg_image_name, "atlas_image": atlas_image_name,
            "canvas_width": canvas_w, "canvas_height": canvas_h,
            "corners": [{"x": p[0], "y": p[1]} for p in corners]
        },
        "glyphs": glyphs_data
    }

    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(render_plan, f, indent=4, ensure_ascii=False)
    return output_json_path

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    input_image_path = os.path.join(BASE_DIR, "image.jpeg")
    font_file_path = os.path.join(BASE_DIR, "font1.otf") 
    
    kompozisyon_basligi = "Japonya adımları elektriğe dönüştürüyor!"
    kompozisyon_metni = """Japonya adımları elektriğe dönüştürüyor! Piezoelektrik karolar kullanılarak attığınız her adımda az miktarda enerji üretiliyor. Milyonlarca adım bir araya gelerek Shibuya İstasyonu gibi yoğun yerlerdeki LED ışıkları ve ekranları çalıştırabiliyor. Hareketi temiz, yenilenebilir enerjiye dönüştürerek sürdürülebilir ve akıllı bir şehir yaratmanın harika bir yolu. """

    try:
        user_corners = get_corners_interactively(input_image_path)
        if len(user_corners) == 4:
            generate_render_plan(
                title_content=kompozisyon_basligi, text_content=kompozisyon_metni, 
                font_path=font_file_path, corners=user_corners,
                bg_image_name="image.jpeg", atlas_image_name="atlas.png", output_json_path="render_plan.json",
                font_size=45, line_spacing=1.5
            )
            print("Veri hazır.")
    except Exception as e:
        print(f"Hata: {e}")