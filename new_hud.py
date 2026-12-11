def prebuild_hud_overlays(out_w, out_h, reg_plates):
    """Q5: Unboxed minimal HUD — object title, era, era dots, arcmin scale bar, subtle gradient."""
    scale = out_h / 1080.0
    
    # Font sizes scaled for 1080p baseline
    f_obj = get_font(max(18, int(round(28 * scale))), bold=True)      # Object title
    f_era = get_font(max(14, int(round(22 * scale))), bold=True)      # Era/year
    f_sub = get_font(max(11, int(round(16 * scale))), bold=False)     # Subtitle
    f_meta = get_font(max(9, int(round(13 * scale))), bold=False)     # Scale bar
    
    # Era order for dots
    era_order = [ep["id"] for ep in EPOCHS]
    
    overlays = []
    for ep_idx, ep in enumerate(EPOCHS):
        pid = ep["id"]
        fov_min = ep["fov_end"] / 60.0
        canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        
        # Subtle bottom gradient (height ~15% of frame)
        grad_h = int(round(out_h * 0.15))
        grad_y0 = out_h - grad_h
        for y in range(grad_h):
            alpha = int(120 * (y / grad_h) ** 1.5)  # Fade up from bottom
            draw.line([(0, grad_y0 + y), (out_w, grad_y0 + y)], fill=(0, 0, 0, alpha))
        
        pad_x = int(round(40 * scale))
        pad_y = int(round(24 * scale))
        tx = pad_x
        ty = out_h - pad_y - int(round(100 * scale))  # Baseline for text stack
        
        # Object title (top of HUD stack)
        obj_title = "The Orion Nebula (M42)"
        draw.text((tx, ty), obj_title, fill=(255, 255, 255, 230), font=f_obj)
        ty += int(round(34 * scale))
        
        # Era + Year
        era_line = f"{ep['year']}  -  {ep['title']}"
        draw.text((tx, ty), era_line, fill=(200, 220, 255, 230), font=f_era)
        ty += int(round(28 * scale))
        
        # Subtitle (instrument/band)
        draw.text((tx, ty), ep["subtitle"], fill=(180, 200, 230, 210), font=f_sub)
        ty += int(round(24 * scale))
        
        # Era dots (6 dots, current highlighted)
        dot_r = max(3, int(round(5 * scale)))
        dot_spacing = max(8, int(round(14 * scale)))
        dots_x = tx
        dots_y = ty + int(round(10 * scale))
        for i, eid in enumerate(era_order):
            cx = dots_x + i * dot_spacing
            if i == ep_idx:
                fill = (100, 200, 255, 255)  # Current era: bright cyan
                r = dot_r + 1
            else:
                fill = (80, 100, 140, 180)   # Other eras: dim
                r = dot_r
            draw.ellipse([cx - r, dots_y - r, cx + r, dots_y + r], fill=fill)
        ty += int(round(28 * scale))
        
        # Arcminute scale bar (bottom-left)
        scale_arcmin = fov_min
        bar_len_arcmin = 5.0  # 5 arcmin bar
        bar_len_px = int(round((bar_len_arcmin / scale_arcmin) * out_w))
        bar_len_px = min(bar_len_px, int(out_w * 0.3))
        bar_y = out_h - pad_y - int(round(8 * scale))
        draw.line([(tx, bar_y), (tx + bar_len_px, bar_y)], fill=(200, 220, 255, 220), width=max(2, int(round(2 * scale))))
        # Tick marks
        draw.line([(tx, bar_y - int(round(6 * scale))), (tx, bar_y + int(round(6 * scale)))], fill=(200, 220, 255, 220), width=max(1, int(round(1.5 * scale))))
        draw.line([(tx + bar_len_px, bar_y - int(round(6 * scale))), (tx + bar_len_px, bar_y + int(round(6 * scale)))], fill=(200, 220, 255, 220), width=max(1, int(round(1.5 * scale))))
        draw.text((tx, bar_y - int(round(22 * scale))), f"{bar_len_arcmin:.0f}'", fill=(180, 200, 230, 200), font=f_meta)
        
        rgba = np.asarray(canvas, dtype=np.uint8)
        rgb = rgba[:, :, :3].astype(np.float32)
        alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
        overlays.append((rgb, alpha))
    return overlays