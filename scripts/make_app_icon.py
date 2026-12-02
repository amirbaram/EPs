#!/usr/bin/env python3
"""Generates native macOS AppIcon.icns and creates Desktop EP Data Orchestrator.app bundle."""
import os
import shutil
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DESKTOP = Path("/Users/amirbaram/Desktop")
APP_DIR = DESKTOP / "EP Data Orchestrator.app"
CONTENTS_DIR = APP_DIR / "Contents"
MACOS_DIR = CONTENTS_DIR / "MacOS"
RESOURCES_DIR = CONTENTS_DIR / "Resources"

def generate_master_icon() -> Image.Image:
    """Renders a 1024x1024 high-resolution application icon."""
    size = 1024
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # 1. Background Rounded Squircle
    margin = 48
    corner_radius = 210
    draw.rounded_rectangle(
        [margin, margin, size - margin, size - margin],
        radius=corner_radius,
        fill="#080c16",
        outline="#1e293b",
        width=12,
    )

    # Outer neon border glow
    draw.rounded_rectangle(
        [margin + 10, margin + 10, size - margin - 10, size - margin - 10],
        radius=corner_radius - 8,
        outline="#06b6d4",
        width=8,
    )

    # 2. Database Disks (Cyan & Gold Gradient Layering)
    cx = size // 2
    disk_w = 460
    disk_h = 130
    y_positions = [600, 500, 400]
    colors = [
        ("#0f172a", "#0284c7"),
        ("#1e293b", "#06b6d4"),
        ("#334155", "#38bdf8"),
    ]

    for y, (fill_col, edge_col) in zip(y_positions, colors):
        # Base cylinder body
        draw.ellipse([cx - disk_w//2, y, cx + disk_w//2, y + disk_h], fill=fill_col, outline=edge_col, width=8)

    # 3. Upward Trendline & Lightning Bolt
    points = [
        (cx - 260, 680),
        (cx - 130, 520),
        (cx - 20, 560),
        (cx + 100, 360),
        (cx + 260, 240),
    ]
    # Line shadow
    draw.line(points, fill="#0284c7", width=34)
    # Line main
    draw.line(points, fill="#f59e0b", width=22)

    # Candlestick markers
    for px, py in points:
        draw.ellipse([px - 20, py - 20, px + 20, py + 20], fill="#fbbf24", outline="#ffffff", width=6)

    # Arrow head
    draw.polygon([(cx + 290, 215), (cx + 215, 230), (cx + 250, 300)], fill="#f59e0b")

    # 4. Central Electric Lightning Pulse Symbol
    bolt = [
        (cx + 30, 250),
        (cx - 50, 420),
        (cx + 10, 420),
        (cx - 30, 580),
        (cx + 70, 380),
        (cx + 10, 380),
    ]
    draw.polygon(bolt, fill="#06b6d4", outline="#ffffff")

    # 5. Label at Top
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 64)
        draw.text((cx, 140), "ORCHESTRATOR", fill="#f8fafc", anchor="mm", font=font)
    except Exception:
        pass

    return img


def build_app_bundle():
    print(f"Creating macOS App bundle at: {APP_DIR}")
    MACOS_DIR.mkdir(parents=True, exist_ok=True)
    RESOURCES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Create Info.plist
    info_plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>EP Data Orchestrator</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.amirbaram.ep.orchestrator</string>
    <key>CFBundleName</key>
    <string>EP Data Orchestrator</string>
    <key>CFBundleDisplayName</key>
    <string>EP Data Orchestrator</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>12.0</string>
    <key>LSUIElement</key>
    <false/>
</dict>
</plist>
"""
    (CONTENTS_DIR / "Info.plist").write_text(info_plist, encoding="utf-8")

    # 2. Create Executable Launcher
    launcher_path = MACOS_DIR / "EP Data Orchestrator"
    launcher_script = f"""#!/usr/bin/env bash
# EP Data Orchestrator Launcher
DIR="{ROOT}"
PORT=8784
PY="$DIR/.venv/bin/python"

# Check if Orchestrator server is responding on port 8784
if ! curl -s "http://127.0.0.1:$PORT/api/status" > /dev/null 2>&1; then
    cd "$DIR"
    mkdir -p logs
    nohup "$PY" serve_orchestrator.py --port "$PORT" >> logs/orchestrator.log 2>&1 &
    # Wait up to 6 seconds for server to start
    for i in {{1..30}}; do
        if curl -s "http://127.0.0.1:$PORT/api/status" > /dev/null 2>&1; then
            break
        fi
        sleep 0.2
    done
fi

# Open Dashboard in default web browser
open "http://127.0.0.1:$PORT"
"""
    launcher_path.write_text(launcher_script, encoding="utf-8")
    launcher_path.chmod(0o755)

    # Also create desktop .command shortcut
    cmd_path = DESKTOP / "EP_Orchestrator.command"
    cmd_path.write_text(launcher_script, encoding="utf-8")
    cmd_path.chmod(0o755)

    # 3. Generate iconset and AppIcon.icns
    master_img = generate_master_icon()
    iconset_dir = ROOT / "data" / "AppIcon.iconset"
    iconset_dir.mkdir(parents=True, exist_ok=True)

    sizes = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]

    for name, s in sizes:
        resized = master_img.resize((s, s), Image.Resampling.LANCZOS)
        resized.save(iconset_dir / name)

    # Compile with iconutil
    icns_path = RESOURCES_DIR / "AppIcon.icns"
    subprocess.run(["/usr/bin/iconutil", "-c", "icns", str(iconset_dir), "-o", str(icns_path)], check=True)
    shutil.rmtree(iconset_dir, ignore_errors=True)

    # Touch the .app bundle so macOS Finder reloads icon and metadata
    subprocess.run(["touch", str(APP_DIR)], check=True)
    print("✅ App bundle and desktop icons created successfully!")

if __name__ == "__main__":
    build_app_bundle()
