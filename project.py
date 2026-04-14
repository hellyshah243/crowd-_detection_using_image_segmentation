import tkinter as tk
from tkinter import filedialog, ttk,messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import math
import random
import time 
from ultralytics import YOLO

#  MODEL
model = YOLO("yolov8l.pt")

# ─────────────────────────────────────────
#  COLOUR PALETTE
# ─────────────────────────────────────────
DARK_BG      = "#06090c"
PANEL_BG     = "#0f2337"
ACCENT_CYAN  = "#00e5ff"
ACCENT_PINK  = "#ff4081"
ACCENT_GREEN = "#00e676"
TEXT_MAIN    = "#e0f7fa"
TEXT_MUTED   = "#78909c"
GREEN_HEADER = "#2e7d32"
GREEN_BTN    = "#388e3c"
ORANGE_BTN   = "#f4511e"
BLUE_BTN     = "#1e88e5"

# ═══════════════════════════════════════════════════════════════
#  ROOT WINDOW
# ═══════════════════════════════════════════════════════════════
root = tk.Tk()
root.title("Crowd Counting Using image segmentation")
root.geometry("1280x780")
root.configure(bg=DARK_BG)
root.resizable(True, True)

# ═══════════════════════════════════════════════════════════════
#  FRAME STACK  (page switcher)
# ═══════════════════════════════════════════════════════════════
container = tk.Frame(root, bg=DARK_BG)
container.pack(fill="both", expand=True)

pages = {}

def show_page(name):
    for p in pages.values():
        p.pack_forget()
    pages[name].pack(fill="both", expand=True)


#  PAGE 1 – LiDAR DASHBOARD  (main.py style)

page_lidar = tk.Frame(container, bg=DARK_BG)
pages["lidar"] = page_lidar

# ── animated canvas for LiDAR graphic ──
def build_lidar_page():
    # ---- TOP BAR ----
    top = tk.Frame(page_lidar, bg=DARK_BG)
    top.pack(fill="x", padx=30, pady=(20, 5))

    logo_canvas = tk.Canvas(top, width=60, height=60,
                            bg=DARK_BG, highlightthickness=0)
    logo_canvas.pack(side="left")

    # crosshair logo
    cx, cy, r = 30, 30, 22
    for angle in range(0, 360, 60):
        rad = math.radians(angle)
        logo_canvas.create_line(
            cx + (r-8)*math.cos(rad), cy + (r-8)*math.sin(rad),
            cx + r*math.cos(rad),     cy + r*math.sin(rad),
            fill=ACCENT_CYAN, width=2)
    logo_canvas.create_oval(cx-r, cy-r, cx+r, cy+r,
                            outline=ACCENT_CYAN, width=1)
    logo_canvas.create_oval(cx-6, cy-6, cx+6, cy+6,
                            outline=ACCENT_PINK, width=2)

    title_frame = tk.Frame(top, bg=DARK_BG)
    title_frame.pack(side="left", padx=15)
    tk.Label(title_frame, text="Crowd Counting using Image/video",
             font=("Georgia", 22, "bold"),
             fg=TEXT_MAIN, bg=DARK_BG).pack(anchor="w")
    tk.Label(title_frame,
             text="Analysis of person according to image",
             font=("Courier", 10), fg=ACCENT_CYAN, bg=DARK_BG).pack(anchor="w")

    tk.Label(page_lidar, text="© 2025 Crowd Counting using Image/video",
             fg=TEXT_MUTED, bg=DARK_BG, font=("Courier", 8)).pack(side="bottom", pady=4)

    sep = tk.Frame(page_lidar, bg=ACCENT_CYAN, height=1)
    sep.pack(fill="x", padx=30, pady=5)

    # ---- MAIN BODY ----
    body = tk.Frame(page_lidar, bg=DARK_BG)
    body.pack(fill="both", expand=True, padx=30, pady=10)

    # Left info panel
    left = tk.Frame(body, bg=PANEL_BG, bd=0, relief="flat")
    left.pack(side="left", fill="both", expand=True,
              padx=(0, 8), pady=0)

    tk.Label(left, text="",  bg=PANEL_BG).pack(pady=20)
    info_text = (
        "This system performs Crowd Counting via Image Segmentation using the YOLOv8m deep learning model\n"
        "How It Works:\n\n"
    "1.  Input image is fed into YOLOv8l (large) model for higher accuracy\n"
    "2.  Model segments each detected human instance\n"
    "3.  Bounding boxes + pixel masks are extracted\n"
    "4.  Crowd density heatmap is overlaid on image\n"
    "5.  Total count, accuracy & crowd level are reported\n\n"
        "Choose an option below to begin scanning."
    )
    tk.Label(left, text=info_text, fg=TEXT_MAIN, bg=PANEL_BG,
             font=("Segoe UI", 13), justify="left").pack(padx=30, anchor="w")

    # Right animated  canvas
    right = tk.Frame(body, bg=PANEL_BG)
    right.pack(side="right", fill="both", expand=True,
               padx=(8, 0))

    tk.Label(right, text="Crowd Scanning via thermal image",
             fg=BLUE_BTN, bg=PANEL_BG,
             font=("Segoe UI", 13, "bold")).pack(pady=(10, 0))

    lidar_canvas = tk.Canvas(right, bg=PANEL_BG,
                             highlightthickness=0, width=400, height=340)
    lidar_canvas.pack(pady=5)

    tk.Label(right, text="Real-time thermal visualisation",
             fg=TEXT_MUTED, bg=PANEL_BG,
             font=("Segoe UI", 8)).pack()

    # draw static grid
    for gx in range(0, 401, 40):
        lidar_canvas.create_line(gx, 0, gx, 340,
                                 fill="#0d2a3a", width=1)
    for gy in range(0, 341, 40):
        lidar_canvas.create_line(0, gy, 400, gy,
                                 fill="#0d2a3a", width=1)

    # labels
    lidar_canvas.create_text(40, 20, text="SCAN",
                             fill=TEXT_MUTED, font=("Courier", 8))
    lidar_canvas.create_text(360, 20, text="Human",
                             fill=TEXT_MUTED, font=("Courier", 8))
    lidar_canvas.create_text(40, 320, text="5m",
                             fill=TEXT_MUTED, font=("Courier", 7))

    # temperature bar
    for i in range(100):
        r_val = int(255 * (i / 100))
        b_val = int(200 * (1 - i / 100))
        color = f"#{r_val:02x}00{b_val:02x}"
        lidar_canvas.create_rectangle(370, 280 - i*2, 385, 282 - i*2,
                                      fill=color, outline="")
    lidar_canvas.create_text(377, 275, text="TEMP",
                             fill=TEXT_MUTED, font=("Courier", 7), angle=90)

    # human figure
    hx, hy = 200, 160
    # head
    lidar_canvas.create_oval(hx-22, hy-60, hx+22, hy-16,
                             fill=BLUE_BTN, outline="")
    # body
    lidar_canvas.create_rectangle(hx-30, hy-16, hx+30, hy+50,
                                  fill=BLUE_BTN, outline="")
    # legs
    lidar_canvas.create_rectangle(hx-28, hy+50, hx-8, hy+90,
                                  fill="#ff8a65", outline="")
    lidar_canvas.create_rectangle(hx+8, hy+50, hx+28, hy+90,
                                  fill="#ff8a65", outline="")
    # aura glow
    lidar_canvas.create_oval(hx-50, hy-70, hx+50, hy+100,
                             outline=BLUE_BTN, width=1, dash=(4, 3))

    # animated dots
    dot_ids = []
    dot_data = [(random.randint(20, 380), random.randint(20, 310)) for _ in range(40)]

    def animate_dots():
        for did in dot_ids:
            lidar_canvas.delete(did)
        dot_ids.clear()
        for (dx, dy) in dot_data:
            nx = dx + random.randint(-3, 3)
            ny = dy + random.randint(-2, 2)
            nx = max(10, min(390, nx))
            ny = max(10, min(330, ny))
            did = lidar_canvas.create_oval(nx-2, ny-2, nx+2, ny+2,
                                           fill=ACCENT_PINK, outline="")
            dot_ids.append(did)
        page_lidar.after(120, animate_dots)

    animate_dots()

    # ---- BOTTOM BUTTONS ----
    sep2 = tk.Frame(page_lidar, bg=ACCENT_CYAN, height=1)
    sep2.pack(fill="x", padx=30, pady=8)

    btn_bar = tk.Frame(page_lidar, bg=DARK_BG)
    btn_bar.pack(pady=15)

    def styled_btn(parent, text, color, cmd, icon=""):
        f = tk.Frame(parent, bg=color, padx=2, pady=2)
        f.pack(side="left", padx=15)
        b = tk.Button(f, text=f"{icon}  {text}",
                      bg=color, fg="white",
                      font=("Segoe UI", 11, "bold"),
                      width=20, height=3,
                      relief="flat", cursor="hand2",
                      command=cmd)
        b.pack()
        return b

    styled_btn(btn_bar, "Image Detection", "#1f5288",
               lambda: show_page("thermal"), icon="🖼")

    styled_btn(btn_bar, "Video Detection", "#6a1b9a",
               lambda: show_page("video"), icon="🎬")

    styled_btn(btn_bar, "Exit", "#b71c1c",
               root.quit, icon="✖")

build_lidar_page()


# ═══════════════════════════════════════════════════════════════
#  PAGE 2 – THERMAL CROWD DETECTION  (maiin.py style)
# ═══════════════════════════════════════════════════════════════
page_thermal = tk.Frame(container, bg="#e8e8e8")
pages["thermal"] = page_thermal

selected_image_path = tk.StringVar(value="")

def build_thermal_page():

    # ── HEADER ──
    header = tk.Frame(page_thermal, bg=GREEN_HEADER, height=55)
    header.pack(fill="x")
    header.pack_propagate(False)

    back_btn = tk.Button(header, text="← Dashboard",
                         bg=GREEN_HEADER, fg="white",
                         font=("Segoe UI", 10, "bold"),
                         relief="flat", cursor="hand2",
                         command=lambda: show_page("lidar"))
    back_btn.pack(side="left", padx=12, pady=10)

    tk.Label(header, text="🔍  Crowd Detection Using Image Segmentation",
             bg=GREEN_HEADER, fg="white",
             font=("Segoe UI", 15, "bold")).pack(side="left", pady=10)

    tk.Label(header, text="v2.0",
             bg=GREEN_HEADER, fg="#a5d6a7",
             font=("Segoe UI", 10)).pack(side="right", padx=15, pady=10)

    # ── BODY ──
    body = tk.Frame(page_thermal, bg="#e8e8e8")
    body.pack(fill="both", expand=True, padx=0, pady=0)

    # ── LEFT SIDEBAR ──
    # Scrollable sidebar wrapper
    sidebar_outer = tk.Frame(body, bg="#f5f5f5", width=270,
                             relief="groove", bd=1)
    sidebar_outer.pack(side="left", fill="y")
    sidebar_outer.pack_propagate(False)

    sidebar_canvas = tk.Canvas(sidebar_outer, bg="#f5f5f5",
                               highlightthickness=0, width=252)
    sidebar_scroll = tk.Scrollbar(sidebar_outer, orient="vertical",
                                  command=sidebar_canvas.yview)
    sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
    sidebar_scroll.pack(side="right", fill="y")
    sidebar_canvas.pack(side="left", fill="both", expand=True)

    sidebar = tk.Frame(sidebar_canvas, bg="#f5f5f5")
    sidebar_window = sidebar_canvas.create_window(
        (0, 0), window=sidebar, anchor="nw", width=252)

    def _on_sidebar_configure(event):
        sidebar_canvas.configure(
            scrollregion=sidebar_canvas.bbox("all"))
    sidebar.bind("<Configure>", _on_sidebar_configure)

    def _on_mousewheel(event):
        sidebar_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    sidebar_canvas.bind_all("<MouseWheel>", _on_mousewheel)

    def section(parent, title):
        tk.Label(parent, text=title,
                 bg="#f5f5f5", fg="#424242",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w",
                                                     padx=12, pady=(14, 2))
        tk.Frame(parent, bg="#bdbdbd", height=1).pack(fill="x",
                                                       padx=12, pady=2)

    # Actions
    section(sidebar, "Actions")

    def select_image():
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if path:
            selected_image_path.set(path)
            file_label.config(text=path.split("/")[-1])
            # show original immediately
            img = cv2.imread(path)
            show_image(img, original=True)

    tk.Button(sidebar, text="Select Image",
              bg=BLUE_BTN, fg="white",
              font=("Segoe UI", 9, "bold"),
              relief="flat", cursor="hand2",
              command=select_image).pack(fill="x", padx=12, pady=6)

    file_label = tk.Label(sidebar, text="No file selected",
                          bg="#f5f5f5", fg=TEXT_MUTED,
                          font=("Segoe UI", 9), wraplength=220,
                          anchor="w", justify="left")
    file_label.pack(padx=12, anchor="w")

    # Settings
    section(sidebar, "Detection Settings")

    tk.Label(sidebar, text="Detection Mode:",
             bg="#f5f5f5", fg="#424242",
             font=("Segoe UI", 8)).pack(anchor="w", padx=12, pady=(6, 0))

    mode = tk.StringVar(value="pretrained")
    for txt, val in [("Custom Model Only", "custom"),
                     ("Pretrained Model Only", "pretrained"),
                     ("Combined Detection", "combined")]:
        tk.Radiobutton(sidebar, text=txt, variable=mode, value=val,
                       bg="#f5f5f5", font=("Segoe UI", 9),
                       activebackground="#f5f5f5").pack(anchor="w", padx=20)

    # Confidence Threshold
    tk.Label(sidebar, text="Confidence Threshold:",
             bg="#f5f5f5", fg="#424242",
             font=("Segoe UI", 10)).pack(anchor="w", padx=12, pady=(10, 0))

    conf_frame = tk.Frame(sidebar, bg="#f5f5f5")
    conf_frame.pack(fill="x", padx=12)

    conf_val_label = tk.Label(conf_frame, text="0.20",
                              bg="#f5f5f5", fg=BLUE_BTN,
                              font=("Segoe UI", 9, "bold"))
    conf_val_label.pack(side="right")

    conf_slider = tk.Scale(conf_frame, from_=0.1, to=1.0,
                           resolution=0.05, orient="horizontal",
                           bg="#f5f5f5", highlightthickness=0,
                           troughcolor="#bbdefb", activebackground=BLUE_BTN,
                           command=lambda v: conf_val_label.config(text=f"{float(v):.2f}"))
    conf_slider.set(0.20)
    conf_slider.pack(fill="x", expand=True)

    # IOU Threshold
    tk.Label(sidebar, text="IOU Threshold (overlap):",
             bg="#f5f5f5", fg="#424242",
             font=("Segoe UI", 10)).pack(anchor="w", padx=12, pady=(8, 0))

    iou_frame = tk.Frame(sidebar, bg="#f5f5f5")
    iou_frame.pack(fill="x", padx=12)

    iou_val_label = tk.Label(iou_frame, text="0.30",
                             bg="#f5f5f5", fg="#e65100",
                             font=("Segoe UI", 9, "bold"))
    iou_val_label.pack(side="right")

    iou_slider = tk.Scale(iou_frame, from_=0.1, to=0.7,
                          resolution=0.05, orient="horizontal",
                          bg="#f5f5f5", highlightthickness=0,
                          troughcolor="#ffe0b2", activebackground="#e65100",
                          command=lambda v: iou_val_label.config(text=f"{float(v):.2f}"))
    iou_slider.set(0.30)
    iou_slider.pack(fill="x", expand=True)

    # Dense Crowd Tile Detection
    section(sidebar, "Dense Crowd Mode")

    tile_var = tk.BooleanVar(value=True)
    tk.Checkbutton(sidebar, text="Tile Detection (dense crowds)",
                   variable=tile_var,
                   bg="#f5f5f5", font=("Segoe UI", 9),
                   activebackground="#f5f5f5").pack(anchor="w", padx=12)

    tk.Label(sidebar, text="Tile Grid Size:",
             bg="#f5f5f5", fg="#424242",
             font=("Segoe UI", 9)).pack(anchor="w", padx=12, pady=(4, 0))

    tile_frame = tk.Frame(sidebar, bg="#f5f5f5")
    tile_frame.pack(fill="x", padx=12)

    tile_val_label = tk.Label(tile_frame, text="2x2",
                              bg="#f5f5f5", fg="#6a1b9a",
                              font=("Segoe UI", 9, "bold"))
    tile_val_label.pack(side="right")

    tile_slider = tk.Scale(tile_frame, from_=2, to=4,
                           resolution=1, orient="horizontal",
                           bg="#f5f5f5", highlightthickness=0,
                           troughcolor="#e1bee7", activebackground="#6a1b9a",
                           command=lambda v: tile_val_label.config(
                               text=f"{int(float(v))}x{int(float(v))}"))
    tile_slider.set(2)
    tile_slider.pack(fill="x", expand=True)

    # Run button
    section(sidebar, "")

    run_btn = tk.Button(sidebar, text="▶  Run Detection",
                        bg=BLUE_BTN, fg="white",
                        font=("Segoe UI", 9, "bold"),
                        relief="flat", cursor="hand2",
                        command=lambda: run_detection(
                            conf_slider.get(),
                            iou_slider.get(),
                            tile_var.get(),
                            int(tile_slider.get())
                        ))
    run_btn.pack(fill="x", padx=12, pady=8)

    # Crowd Status
    section(sidebar, "Crowd Status")

    crowd_frame = tk.Frame(sidebar, bg="#f5f5f5")
    crowd_frame.pack(fill="x", padx=12, pady=6)

    crowd_label = tk.Label(crowd_frame, text="No Crowd",
                           fg="#ef9a9a", bg="#f5f5f5",
                           font=("Segoe UI", 9, "bold"))
    crowd_label.pack()

    count_label = tk.Label(crowd_frame, text="0 humans detected",
                           bg="#f5f5f5", fg="#616161",
                           font=("Segoe UI", 10))
    count_label.pack()

    avg_acc_label = tk.Label(crowd_frame, text="Avg Accuracy: —",
                             bg="#f5f5f5", fg=BLUE_BTN,
                             font=("Segoe UI", 9, "bold"))
    avg_acc_label.pack()

    # Progress bar
    progress_var = tk.DoubleVar(value=0)
    progress_bar = ttk.Progressbar(crowd_frame, variable=progress_var,
                                   maximum=100, length=220)
    progress_bar.pack(pady=6, fill="x")

    pct_label = tk.Label(crowd_frame, text="0%",
                         bg="#f5f5f5", fg=TEXT_MUTED,
                         font=("Segoe UI", 8))
    pct_label.pack()

    # ── CENTER (original image) ──
    center = tk.Frame(body, bg="white", relief="groove", bd=1)
    center.pack(side="left", fill="both", expand=True, padx=6, pady=6)

    tk.Label(center, text="Original Image",
             font=("Segoe UI", 10, "bold"),
             bg="white", fg="#212121").pack(pady=6)

    orig_dim_label = tk.Label(center, text="",
                               font=("Segoe UI", 8),
                               bg="white", fg=TEXT_MUTED)
    orig_dim_label.pack()

    orig_label = tk.Label(center, bg="#eeeeee",
                           text="Select an image to preview",
                           fg=TEXT_MUTED, font=("Segoe UI", 10))
    orig_label.pack(expand=True, fill="both", padx=10, pady=10)

    # ── RIGHT (result image) ──
    right_panel = tk.Frame(body, bg="white", relief="groove", bd=1, width=420)
    right_panel.pack(side="right", fill="both", expand=True, padx=6, pady=6)
    right_panel.pack_propagate(False)

    tk.Label(right_panel, text="Detection Result",
             font=("Segoe UI", 10, "bold"),
             bg="white", fg="#212121").pack(pady=6)

    result_status_label = tk.Label(right_panel,
                                    text="Run detection to see results",
                                    fg=TEXT_MUTED, bg="white",
                                    font=("Segoe UI", 10))
    result_status_label.pack()

    result_label = tk.Label(right_panel, bg="#eeeeee",
                             text="", fg=TEXT_MUTED)
    result_label.pack(expand=True, fill="both", padx=10, pady=10)

    # ── DETECTION TABLE ──
    table_frame = tk.Frame(page_thermal, bg="white",
                           relief="groove", bd=1)
    table_frame.pack(fill="x", padx=6, pady=(0, 6))

    tk.Label(table_frame, text="Detection Objects",
             font=("Segoe UI", 10, "bold"),
             bg="white", fg="#212121").pack(anchor="w", padx=10, pady=4)

    cols = ("#", "Type", "Source", "Class", "Confidence", "Location (x1,y1,x2,y2)")
    table = ttk.Treeview(table_frame, columns=cols,
                         show="headings", height=5)
    col_widths = [40, 100, 120, 100, 100, 220]
    for col, w in zip(cols, col_widths):
        table.heading(col, text=col)
        table.column(col, width=w, anchor="center")
    table.pack(fill="x", padx=10, pady=(0, 8))

    style = ttk.Style()
    style.configure("Treeview", rowheight=24,
                    font=("Segoe UI", 9))
    style.configure("Treeview.Heading",
                    font=("Segoe UI", 9, "bold"))

    # ── STATUS BAR ──
    status_bar = tk.Label(page_thermal,
                          text="Image selected: none",
                          bg="#e0e0e0", fg="#424242",
                          font=("Segoe UI", 8), anchor="w")
    status_bar.pack(fill="x", padx=0, pady=0, side="bottom")

    # ────────────────────────────────
    #  HELPERS
    # ────────────────────────────────

    def show_image(img, original=False, is_gray=False):
        # If grayscale single-channel, convert to RGB for display
        if is_gray and len(img.shape) == 2:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        pil_img_resized = pil_img.resize((480, 330),
                                          Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(pil_img_resized)

        if original:
            h, w = img.shape[:2]
            orig_dim_label.config(text=f"({w}×{h})")
            orig_label.config(image=imgtk, text="",
                              bg="white")
            orig_label.imgtk = imgtk
            status_bar.config(
                text=f"Image selected: {selected_image_path.get()}")
        else:
            result_label.config(image=imgtk, text="",
                                bg="white")
            result_label.imgtk = imgtk

    def generate_heatmap(img, boxes):
        heat = np.zeros(
            (img.shape[0], img.shape[1]), dtype=np.float32)
        for (x1, y1, x2, y2) in boxes:
            heat[y1:y2, x1:x2] += 1
        heat = cv2.GaussianBlur(heat, (51, 51), 0)
        heat = cv2.normalize(heat, None, 0, 255,
                             cv2.NORM_MINMAX)
        heat = heat.astype(np.uint8)
        heatmap = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        return overlay

    def run_detection(conf, iou=0.30, use_tiles=True, tile_grid=2):
        path = selected_image_path.get()
        if not path:
            result_status_label.config(
                text="⚠ Please select an image first")
            return

        result_status_label.config(text="⏳ Running detection… (this may take a moment for large images)")
        page_thermal.update()

        img = cv2.imread(path)
        h_img, w_img = img.shape[:2]

        # ── GRAYSCALE + CLAHE (contrast enhancement) ─────────────
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        # ── CANNY EDGE DETECTION ──────────────────────────────────
        blurred = cv2.GaussianBlur(gray_eq, (3, 3), 0)
        edges = cv2.Canny(blurred, threshold1=40, threshold2=120)
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        edge_display = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

        # ── IOU OVERLAP HELPER ────────────────────────────────────
        def iou_overlap(b1, b2):
            ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
            ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                return 0.0
            a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
            a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
            return inter / float(a1 + a2 - inter)

        # ── DETECT ON PATCH ───────────────────────────────────────
        def detect_on_patch(patch, ox, oy):
            res = model(patch, conf=float(conf), iou=float(iou),
                        agnostic_nms=True, max_det=500, verbose=False)
            found = []
            for r in res:
                for box in r.boxes:
                    if model.names[int(box.cls[0])] == "person":
                        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                        found.append((bx1+ox, by1+oy, bx2+ox, by2+oy,
                                      float(box.conf[0])))
            return found

        # Full-image pass
        all_boxes = detect_on_patch(img, 0, 0)

        # Tiled passes (overlapping tiles catch missed people at borders)
        if use_tiles and tile_grid >= 2:
            overlap_ratio = 0.25
            tw = int(w_img / tile_grid * (1 + overlap_ratio))
            th = int(h_img / tile_grid * (1 + overlap_ratio))
            step_x = int(w_img / tile_grid)
            step_y = int(h_img / tile_grid)
            for row in range(tile_grid):
                for col in range(tile_grid):
                    ox = min(col * step_x, w_img - tw)
                    oy = min(row * step_y, h_img - th)
                    ox = max(ox, 0); oy = max(oy, 0)
                    patch = img[oy:min(oy+th, h_img), ox:min(ox+tw, w_img)]
                    if patch.size == 0:
                        continue
                    all_boxes.extend(detect_on_patch(patch, ox, oy))

        # ── GREEDY NMS DEDUPLICATION ──────────────────────────────
        all_boxes.sort(key=lambda b: b[4], reverse=True)
        kept = []
        for box in all_boxes:
            if not any(iou_overlap(box[:4], kb[:4]) > 0.40 for kb in kept):
                kept.append(box)

        # ── DRAW RESULTS ON EDGE IMAGE ────────────────────────────
        conf_scores = []
        count = 0
        table.delete(*table.get_children())

        for (x1, y1, x2, y2, conf_score) in kept:
            count += 1
            conf_scores.append(conf_score)
            bw = x2 - x1; bh = y2 - y1
            # Lime-green for normal sized boxes, cyan for large/merged ones
            color = (0, 255, 80) if bw * bh < (w_img * h_img * 0.03) else (0, 220, 255)
            cv2.rectangle(edge_display, (x1, y1), (x2, y2), color, 1)
            # Orange dot at head position
            cx = (x1 + x2) // 2
            head_y = y1 + max(int(bh * 0.12), 4)
            cv2.circle(edge_display, (cx, head_y), 4, (0, 140, 255), -1)
            # Small person number
            cv2.putText(edge_display, str(count),
                        (x1 + 2, y1 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.32, color, 1, cv2.LINE_AA)
            table.insert("", "end",
                         values=(count, "Person", "YOLOv8l", "person",
                                 f"{conf_score*100:.1f}%",
                                 f"{x1},{y1},{x2},{y2}"))

        avg_acc = (sum(conf_scores) / len(conf_scores) * 100) if conf_scores else 0.0

        # ── COUNT BANNER (dark bar above edge image) ──────────────
        banner_h = 48
        banner = np.zeros((banner_h, w_img, 3), dtype=np.uint8)
        banner[:] = (15, 15, 15)
        tile_info = f"Tiles {tile_grid}x{tile_grid}" if use_tiles else "No Tiles"
        cv2.putText(banner,
                    f"  Persons Detected: {count}   |   Avg Accuracy: {avg_acc:.1f}%   |   {tile_info}   |   Conf: {float(conf):.2f}   IOU: {float(iou):.2f}",
                    (8, 31),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.60, (0, 255, 100), 1, cv2.LINE_AA)
        result_img = np.vstack([banner, edge_display])
        show_image(result_img, original=False)

        # Crowd status update
        count_label.config(text=f"{count} humans detected")
        avg_acc_label.config(text=f"Avg Accuracy: {avg_acc:.1f}%")
        pct = min(count * 10, 100)
        progress_var.set(pct)
        pct_label.config(text=f"{pct}%")

        if count == 0:
            crowd_label.config(text="No Crowd", fg="#ef9a9a")
        elif count <= 5:
            crowd_label.config(text="Low Crowd", fg="#81c784")
        elif count <= 10:
            crowd_label.config(text="Moderate", fg="#ffb74d")
        else:
            crowd_label.config(text="Crowded!", fg="#e53935")

        result_status_label.config(
            text=f"✔ Detection Complete — {count} person(s) found  |  Avg Accuracy: {avg_acc:.1f}%")
        status_bar.config(
            text=f"Image: {path.split('/')[-1]}  |  "
                 f"Detected: {count} person(s)  |  "
                 f"Avg Accuracy: {avg_acc:.1f}%  |  "
                 f"Conf threshold: {conf:.2f}")

    # bind show_image so select_image closure can use it
    page_thermal._show_image = show_image

build_thermal_page()



# ═══════════════════════════════════════════════════════════════
#  PAGE 3 – VIDEO CROWD DETECTION
# ═══════════════════════════════════════════════════════════════
page_video = tk.Frame(container, bg="#e8e8e8")
pages["video"] = page_video

selected_video_path = tk.StringVar(value="")

def build_video_page():
    # ── HEADER ──
    header = tk.Frame(page_video, bg="#4a148c", height=55)
    header.pack(fill="x")
    header.pack_propagate(False)

    tk.Button(header, text="← Dashboard",
              bg="#4a148c", fg="white",
              font=("Segoe UI", 10, "bold"),
              relief="flat", cursor="hand2",
              command=lambda: [stop_video(), show_page("lidar")]
              ).pack(side="left", padx=12, pady=10)

    tk.Label(header, text="🎬  Video Crowd Detection — Frame-by-Frame Scanning",
             bg="#4a148c", fg="white",
             font=("Segoe UI", 15, "bold")).pack(side="left", pady=10)

    tk.Label(header, text="v1.0",
             bg="#4a148c", fg="#ce93d8",
             font=("Segoe UI", 10)).pack(side="right", padx=15, pady=10)

    # ── BODY ──
    body = tk.Frame(page_video, bg="#e8e8e8")
    body.pack(fill="both", expand=True)

    # ── LEFT SIDEBAR ──
    sidebar = tk.Frame(body, bg="#f5f5f5", width=260,
                       relief="groove", bd=1)
    sidebar.pack(side="left", fill="y")
    sidebar.pack_propagate(False)

    def vsection(parent, title):
        tk.Label(parent, text=title,
                 bg="#f5f5f5", fg="#424242",
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=12, pady=(14, 2))
        tk.Frame(parent, bg="#bdbdbd", height=1).pack(fill="x", padx=12, pady=2)

    vsection(sidebar, "Actions")

    def select_video():
        path = filedialog.askopenfilename(
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm")])
        if path:
            selected_video_path.set(path)
            vid_file_label.config(text=path.split("/")[-1])
            # Show first frame preview
            cap = cv2.VideoCapture(path)
            ret, frame = cap.read()
            cap.release()
            if ret:
                show_video_frame(frame, panel="orig")
            total_frames = get_total_frames(path)
            vid_info_label.config(text=f"Frames: {total_frames}")
            vid_status_label.config(text="Video loaded. Press ▶ Run Detection.")

    tk.Button(sidebar, text="📂  Select Video",
              bg="#6a1b9a", fg="white",
              font=("Segoe UI", 9, "bold"),
              relief="flat", cursor="hand2",
              command=select_video).pack(fill="x", padx=12, pady=6)

    vid_file_label = tk.Label(sidebar, text="No file selected",
                              bg="#f5f5f5", fg=TEXT_MUTED,
                              font=("Segoe UI", 9), wraplength=220,
                              anchor="w", justify="left")
    vid_file_label.pack(padx=12, anchor="w")

    vid_info_label = tk.Label(sidebar, text="",
                              bg="#f5f5f5", fg="#6a1b9a",
                              font=("Segoe UI", 9, "bold"))
    vid_info_label.pack(padx=12, anchor="w", pady=(2, 0))

    vsection(sidebar, "Detection Settings")

    tk.Label(sidebar, text="Confidence Threshold:",
             bg="#f5f5f5", fg="#424242",
             font=("Segoe UI", 10)).pack(anchor="w", padx=12, pady=(6, 0))

    vconf_frame = tk.Frame(sidebar, bg="#f5f5f5")
    vconf_frame.pack(fill="x", padx=12)

    vconf_val_label = tk.Label(vconf_frame, text="0.30",
                               bg="#f5f5f5", fg="#6a1b9a",
                               font=("Segoe UI", 9, "bold"))
    vconf_val_label.pack(side="right")

    vconf_slider = tk.Scale(vconf_frame, from_=0.1, to=1.0,
                            resolution=0.05, orient="horizontal",
                            bg="#f5f5f5", highlightthickness=0,
                            troughcolor="#ce93d8", activebackground="#6a1b9a",
                            command=lambda v: vconf_val_label.config(text=f"{float(v):.2f}"))
    vconf_slider.set(0.30)
    vconf_slider.pack(fill="x", expand=True)

    tk.Label(sidebar, text="Frame Skip (process every Nth frame):",
             bg="#f5f5f5", fg="#424242",
             font=("Segoe UI", 9), wraplength=230, justify="left").pack(anchor="w", padx=12, pady=(10, 0))

    skip_frame = tk.Frame(sidebar, bg="#f5f5f5")
    skip_frame.pack(fill="x", padx=12)

    skip_val_label = tk.Label(skip_frame, text="2",
                              bg="#f5f5f5", fg="#6a1b9a",
                              font=("Segoe UI", 9, "bold"))
    skip_val_label.pack(side="right")

    skip_slider = tk.Scale(skip_frame, from_=1, to=10,
                           resolution=1, orient="horizontal",
                           bg="#f5f5f5", highlightthickness=0,
                           troughcolor="#ce93d8", activebackground="#6a1b9a",
                           command=lambda v: skip_val_label.config(text=str(int(float(v)))))
    skip_slider.set(2)
    skip_slider.pack(fill="x", expand=True)

    vsection(sidebar, "")

    is_running = [False]
    is_paused  = [False]

    run_btn = tk.Button(sidebar, text="▶  Run Detection",
                        bg="#6a1b9a", fg="white",
                        font=("Segoe UI", 9, "bold"),
                        relief="flat", cursor="hand2")
    run_btn.pack(fill="x", padx=12, pady=(8, 3))

    pause_btn = tk.Button(sidebar, text="⏸  Pause",
                          bg="#f57c00", fg="white",
                          font=("Segoe UI", 9, "bold"),
                          relief="flat", cursor="hand2",
                          state="disabled")
    pause_btn.pack(fill="x", padx=12, pady=3)

    stop_outer_btn = tk.Button(sidebar, text="⏹  Stop",
                               bg="#c62828", fg="white",
                               font=("Segoe UI", 9, "bold"),
                               relief="flat", cursor="hand2",
                               state="disabled")
    stop_outer_btn.pack(fill="x", padx=12, pady=3)

    vsection(sidebar, "Live Stats")

    vid_crowd_label = tk.Label(sidebar, text="—",
                               bg="#f5f5f5", fg="#6a1b9a",
                               font=("Segoe UI", 12, "bold"))
    vid_crowd_label.pack()

    vid_count_label = tk.Label(sidebar, text="0 persons in frame",
                               bg="#f5f5f5", fg="#616161",
                               font=("Segoe UI", 10))
    vid_count_label.pack()

    vid_avg_acc_label = tk.Label(sidebar, text="Avg Accuracy: —",
                                 bg="#f5f5f5", fg="#6a1b9a",
                                 font=("Segoe UI", 9, "bold"))
    vid_avg_acc_label.pack(pady=(4, 0))

    vid_frame_label = tk.Label(sidebar, text="Frame: 0 / 0",
                               bg="#f5f5f5", fg=TEXT_MUTED,
                               font=("Segoe UI", 9))
    vid_frame_label.pack(pady=(2, 0))

    vid_fps_label = tk.Label(sidebar, text="Processing FPS: —",
                             bg="#f5f5f5", fg=TEXT_MUTED,
                             font=("Segoe UI", 9))
    vid_fps_label.pack()

    # Progress bar
    vid_progress_var = tk.DoubleVar(value=0)
    vid_progress_bar = ttk.Progressbar(sidebar, variable=vid_progress_var,
                                       maximum=100, length=220)
    vid_progress_bar.pack(pady=6, padx=12, fill="x")

    vid_pct_label = tk.Label(sidebar, text="0%",
                             bg="#f5f5f5", fg=TEXT_MUTED,
                             font=("Segoe UI", 8))
    vid_pct_label.pack()

    # ── CENTER (original frame) ──
    center = tk.Frame(body, bg="white", relief="groove", bd=1)
    center.pack(side="left", fill="both", expand=True, padx=6, pady=6)

    tk.Label(center, text="Original Frame",
             font=("Segoe UI", 10, "bold"),
             bg="white", fg="#212121").pack(pady=6)

    orig_vid_label = tk.Label(center, bg="#eeeeee",
                               text="Select a video to preview",
                               fg=TEXT_MUTED, font=("Segoe UI", 10))
    orig_vid_label.pack(expand=True, fill="both", padx=10, pady=10)

    # ── RIGHT (detection result frame) ──
    right_panel = tk.Frame(body, bg="white", relief="groove", bd=1, width=420)
    right_panel.pack(side="right", fill="both", expand=True, padx=6, pady=6)
    right_panel.pack_propagate(False)

    tk.Label(right_panel, text="Detection Result",
             font=("Segoe UI", 10, "bold"),
             bg="white", fg="#212121").pack(pady=6)

    vid_status_label = tk.Label(right_panel,
                                text="Load a video and press Run Detection",
                                fg=TEXT_MUTED, bg="white",
                                font=("Segoe UI", 10))
    vid_status_label.pack()

    result_vid_label = tk.Label(right_panel, bg="#eeeeee",
                                text="", fg=TEXT_MUTED)
    result_vid_label.pack(expand=True, fill="both", padx=10, pady=10)

    # ── DETECTION TABLE ──
    vtable_frame = tk.Frame(page_video, bg="white", relief="groove", bd=1)
    vtable_frame.pack(fill="x", padx=6, pady=(0, 6))

    tk.Label(vtable_frame, text="Frame Detection Log",
             font=("Segoe UI", 10, "bold"),
             bg="white", fg="#212121").pack(anchor="w", padx=10, pady=4)

    vcols = ("Frame", "Persons", "Avg Confidence", "Crowd Level", "Timestamp")
    vtable = ttk.Treeview(vtable_frame, columns=vcols,
                          show="headings", height=4)
    vcol_widths = [80, 100, 150, 150, 180]
    for col, w in zip(vcols, vcol_widths):
        vtable.heading(col, text=col)
        vtable.column(col, width=w, anchor="center")
    vtable.pack(fill="x", padx=10, pady=(0, 8))

    # ── STATUS BAR ──
    vid_status_bar = tk.Label(page_video,
                              text="Video selected: none",
                              bg="#e0e0e0", fg="#424242",
                              font=("Segoe UI", 8), anchor="w")
    vid_status_bar.pack(fill="x", side="bottom")

    # ── HELPERS ──
    def get_total_frames(path):
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return total

    def show_video_frame(frame, panel="result"):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        pil_img = pil_img.resize((480, 330), Image.LANCZOS)
        imgtk = ImageTk.PhotoImage(pil_img)
        if panel == "orig":
            orig_vid_label.config(image=imgtk, text="", bg="white")
            orig_vid_label.imgtk = imgtk
        else:
            result_vid_label.config(image=imgtk, text="", bg="white")
            result_vid_label.imgtk = imgtk

    def get_crowd_level(count):
        if count == 0:
            return "No Crowd", "#ef9a9a"
        elif count <= 5:
            return "Low Crowd", "#81c784"
        elif count <= 10:
            return "Moderate", "#ffb74d"
        else:
            return "Crowded!", "#e53935"

    cap_holder = [None]

    def stop_video():
        is_running[0] = False
        is_paused[0]  = False
        if cap_holder[0]:
            cap_holder[0].release()
            cap_holder[0] = None
        run_btn.config(state="normal")
        pause_btn.config(state="disabled")
        stop_outer_btn.config(state="disabled")

    def toggle_pause():
        is_paused[0] = not is_paused[0]
        pause_btn.config(text="▶  Resume" if is_paused[0] else "⏸  Pause")

    def run_video_detection():
        path = selected_video_path.get()
        if not path:
            vid_status_label.config(text="⚠ Please select a video first")
            return

        stop_video()  # reset if already running

        is_running[0] = True
        is_paused[0]  = False

        run_btn.config(state="disabled")
        pause_btn.config(state="normal", text="⏸  Pause")
        stop_outer_btn.config(state="normal")

        cap = cv2.VideoCapture(path)
        cap_holder[0] = cap
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_video    = cap.get(cv2.CAP_PROP_FPS) or 30
        skip = int(skip_slider.get())
        conf = float(vconf_slider.get())

        vtable.delete(*vtable.get_children())
        frame_idx = 0
        t_start = time.time()

        def process_next_frame():
            nonlocal frame_idx

            if not is_running[0]:
                return

            if is_paused[0]:
                page_video.after(100, process_next_frame)
                return

            # Skip frames
            for _ in range(skip - 1):
                cap.grab()
                frame_idx += 1

            ret, frame = cap.read()
            frame_idx += 1

            if not ret or frame_idx > total_frames:
                vid_status_label.config(text=f"✔ Detection Complete — Video Finished")
                vid_status_bar.config(text=f"Done | Frames processed: {frame_idx} | Video: {path.split('/')[-1]}")
                stop_video()
                return

            orig_frame = frame.copy()
            show_video_frame(orig_frame, panel="orig")

            # Run YOLO detection
            results = model(frame, conf=conf, iou=0.4,
                            agnostic_nms=True, max_det=500, verbose=False)

            person_count  = 0
            conf_scores   = []

            for r in results:
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if model.names[cls] == "person":
                        person_count += 1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cscore = float(box.conf[0])
                        conf_scores.append(cscore)

                        # Draw bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2),
                                      (148, 0, 211), 2)
                        cv2.putText(frame,
                                    f"Person {cscore*100:.0f}%",
                                    (x1, max(y1 - 6, 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, (148, 0, 211), 1)

            # Person count overlay on result frame
            cv2.putText(frame,
                        f"Persons: {person_count}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (148, 0, 211), 2)

            # Frame number overlay
            cv2.putText(frame,
                        f"Frame: {frame_idx}/{total_frames}",
                        (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (200, 200, 200), 1)

            show_video_frame(frame, panel="result")

            avg_acc = (sum(conf_scores) / len(conf_scores) * 100) if conf_scores else 0.0
            crowd_text, crowd_color = get_crowd_level(person_count)

            # Live stats update
            vid_count_label.config(text=f"{person_count} persons in frame")
            vid_crowd_label.config(text=crowd_text, fg=crowd_color)
            vid_avg_acc_label.config(text=f"Avg Accuracy: {avg_acc:.1f}%")
            vid_frame_label.config(text=f"Frame: {frame_idx} / {total_frames}")

            elapsed = time.time() - t_start
            proc_fps = frame_idx / elapsed if elapsed > 0 else 0
            vid_fps_label.config(text=f"Processing FPS: {proc_fps:.1f}")

            pct = min((frame_idx / max(total_frames, 1)) * 100, 100)
            vid_progress_var.set(pct)
            vid_pct_label.config(text=f"{pct:.1f}%")

            # Log row in table (every 10 processed frames to keep UI clean)
            if frame_idx % (skip * 10) == 0 or frame_idx == 1:
                timestamp = f"{frame_idx / fps_video:.2f}s"
                vtable.insert("", "end",
                              values=(frame_idx, person_count,
                                      f"{avg_acc:.1f}%",
                                      crowd_text, timestamp))
                vtable.yview_moveto(1)

            vid_status_label.config(
                text=f"⏳ Processing frame {frame_idx}/{total_frames} — {person_count} person(s) detected")
            vid_status_bar.config(
                text=f"Video: {path.split('/')[-1]}  |  Frame: {frame_idx}/{total_frames}  "
                     f"|  Persons: {person_count}  |  Avg Acc: {avg_acc:.1f}%  |  Conf: {conf:.2f}")

            # Schedule next frame — ~30ms delay keeps UI responsive
            page_video.after(30, process_next_frame)

        process_next_frame()

    run_btn.config(command=run_video_detection)
    pause_btn.config(command=toggle_pause)
    stop_outer_btn.config(command=stop_video)

    # expose stop so the Back button can call it
    page_video._stop_video = stop_video

def stop_video():
    if hasattr(page_video, "_stop_video"):
        page_video._stop_video()

build_video_page()


#  START ON LIDAR DASHBOARD
show_page("lidar")
root.mainloop()
