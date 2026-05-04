"""
Animals10 Classifier — Tkinter UI  (FIXED CLASS NAMES)
=======================================================
The dataset folders are Italian (cane, cavallo, elefante, …).
tf.keras.utils.image_dataset_from_directory sorts them alphabetically,
so the model's output indices map to the ITALIAN alphabetical order:

  0 cane        → dog
  1 cavallo     → horse
  2 elefante    → elephant
  3 farfalla    → butterfly
  4 gallina     → chicken
  5 gatto       → cat
  6 mucca       → cow
  7 pecora      → sheep
  8 ragno       → spider
  9 scoiattolo  → squirrel

Requires: tensorflow, pillow, numpy
Model   : Hardcoded to 'animal.keras'
"""

import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import os
import numpy as np
from PIL import Image, ImageTk

# ── Class mapping (alphabetical Italian folder order → English) ────────────────
#  This MUST match the order tf sees the folders, i.e. sorted(italian_names)
ITALIAN_SORTED = [
    "cane",       # 0
    "cavallo",    # 1
    "elefante",   # 2
    "farfalla",   # 3
    "gallina",    # 4
    "gatto",      # 5
    "mucca",      # 6
    "pecora",     # 7
    "ragno",      # 8
    "scoiattolo", # 9
]
ITALIAN_TO_ENGLISH = {
    "cane":       "dog",
    "cavallo":    "horse",
    "elefante":   "elephant",
    "farfalla":   "butterfly",
    "gallina":    "chicken",
    "gatto":      "cat",
    "mucca":      "cow",
    "pecora":     "sheep",
    "ragno":      "spider",
    "scoiattolo": "squirrel",
}
CLASS_NAMES_IT = ITALIAN_SORTED
CLASS_NAMES_EN = [ITALIAN_TO_ENGLISH[it] for it in ITALIAN_SORTED]

IMG_SIZE = (224, 224)

# ── Colours ────────────────────────────────────────────────────────────────────
BG        = "#0f0f1a"
PANEL     = "#1a1a2e"
CARD      = "#16213e"
ACCENT    = "#e94560"
ACCENT2   = "#0f3460"
TEXT      = "#eaeaea"
SUBTEXT   = "#8888aa"
SUCCESS   = "#4ecca3"
BTN_HOVER = "#c73652"

FONT_TITLE = ("Segoe UI", 22, "bold")
FONT_LABEL = ("Segoe UI", 11)
FONT_SMALL = ("Segoe UI", 9)
FONT_CONF  = ("Segoe UI", 13, "bold")
FONT_BTN   = ("Segoe UI", 11, "bold")

EMOJI_MAP = {
    "dog": "🐶", "horse": "🐴", "elephant": "🐘", "butterfly": "🦋",
    "chicken": "🐔", "cat": "🐱", "cow": "🐄",
    "sheep": "🐑", "spider": "🕷️", "squirrel": "🐿️",
}

# ── lazy TF globals ────────────────────────────────────────────────────────────
tf_module   = None
keras_model = None


def rounded_rect(canvas, x1, y1, x2, y2, r=18, **kw):
    pts = [x1+r,y1, x2-r,y1, x2,y1, x2,y1+r,
           x2,y2-r, x2,y2, x2-r,y2, x1+r,y2,
           x1,y2, x1,y2-r, x1,y1+r, x1,y1]
    return canvas.create_polygon(pts, smooth=True, **kw)


class HoverButton(tk.Canvas):
    def __init__(self, master, text, command,
                 color=ACCENT, hover=BTN_HOVER, fg=TEXT,
                 width=180, height=44, **kw):
        super().__init__(master, width=width, height=height,
                         bg=PANEL, highlightthickness=0, **kw)
        self._color   = color
        self._hover   = hover
        self._command = command
        self._orig_cmd = command
        self._rect  = rounded_rect(self, 4, 4, width-4, height-4,
                                   r=12, fill=color, outline="")
        self._lbl   = self.create_text(width//2, height//2,
                                       text=text, fill=fg, font=FONT_BTN)
        self.bind("<Enter>",    self._on_enter)
        self.bind("<Leave>",    self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _on_enter(self, _): self.itemconfig(self._rect, fill=self._hover)
    def _on_leave(self, _): self.itemconfig(self._rect, fill=self._color)
    def _on_click(self, _):
        if self._command: self._command()

    def set_state(self, enabled: bool):
        if enabled:
            self._command = self._orig_cmd
            self.itemconfig(self._rect, fill=self._color)
            self.itemconfig(self._lbl,  fill=TEXT)
        else:
            self._command = None
            self.itemconfig(self._rect, fill="#333355")
            self.itemconfig(self._lbl,  fill="#555577")


class Animals10App:
    def __init__(self, root: tk.Tk):
        self.root      = root
        self._img_path = None
        self._photo    = None
        
        # Hardcoded Model Path
        self._model_path = "animal.keras"

        root.title("Animals10 — AI Classifier")
        root.configure(bg=BG)
        
        # Fullscreen setup with an Escape bind to exit fullscreen easily
        root.attributes("-fullscreen", True)
        root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))

        self._build_ui()
        self._load_tf_async()

    # ── UI ─────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # header
        hdr = tk.Frame(self.root, bg=CARD, height=72)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🐾  Animals10  Classifier",
                 font=FONT_TITLE, bg=CARD, fg=ACCENT).pack(side="left", padx=24, pady=14)
        self._status = tk.Label(hdr, text="● Loading TF…",
                                font=FONT_SMALL, bg=CARD, fg=SUBTEXT)
        self._status.pack(side="right", padx=20)

        # mapping info bar
        badge = tk.Frame(self.root, bg="#0a0a14")
        badge.pack(fill="x")
        mapping_txt = "  📂 Italian folders (alphabetical) → English:  " + \
            "  |  ".join(f"{it} → {ITALIAN_TO_ENGLISH[it]}" for it in ITALIAN_SORTED)
        tk.Label(badge, text=mapping_txt,
                 font=("Courier", 8), bg="#0a0a14", fg="#556688"
                 ).pack(side="left", padx=10, pady=3)

        # body
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=14)

        # ── left panel ─────────────────────────────────────────
        left = tk.Frame(body, bg=PANEL, width=340)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        tk.Label(left, text="Image Preview", font=FONT_LABEL,
                 bg=PANEL, fg=SUBTEXT).pack(pady=(14, 4))

        self._canvas = tk.Canvas(left, width=300, height=300,
                                 bg=CARD, highlightthickness=0)
        self._canvas.pack(pady=6)
        self._draw_placeholder()

        self._img_name = tk.Label(left, text="No image loaded",
                                  font=FONT_SMALL, bg=PANEL, fg=SUBTEXT,
                                  wraplength=290)
        self._img_name.pack(pady=4)

        # buttons
        bf = tk.Frame(left, bg=PANEL)
        bf.pack(pady=10)

        self._btn_load = HoverButton(
            bf, "📂  Load Image", self._load_image,
            color=ACCENT2, hover="#1a5090", width=140, height=42)
        self._btn_load.grid(row=0, column=0, padx=6, pady=4)

        self._btn_predict = HoverButton(
            bf, "🔍  Predict", self._predict,
            color=ACCENT, hover=BTN_HOVER, width=140, height=42)
        self._btn_predict.grid(row=0, column=1, padx=6, pady=4)
        self._btn_predict.set_state(False)

        self._btn_reset = HoverButton(
            bf, "🔄  Reset", self._reset,
            color="#2d2d4e", hover="#3d3d6e", width=300, height=42)
        self._btn_reset.grid(row=1, column=0, columnspan=2, pady=4)

        # model row
        mf = tk.Frame(left, bg=PANEL)
        mf.pack(fill="x", padx=12, pady=(2, 0))
        tk.Label(mf, text="Model:", font=FONT_SMALL,
                 bg=PANEL, fg=SUBTEXT).pack(side="left")
        self._model_lbl = tk.Label(mf, text="Waiting for TF...",
                                   font=FONT_SMALL, bg=PANEL, fg=SUBTEXT,
                                   wraplength=200, anchor="w")
        self._model_lbl.pack(side="left", padx=6)

        # ── right panel ────────────────────────────────────────
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(16, 0))

        tk.Label(right, text="Prediction Results", font=FONT_LABEL,
                 bg=BG, fg=SUBTEXT).pack(anchor="w", pady=(0, 6))

        res_wrap = tk.Frame(right, bg=PANEL)
        res_wrap.pack(fill="both", expand=True)

        self._res_canvas = tk.Canvas(res_wrap, bg=PANEL, highlightthickness=0)
        sb = tk.Scrollbar(res_wrap, orient="vertical",
                          command=self._res_canvas.yview,
                          bg=PANEL, troughcolor=PANEL)
        self._res_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._res_canvas.pack(side="left", fill="both", expand=True)

        self._res_inner = tk.Frame(self._res_canvas, bg=PANEL)
        self._res_canvas.create_window((0, 0), window=self._res_inner, anchor="nw")
        self._res_inner.bind(
            "<Configure>",
            lambda e: self._res_canvas.configure(
                scrollregion=self._res_canvas.bbox("all")))

        self._show_idle()

    # ── placeholder & idle ─────────────────────────────────────────────────────
    def _draw_placeholder(self):
        self._canvas.delete("all")
        self._canvas.create_rectangle(0, 0, 300, 300, fill=CARD, outline="")
        self._canvas.create_text(150, 135, text="🖼️", font=("Segoe UI", 52))
        self._canvas.create_text(150, 200, text="Click 'Load Image'",
                                 font=FONT_SMALL, fill=SUBTEXT)

    def _show_idle(self):
        for w in self._res_inner.winfo_children():
            w.destroy()
        tk.Label(self._res_inner,
                 text="🤖\n\nLoad an image then\nclick Predict",
                 font=("Segoe UI", 13), bg=PANEL, fg=SUBTEXT,
                 justify="center").pack(expand=True, pady=70)

    # ── results ────────────────────────────────────────────────────────────────
    def _show_results(self, preds: np.ndarray):
        for w in self._res_inner.winfo_children():
            w.destroy()

        top_idx   = int(np.argmax(preds))
        top_en    = CLASS_NAMES_EN[top_idx]
        top_it    = CLASS_NAMES_IT[top_idx]
        top_conf  = preds[top_idx] * 100
        em        = EMOJI_MAP.get(top_en, "🐾")

        # hero card
        hero = tk.Frame(self._res_inner, bg=CARD)
        hero.pack(fill="x", padx=12, pady=(12, 8))
        tk.Label(hero, text=em, font=("Segoe UI", 42), bg=CARD).pack(pady=(14, 0))
        tk.Label(hero, text=top_en.upper(),
                 font=("Segoe UI", 20, "bold"), bg=CARD, fg=SUCCESS).pack()
        tk.Label(hero, text=f"(folder: {top_it})",
                 font=("Segoe UI", 10), bg=CARD, fg=SUBTEXT).pack()
        tk.Label(hero, text=f"Confidence: {top_conf:.1f}%",
                 font=FONT_CONF, bg=CARD, fg=ACCENT).pack(pady=(2, 14))

        # top-5 bars
        tk.Label(self._res_inner, text="Top-5 Probabilities",
                 font=FONT_LABEL, bg=PANEL, fg=SUBTEXT
                 ).pack(anchor="w", padx=14, pady=(4, 2))

        BAR_W = 200
        for idx in np.argsort(preds)[::-1][:5]:
            en   = CLASS_NAMES_EN[idx]
            it   = CLASS_NAMES_IT[idx]
            conf = preds[idx] * 100
            row  = tk.Frame(self._res_inner, bg=PANEL)
            row.pack(fill="x", padx=14, pady=3)

            tk.Label(row,
                     text=f"{EMOJI_MAP.get(en,'🐾')} {en}",
                     font=FONT_SMALL, bg=PANEL, fg=TEXT,
                     width=11, anchor="w").pack(side="left")

            tk.Label(row, text=f"({it})",
                     font=("Courier", 8), bg=PANEL, fg=SUBTEXT,
                     width=11, anchor="w").pack(side="left")

            bg_bar = tk.Frame(row, bg=CARD, width=BAR_W, height=14)
            bg_bar.pack(side="left", padx=4)
            bg_bar.pack_propagate(False)
            fill_w = max(4, int(BAR_W * conf / 100))
            color  = SUCCESS if idx == top_idx else ACCENT2
            tk.Frame(bg_bar, bg=color, width=fill_w, height=14).place(x=0, y=0)

            tk.Label(row, text=f"{conf:.1f}%",
                     font=FONT_SMALL, bg=PANEL, fg=TEXT, width=6).pack(side="left")

        # full index legend
        tk.Label(self._res_inner,
                 text="── Index map (model output → folder → label) ──",
                 font=("Courier", 8), bg=PANEL, fg="#333355"
                 ).pack(anchor="w", padx=14, pady=(14, 2))
        for i, (it, en) in enumerate(zip(CLASS_NAMES_IT, CLASS_NAMES_EN)):
            color = ACCENT if i == top_idx else "#3a3a5a"
            tk.Label(self._res_inner,
                     text=f"  [{i}] {it:12s} → {en}",
                     font=("Courier", 8), bg=PANEL, fg=color,
                     anchor="w").pack(fill="x", padx=18)

    # ── TF / model ─────────────────────────────────────────────────────────────
    def _load_tf_async(self):
        def _work():
            global tf_module
            self._set_status("⏳  Loading TensorFlow…", SUBTEXT)
            try:
                import tensorflow as _tf
                tf_module = _tf
                self._set_status("⏳  TF ready — loading animal.keras…", SUBTEXT)
                self._load_model_path(self._model_path)
            except Exception as e:
                self._set_status(f"❌  TF error: {e}", ACCENT)
        threading.Thread(target=_work, daemon=True).start()

    def _load_model_path(self, path):
        global keras_model
        try:
            if tf_module is None:
                raise RuntimeError("TensorFlow not ready")
            
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model file '{path}' not found in the current folder!")

            keras_model = tf_module.keras.models.load_model(path)
            self.root.after(0, lambda: self._model_lbl.config(
                text=path, fg=SUCCESS))
            self._set_status("✅  Model loaded", SUCCESS)
            if self._img_path:
                self.root.after(0, lambda: self._btn_predict.set_state(True))
        except Exception as e:
            self.root.after(0, lambda: self._model_lbl.config(text="File Missing/Error", fg=ACCENT))
            self._set_status(f"❌  {e}", ACCENT)

    # ── actions ────────────────────────────────────────────────────────────────
    def _load_image(self):
        path = filedialog.askopenfilename(
            title="Select animal image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                       ("All", "*.*")])
        if not path:
            return
        self._img_path = path
        img = Image.open(path).convert("RGB")
        img.thumbnail((300, 300))
        self._photo = ImageTk.PhotoImage(img)
        self._canvas.delete("all")
        x = (300 - img.width)  // 2
        y = (300 - img.height) // 2
        self._canvas.create_image(x, y, anchor="nw", image=self._photo)
        self._img_name.config(text=os.path.basename(path), fg=TEXT)
        if keras_model is not None:
            self._btn_predict.set_state(True)
        self._show_idle()

    def _predict(self):
        if not self._img_path:
            messagebox.showwarning("No image", "Load an image first.")
            return
        if keras_model is None:
            messagebox.showwarning("No model", f"The model '{self._model_path}' failed to load or is missing.")
            return

        self._btn_predict.set_state(False)
        self._set_status("🔍  Running inference…", SUBTEXT)

        def _work():
            try:
                from tensorflow.keras.applications.resnet50 import preprocess_input
                img = Image.open(self._img_path).convert("RGB").resize(IMG_SIZE)
                arr = np.array(img, dtype="float32")
                arr = preprocess_input(arr)
                arr = np.expand_dims(arr, 0)
                preds = keras_model.predict(arr, verbose=0)[0]
                self.root.after(0, lambda: self._show_results(preds))
                self.root.after(0, lambda: self._set_status("✅  Done!", SUCCESS))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
                self.root.after(0, lambda: self._set_status("❌  Error", ACCENT))
            finally:
                self.root.after(0, lambda: self._btn_predict.set_state(True))

        threading.Thread(target=_work, daemon=True).start()

    def _reset(self):
        self._img_path = None
        self._photo    = None
        self._draw_placeholder()
        self._img_name.config(text="No image loaded", fg=SUBTEXT)
        self._btn_predict.set_state(False)
        self._show_idle()
        self._set_status("🔄  Reset", SUBTEXT)

    def _set_status(self, txt, color=SUBTEXT):
        self.root.after(0, lambda: self._status.config(text=txt, fg=color))


if __name__ == "__main__":
    root = tk.Tk()
    Animals10App(root)
    root.mainloop()