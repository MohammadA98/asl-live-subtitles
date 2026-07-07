"""Graphical app for non-technical users (CustomTkinter).

Three tabs:
  * Camera    — live preview, big Start/Stop button, caption readout
  * Calibrate — record samples of your own hands to boost accuracy,
                and record motion signs (hello, thank you, ...) as words
  * Settings  — camera, mirroring, subtitle style, timing
"""

from __future__ import annotations

import string
import threading
import tkinter as tk
from typing import List, Optional

import numpy as np

from asl_subtitles import __version__
from asl_subtitles.classifier import KnnClassifier
from asl_subtitles.config import CALIBRATION_PATH, SIGNS_PATH, AppConfig
from asl_subtitles.motion import MotionSignMatcher
from asl_subtitles import features as F

_LETTERS = [c for c in string.ascii_uppercase if c not in ("J", "Z")] + ["I love you"]


def main() -> None:
    import customtkinter as ctk

    from asl_subtitles.pipeline import Pipeline

    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")

    class App(ctk.CTk):
        PREVIEW_W, PREVIEW_H = 800, 450

        def __init__(self):
            super().__init__()
            self.title(f"ASL Live Subtitles  v{__version__}")
            self.geometry("980x720")
            self.minsize(820, 620)

            self.config_data = AppConfig.load()
            self.pipeline: Optional[Pipeline] = None
            self._preview_image = None
            self._latest_frame: Optional[np.ndarray] = None
            self._frame_lock = threading.Lock()
            self._recording_sign = False
            self._sign_frames: List[np.ndarray] = []

            self.tabs = ctk.CTkTabview(self, anchor="nw")
            self.tabs.pack(fill="both", expand=True, padx=10, pady=10)
            self.tab_cam = self.tabs.add("  Camera  ")
            self.tab_cal = self.tabs.add("  Calibrate  ")
            self.tab_set = self.tabs.add("  Settings  ")

            self._build_camera_tab()
            self._build_calibrate_tab()
            self._build_settings_tab()

            self.protocol("WM_DELETE_WINDOW", self._on_close)
            self.after(33, self._tick)

        # ----------------------------------------------------------- camera tab

        def _build_camera_tab(self):
            top = ctk.CTkFrame(self.tab_cam, fg_color="transparent")
            top.pack(fill="x", pady=(4, 8))

            self.btn_start = ctk.CTkButton(
                top, text="▶  Start", width=140, height=40,
                font=ctk.CTkFont(size=16, weight="bold"),
                command=self._toggle_pipeline)
            self.btn_start.pack(side="left", padx=(4, 12))

            self.status_var = tk.StringVar(value="Ready. Press Start.")
            ctk.CTkLabel(top, textvariable=self.status_var,
                         text_color="#9aa5b1").pack(side="left")

            ctk.CTkButton(top, text="Clear captions", width=120,
                          fg_color="#3a3f4a", hover_color="#4a5060",
                          command=self._clear_captions).pack(side="right", padx=4)
            ctk.CTkButton(top, text="⌫ Backspace", width=110,
                          fg_color="#3a3f4a", hover_color="#4a5060",
                          command=self._backspace).pack(side="right", padx=4)

            self.preview = ctk.CTkLabel(
                self.tab_cam, text="Camera preview will appear here",
                width=self.PREVIEW_W, height=self.PREVIEW_H,
                fg_color="#14161a", corner_radius=8)
            self.preview.pack(pady=4)

            self.caption_var = tk.StringVar(value="")
            ctk.CTkLabel(self.tab_cam, textvariable=self.caption_var,
                         font=ctk.CTkFont(size=20, weight="bold"),
                         wraplength=880).pack(fill="x", pady=(8, 2))

            self.vcam_var = tk.StringVar(value="")
            ctk.CTkLabel(self.tab_cam, textvariable=self.vcam_var,
                         text_color="#7ee2a8").pack()

        def _toggle_pipeline(self):
            if self.pipeline and self.pipeline.running:
                self._stop_pipeline()
            else:
                self._start_pipeline()

        def _start_pipeline(self):
            from asl_subtitles.pipeline import Pipeline

            self._apply_settings_to_config()
            self.pipeline = Pipeline(
                self.config_data,
                on_frame=self._on_frame,
                on_caption=lambda t: self.caption_var.set(t[-120:]),
                on_status=lambda s: self.status_var.set(s),
            )
            self.pipeline.start()
            self.btn_start.configure(text="■  Stop", fg_color="#a33")
            self.status_var.set("Starting camera…")
            self.after(2500, self._report_vcam)

        def _stop_pipeline(self):
            if self.pipeline:
                self.pipeline.stop()
            self.btn_start.configure(text="▶  Start", fg_color=("#3B8ED0", "#1F6AA5"))
            self.status_var.set("Stopped.")
            self.vcam_var.set("")

        def _report_vcam(self):
            p = self.pipeline
            if not p or not p.running:
                return
            if p.vcam is not None and p.vcam.active:
                self.vcam_var.set(
                    f"✓ Virtual camera live: “{p.vcam.device_name}” — "
                    f"select it as your camera in Zoom/Discord")
            elif p.vcam_error:
                from asl_subtitles.virtual_camera import driver_help
                self.vcam_var.set("")
                self.status_var.set("Preview only — no virtual camera driver.")
                self._show_info("Virtual camera not available", driver_help())

        def _clear_captions(self):
            if self.pipeline:
                self.pipeline.engine.clear()
            self.caption_var.set("")

        def _backspace(self):
            if self.pipeline:
                self.pipeline.engine.backspace()
                self.caption_var.set(self.pipeline.engine.text[-120:])

        def _on_frame(self, frame_bgr: np.ndarray):
            with self._frame_lock:
                self._latest_frame = frame_bgr
            if self._recording_sign and self.pipeline:
                lm = self.pipeline.latest_landmarks()
                if lm is not None:
                    self._sign_frames.append(lm)

        def _tick(self):
            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None
            if frame is not None:
                import cv2
                from PIL import Image
                import customtkinter as ctk

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((self.PREVIEW_W, self.PREVIEW_H))
                self._preview_image = ctk.CTkImage(img, size=img.size)
                self.preview.configure(image=self._preview_image, text="")
            self.after(33, self._tick)

        # -------------------------------------------------------- calibrate tab

        def _build_calibrate_tab(self):
            ctk.CTkLabel(
                self.tab_cal,
                text=("Recognition works out of the box, but recording a few samples of "
                      "YOUR hands makes it far more accurate.\n"
                      "Start the camera first, hold a handshape steady, then click "
                      "Capture (5–10 samples per letter is plenty)."),
                justify="left", wraplength=880).pack(anchor="w", padx=8, pady=(4, 10))

            row = ctk.CTkFrame(self.tab_cal, fg_color="transparent")
            row.pack(fill="x", padx=8)

            ctk.CTkLabel(row, text="Letter / handshape:").pack(side="left", padx=(0, 8))
            self.cal_letter = ctk.CTkComboBox(row, values=_LETTERS, width=140)
            self.cal_letter.set("A")
            self.cal_letter.pack(side="left", padx=(0, 12))
            ctk.CTkButton(row, text="📸 Capture sample", command=self._capture_sample
                          ).pack(side="left", padx=4)
            self.cal_count_var = tk.StringVar(value=self._calibration_summary())
            ctk.CTkLabel(self.tab_cal, textvariable=self.cal_count_var,
                         text_color="#9aa5b1").pack(anchor="w", padx=8, pady=(6, 16))

            ctk.CTkLabel(
                self.tab_cal,
                text=("Motion signs (whole words like “hello”, “thank you”, “yes”):\n"
                      "Click Record, perform the sign once (about 1–2 seconds), "
                      "then click Stop. Record each sign 2–3 times."),
                justify="left", wraplength=880).pack(anchor="w", padx=8, pady=(10, 6))

            row2 = ctk.CTkFrame(self.tab_cal, fg_color="transparent")
            row2.pack(fill="x", padx=8)
            ctk.CTkLabel(row2, text="Sign word:").pack(side="left", padx=(0, 8))
            self.sign_name = ctk.CTkEntry(row2, width=180,
                                          placeholder_text="e.g. hello")
            self.sign_name.pack(side="left", padx=(0, 12))
            self.btn_record = ctk.CTkButton(row2, text="● Record sign",
                                            fg_color="#a33", hover_color="#c44",
                                            command=self._toggle_sign_recording)
            self.btn_record.pack(side="left", padx=4)
            self.sign_count_var = tk.StringVar(value=self._signs_summary())
            ctk.CTkLabel(self.tab_cal, textvariable=self.sign_count_var,
                         text_color="#9aa5b1").pack(anchor="w", padx=8, pady=6)

        def _calibration_summary(self) -> str:
            k = KnnClassifier()
            n = k.load(CALIBRATION_PATH)
            return f"Stored handshape samples: {n}"

        def _signs_summary(self) -> str:
            m = MotionSignMatcher()
            m.load(SIGNS_PATH)
            names = ", ".join(sorted(m.templates)) or "none yet"
            return f"Recorded signs: {names}"

        def _capture_sample(self):
            if not (self.pipeline and self.pipeline.running):
                self._show_info("Camera is off", "Start the camera first (Camera tab).")
                return
            lm = self.pipeline.latest_landmarks()
            if lm is None:
                self._show_info("No hand detected",
                                "Hold your hand clearly in front of the camera.")
                return
            label = self.cal_letter.get()
            n = KnnClassifier.add_sample(CALIBRATION_PATH, label,
                                         F.feature_vector(lm))
            self.pipeline.reload_calibration()
            self.cal_count_var.set(f"Saved sample #{n} for “{label}”.  "
                                   + self._calibration_summary())

        def _toggle_sign_recording(self):
            if not (self.pipeline and self.pipeline.running):
                self._show_info("Camera is off", "Start the camera first (Camera tab).")
                return
            if not self._recording_sign:
                name = self.sign_name.get().strip().lower()
                if not name:
                    self._show_info("Name needed", "Type the word for this sign first.")
                    return
                self._sign_frames = []
                self._recording_sign = True
                self.btn_record.configure(text="■ Stop recording")
            else:
                self._recording_sign = False
                self.btn_record.configure(text="● Record sign")
                name = self.sign_name.get().strip().lower()
                if len(self._sign_frames) < 8:
                    self._show_info("Too short",
                                    "Recording was too short — try again, and keep "
                                    "your hand visible while signing.")
                    return
                n = MotionSignMatcher.save_template(SIGNS_PATH, name, self._sign_frames)
                self.pipeline.reload_calibration()
                self.sign_count_var.set(f"Saved take #{n} for “{name}”.  "
                                        + self._signs_summary())

        # --------------------------------------------------------- settings tab

        def _build_settings_tab(self):
            c = self.config_data
            frame = ctk.CTkScrollableFrame(self.tab_set, fg_color="transparent")
            frame.pack(fill="both", expand=True)

            def section(text):
                ctk.CTkLabel(frame, text=text,
                             font=ctk.CTkFont(size=14, weight="bold")
                             ).pack(anchor="w", padx=8, pady=(14, 4))

            section("Camera")
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", padx=8)
            ctk.CTkLabel(row, text="Camera index:").pack(side="left", padx=(0, 8))
            self.set_cam = ctk.CTkComboBox(row, values=[str(i) for i in range(6)], width=90)
            self.set_cam.set(str(c.camera_index))
            self.set_cam.pack(side="left", padx=(0, 16))
            self.set_mirror = ctk.CTkSwitch(row, text="Mirror image")
            (self.set_mirror.select if c.mirror else self.set_mirror.deselect)()
            self.set_mirror.pack(side="left", padx=8)
            self.set_skeleton = ctk.CTkSwitch(row, text="Show hand skeleton")
            (self.set_skeleton.select if c.show_skeleton else self.set_skeleton.deselect)()
            self.set_skeleton.pack(side="left", padx=8)

            section("Output")
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", padx=8)
            self.set_vcam = ctk.CTkSwitch(row, text="Send to virtual camera (Zoom/Discord)")
            (self.set_vcam.select if c.virtual_camera else self.set_vcam.deselect)()
            self.set_vcam.pack(side="left", padx=8)

            section("Subtitles")
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", padx=8)
            ctk.CTkLabel(row, text="Size:").pack(side="left", padx=(0, 8))
            self.set_font = ctk.CTkSlider(row, from_=0.6, to=1.8, width=180)
            self.set_font.set(c.subtitle_font_scale)
            self.set_font.pack(side="left", padx=(0, 16))
            ctk.CTkLabel(row, text="Position:").pack(side="left", padx=(8, 8))
            self.set_pos = ctk.CTkComboBox(row, values=["bottom", "top"], width=110)
            self.set_pos.set(c.subtitle_position)
            self.set_pos.pack(side="left")

            section("Recognition timing")
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", padx=8)
            ctk.CTkLabel(row, text="Letter hold (frames):").pack(side="left", padx=(0, 8))
            self.set_hold = ctk.CTkSlider(row, from_=5, to=25, number_of_steps=20, width=180)
            self.set_hold.set(c.hold_frames)
            self.set_hold.pack(side="left", padx=(0, 16))
            ctk.CTkLabel(row, text="Space after (frames):").pack(side="left", padx=(8, 8))
            self.set_space = ctk.CTkSlider(row, from_=10, to=50, number_of_steps=40, width=180)
            self.set_space.set(c.space_frames)
            self.set_space.pack(side="left")

            ctk.CTkButton(frame, text="Save settings", command=self._save_settings
                          ).pack(anchor="w", padx=8, pady=18)
            ctk.CTkLabel(frame,
                         text="Settings apply the next time you press Start.",
                         text_color="#9aa5b1").pack(anchor="w", padx=8)

        def _apply_settings_to_config(self):
            c = self.config_data
            try:
                c.camera_index = int(self.set_cam.get())
            except ValueError:
                pass
            c.mirror = bool(self.set_mirror.get())
            c.show_skeleton = bool(self.set_skeleton.get())
            c.virtual_camera = bool(self.set_vcam.get())
            c.subtitle_font_scale = float(self.set_font.get())
            c.subtitle_position = self.set_pos.get()
            c.hold_frames = int(self.set_hold.get())
            c.space_frames = int(self.set_space.get())

        def _save_settings(self):
            self._apply_settings_to_config()
            self.config_data.save()
            self.status_var.set("Settings saved.")

        # ------------------------------------------------------------- helpers

        def _show_info(self, title: str, message: str):
            from tkinter import messagebox

            messagebox.showinfo(title, message, parent=self)

        def _on_close(self):
            if self.pipeline:
                self.pipeline.stop()
            self.destroy()

    App().mainloop()


if __name__ == "__main__":
    main()
