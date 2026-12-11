import os
import time
import tempfile
import threading
import traceback

import cv2
import numpy as np

from kivy.animation import Animation
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import (
    Color,
    Ellipse,
    Line,
    PopMatrix,
    PushMatrix,
    Rectangle,
    RoundedRectangle,
    Scale,
)
from kivy.metrics import dp, sp
from kivy.properties import BooleanProperty, NumericProperty, StringProperty
from kivy.uix.behaviors import ButtonBehavior
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.filechooser import FileChooserIconView
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.screenmanager import FadeTransition, Screen, ScreenManager, SlideTransition
from kivy.uix.stencilview import StencilView
from kivy.uix.widget import Widget
from kivy.utils import get_color_from_hex, platform


# ==============================================================================
# Model Constants & TFLite / Preprocessing Engine (matches Model.ipynb)
# ==============================================================================
MODEL_FILENAME = "signature_backbone.tflite"
LOGO_FILENAME = "Logo.png"
TARGET_SIZE = (128, 384)  # (height, width)
THRESHOLD_3SIG = 0.4347   # Validated DenseNet121 3-signature bank threshold (Model.ipynb Cell 38)
THRESHOLD_1V1 = 0.4982    # Validated DenseNet121 1-vs-1 EER threshold for 3-image consistency check
SCORE_STEEPNESS = 8.0
MIN_GENUINE_PCT = 70.0    # Require >= 70% match for Genuine / Keep (< 70% is Forged / Fix)


def _load_tflite_interpreter(model_path):
    """Load TFLite Interpreter cleanly across Android (tflite_runtime) and desktop."""
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter(model_path=model_path)
    except ImportError:
        pass
    import tensorflow as tf
    return tf.lite.Interpreter(model_path=model_path)


def preprocess_signature_image(path, target_size=TARGET_SIZE):
    """
    Exact preprocessing pipeline from Model.ipynb (`load_gray_image` with
    PRESERVE_STROKE_GRAY=True): RGBA white composite -> illumination normalization ->
    Otsu ink-mask segmentation (preserving stroke gray levels) ->
    connected-components tight crop -> aspect-preserving resize & white padding ->
    RGB float32 scaled to [-1.0, 1.0].
    """
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Could not read image: {path}")

    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        image = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    elif raw.ndim == 3:
        image = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    else:
        image = raw

    max_dim = max(image.shape[:2])
    if max_dim > 1000:
        scale_down = 1000.0 / max_dim
        image = cv2.resize(
            image,
            (max(1, int(round(image.shape[1] * scale_down))), max(1, int(round(image.shape[0] * scale_down)))),
            interpolation=cv2.INTER_AREA,
        )

    bg = cv2.GaussianBlur(image, (51, 51), 0)
    norm = cv2.divide(image, np.maximum(bg, 1), scale=255)
    _, bg_mask = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Preserve normalized stroke gray levels/pressure inside ink mask (white paper outside)
    image = np.where(bg_mask == 255, 255, norm).astype(np.uint8)

    ink_mask = (bg_mask == 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    valid = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] >= 15]
    if valid:
        x1 = min(stats[i, cv2.CC_STAT_LEFT] for i in valid)
        y1 = min(stats[i, cv2.CC_STAT_TOP] for i in valid)
        x2 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in valid)
        y2 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in valid)
        pad = 10
        image = image[
            max(0, y1 - pad):min(image.shape[0], y2 + pad),
            max(0, x1 - pad):min(image.shape[1], x2 + pad),
        ]

    margin = 16
    th, tw = target_size
    h, w = image.shape
    scale = min((th - 2 * margin) / max(h, 1), (tw - 2 * margin) / max(w, 1))
    nh = min(th, max(1, int(round(h * scale))))
    nw = min(tw, max(1, int(round(w * scale))))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)

    top = (th - nh) // 2
    bottom = th - nh - top
    left = (tw - nw) // 2
    right = tw - nw - left
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=255
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB).astype(np.float32)
    return (rgb / 127.5) - 1.0


def dist_to_match_pct(dist, threshold, k=SCORE_STEEPNESS):
    """Convert Euclidean embedding distance to a calibrated [0, 100]% match score."""
    return float(100.0 / (1.0 + np.exp(k * (dist - threshold))))


class SignatureVerifierEngine:
    """Wraps TFLite embedding extraction, 3-signature consistency, and verification."""

    def __init__(self, model_path):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.interpreter = _load_tflite_interpreter(model_path)
        self.interpreter.allocate_tensors()
        self.input_idx = self.interpreter.get_input_details()[0]["index"]
        self.output_idx = self.interpreter.get_output_details()[0]["index"]

    def embed_image(self, image_path):
        tensor = preprocess_signature_image(image_path)
        batch = np.expand_dims(tensor, axis=0).astype(np.float32)
        self.interpreter.set_tensor(self.input_idx, batch)
        self.interpreter.invoke()
        emb = self.interpreter.get_tensor(self.output_idx)[0].copy()
        norm = np.linalg.norm(emb)
        return emb / max(norm, 1e-9)

    def compare_three_references(self, ref_paths, threshold=THRESHOLD_1V1):
        """
        Matches Cell 43 of Model.ipynb: computes 3x3 pairwise distances and
        credibility-weighted compatibility percentages for each of the 3 images.
        """
        embs = np.stack([self.embed_image(p) for p in ref_paths], axis=0)
        dist_mat = np.linalg.norm(embs[:, None, :] - embs[None, :, :], axis=-1)

        pct_mat = np.zeros((3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                if i != j:
                    pct_mat[i, j] = dist_to_match_pct(float(dist_mat[i, j]), threshold)

        credibility = np.array(
            [max(pct_mat[j, k] for k in range(3) if k != j) / 100.0 for j in range(3)]
        ) ** 2

        common_pcts = []
        keep_flags = []
        for i in range(3):
            others = [j for j in range(3) if j != i]
            w = credibility[others]
            scores = pct_mat[i, others]
            if w.sum() > 1e-12:
                score_i = float(np.sum(w * scores) / np.sum(w))
            else:
                score_i = float(np.mean(scores))
            common_pcts.append(score_i)
            keep_flags.append(score_i >= MIN_GENUINE_PCT)

        return {
            "common_pcts": common_pcts,
            "keep_flags": keep_flags,
            "dist_mat": dist_mat,
            "pct_mat": pct_mat,
        }

    def verify_test_signature(self, ref_paths, test_path, threshold=THRESHOLD_3SIG):
        """
        Matches Cells 34 & 42 of Model.ipynb: L2-normalized mean prototype of
        3 reference signatures compared against the test signature.
        """
        ref_embs = np.stack([self.embed_image(p) for p in ref_paths], axis=0)
        proto = ref_embs.mean(axis=0)
        proto = proto / max(np.linalg.norm(proto), 1e-9)

        test_emb = self.embed_image(test_path)
        dist = float(np.linalg.norm(test_emb - proto))
        pct = dist_to_match_pct(dist, threshold)
        is_similar = pct >= MIN_GENUINE_PCT

        return {
            "is_similar": is_similar,
            "match_pct": pct,
            "distance": dist,
            "threshold": threshold,
        }


# ==============================================================================
# Android Orientation & Permissions Helpers
# ==============================================================================
def set_android_orientation(landscape=False):
    """Switch orientation via plyer.orientation with pyjnius fallback; safe on desktop."""
    try:
        from plyer import orientation
        if landscape:
            orientation.set_landscape(reverse=False)
        else:
            orientation.set_portrait()
        return
    except Exception:
        pass

    if platform != "android":
        return
    try:
        from jnius import autoclass
        PythonActivity = autoclass("org.kivy.android.PythonActivity")
        ActivityInfo = autoclass("android.content.pm.ActivityInfo")
        target = (
            ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE
            if landscape
            else ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
        )
        PythonActivity.mActivity.setRequestedOrientation(target)
    except Exception:
        pass


def request_android_permissions_if_needed(callback=None):
    """Request camera and storage/media permissions on Android."""
    if platform != "android":
        if callback:
            callback(True)
        return
    try:
        from android.permissions import Permission, request_permissions
        perms = [Permission.CAMERA]
        for attr in ("READ_MEDIA_IMAGES", "READ_EXTERNAL_STORAGE", "WRITE_EXTERNAL_STORAGE"):
            if hasattr(Permission, attr):
                perms.append(getattr(Permission, attr))

        def _on_result(_perms, grants):
            if callback:
                Clock.schedule_once(lambda _dt: callback(all(grants)), 0)

        request_permissions(perms, _on_result)
    except Exception:
        if callback:
            callback(True)


# ==============================================================================
# Cyber-Ink Color Palette
# ==============================================================================
C_BG = get_color_from_hex("#090D1A")
C_SURFACE = get_color_from_hex("#12182B")
C_SURFACE_ALT = get_color_from_hex("#182038")
C_BORDER = get_color_from_hex("#232D4B")
C_CYAN = get_color_from_hex("#00E5FF")
C_CYAN_TINT = get_color_from_hex("#00E5FF22")
C_VIOLET = get_color_from_hex("#7C4DFF")
C_VIOLET_TINT = get_color_from_hex("#7C4DFF26")
C_MINT = get_color_from_hex("#00E676")
C_MINT_TINT = get_color_from_hex("#00E67622")
C_CRIMSON = get_color_from_hex("#FF5252")
C_CRIMSON_TINT = get_color_from_hex("#FF525222")
C_AMBER = get_color_from_hex("#F59E0B")
C_RED_BTN = get_color_from_hex("#EF4444")
C_PAPER = get_color_from_hex("#F8FAFC")
C_INK = get_color_from_hex("#0F172A")
C_TEXT = get_color_from_hex("#F8FAFC")
C_MUTED = get_color_from_hex("#94A3B8")
C_BACKDROP = get_color_from_hex("#00000099")


# ==============================================================================
# Pure Kivy Styled UI Components
# ==============================================================================
class RoundedButton(ButtonBehavior, BoxLayout):
    """Tactile rounded button with scale-bounce micro-interaction and optional outline."""

    text = StringProperty("")
    scale_val = NumericProperty(1.0)

    def __init__(
        self,
        text="",
        fill_color=C_CYAN,
        border_color=None,
        text_color=C_TEXT,
        font_size=sp(14),
        radius=dp(14),
        bold=True,
        border_width=dp(1.2),
        **kwargs,
    ):
        super().__init__(orientation="horizontal", **kwargs)
        self.text = text
        self.fill_color = list(fill_color)
        self.border_color = list(border_color) if border_color else None
        self.radius_val = radius
        self.border_width = border_width

        with self.canvas.before:
            PushMatrix()
            self._scale = Scale(1.0, 1.0, 1.0, origin=self.center)
            self._bg_color = Color(*self.fill_color)
            self._bg_rect = RoundedRectangle(
                pos=self.pos, size=self.size, radius=[self.radius_val]
            )
            if self.border_color:
                self._bd_color = Color(*self.border_color)
                self._bd_line = Line(
                    rounded_rectangle=(
                        self.x,
                        self.y,
                        self.width,
                        self.height,
                        self.radius_val,
                    ),
                    width=self.border_width,
                )
            else:
                self._bd_color = None
                self._bd_line = None
        with self.canvas.after:
            PopMatrix()

        self.lbl = Label(
            text=text,
            font_size=font_size,
            bold=bold,
            color=text_color,
            halign="center",
            valign="middle",
        )
        self.lbl.bind(size=lambda w, s: setattr(w, "text_size", s))
        self.add_widget(self.lbl)

        self.bind(pos=self._sync_canvas, size=self._sync_canvas, text=self._sync_text)

    def _sync_text(self, *_args):
        self.lbl.text = self.text

    def _sync_canvas(self, *_args):
        self._scale.origin = self.center
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size
        if self._bd_line:
            self._bd_line.rounded_rectangle = (
                self.x,
                self.y,
                self.width,
                self.height,
                self.radius_val,
            )

    def set_style(self, fill_color=None, border_color=None, text_color=None):
        if fill_color is not None:
            self.fill_color = list(fill_color)
            self._bg_color.rgba = self.fill_color
        if border_color is not None and self._bd_color is not None:
            self._bd_color.rgba = list(border_color)
        if text_color is not None:
            self.lbl.color = list(text_color)

    def on_press(self):
        Animation.cancel_all(self._scale)
        Animation(x=0.97, y=0.97, d=0.07, t="out_quad").start(self._scale)
        self.opacity = 0.88

    def on_release(self):
        Animation.cancel_all(self._scale)
        Animation(x=1.0, y=1.0, d=0.14, t="out_back").start(self._scale)
        self.opacity = 1.0


class StatusPill(BoxLayout):
    """Compact rounded status badge."""

    def __init__(
        self,
        text="AI Ready",
        fill_color=C_MINT_TINT,
        border_color=C_MINT,
        text_color=C_MINT,
        font_size=sp(11),
        **kwargs,
    ):
        super().__init__(orientation="horizontal", padding=(dp(10), dp(4)), **kwargs)
        with self.canvas.before:
            self._bg_color = Color(*fill_color)
            self._bg_rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(12)])
            self._bd_color = Color(*border_color)
            self._bd_line = Line(
                rounded_rectangle=(self.x, self.y, self.width, self.height, dp(12)),
                width=dp(1.0),
            )
        self.lbl = Label(
            text=text,
            font_size=font_size,
            bold=True,
            color=text_color,
            halign="center",
            valign="middle",
        )
        self.lbl.bind(size=lambda w, s: setattr(w, "text_size", s))
        self.add_widget(self.lbl)
        self.bind(pos=self._sync, size=self._sync)

    def _sync(self, *_args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size
        self._bd_line.rounded_rectangle = (
            self.x,
            self.y,
            self.width,
            self.height,
            dp(12),
        )

    def update_state(self, text, fill_color, border_color, text_color):
        self.lbl.text = text
        self._bg_color.rgba = list(fill_color)
        self._bd_color.rgba = list(border_color)
        self.lbl.color = list(text_color)


class SignatureSlotCard(ButtonBehavior, BoxLayout):
    """Rounded Cyber-Ink signature slot with empty/filled states, Replace pill, and shake."""

    slot_index = NumericProperty(0)
    image_path = StringProperty("")

    def __init__(self, slot_index, title_text, on_select_callback, is_hero=False, **kwargs):
        super().__init__(orientation="vertical", padding=dp(7), spacing=dp(5), **kwargs)
        self.slot_index = slot_index
        self.on_select_callback = on_select_callback
        self.is_hero = is_hero
        self._empty_border_color = C_VIOLET if is_hero else C_BORDER
        self._filled_border_color = C_CYAN

        with self.canvas.before:
            self._bg_color = Color(*C_SURFACE)
            self._bg_rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(14)])
            self._bd_color = Color(*self._empty_border_color)
            self._bd_line = Line(
                rounded_rectangle=(self.x, self.y, self.width, self.height, dp(14)),
                width=dp(1.3),
            )
        self.bind(pos=self._sync_card, size=self._sync_card)

        self.title_lbl = Label(
            text=title_text,
            size_hint_y=None,
            height=dp(18),
            font_size=sp(11.5 if not is_hero else 12.5),
            bold=True,
            color=C_MUTED,
            halign="center",
            valign="middle",
        )
        self.title_lbl.bind(size=lambda w, s: setattr(w, "text_size", s))
        self.add_widget(self.title_lbl)

        self.preview_box = FloatLayout()
        with self.preview_box.canvas.before:
            self._paper_color = Color(*C_SURFACE_ALT)
            self._paper_rect = RoundedRectangle(
                pos=self.preview_box.pos, size=self.preview_box.size, radius=[dp(10)]
            )
            self._dash_color = Color(*C_BORDER)
            self._dash_line = Line(
                rounded_rectangle=(
                    self.preview_box.x,
                    self.preview_box.y,
                    self.preview_box.width,
                    self.preview_box.height,
                    dp(10),
                ),
                width=dp(1.0),
            )
        self.preview_box.bind(pos=self._sync_preview, size=self._sync_preview)

        self.img_widget = Image(
            source="",
            fit_mode="contain",
            opacity=0.0,
            size_hint=(0.94, 0.90),
            pos_hint={"center_x": 0.5, "center_y": 0.5},
        )
        self.preview_box.add_widget(self.img_widget)

        # Empty-state overlay (+ icon and prompt)
        self.empty_box = BoxLayout(
            orientation="vertical",
            spacing=dp(2),
            size_hint=(1, None),
            height=dp(44),
            pos_hint={"center_x": 0.5, "center_y": 0.5},
        )
        plus_lbl = Label(
            text="+",
            font_size=sp(22 if not is_hero else 26),
            bold=True,
            color=C_CYAN,
            size_hint_y=None,
            height=dp(26),
        )
        tap_lbl = Label(
            text="Tap to Add" if not is_hero else "Tap to Draw or Upload",
            font_size=sp(10.5 if not is_hero else 12),
            color=C_MUTED,
            size_hint_y=None,
            height=dp(16),
        )
        self.empty_box.add_widget(plus_lbl)
        self.empty_box.add_widget(tap_lbl)
        self.preview_box.add_widget(self.empty_box)

        # Filled-state top-right "Replace" pill badge
        self.replace_badge = StatusPill(
            text="Replace",
            fill_color=C_SURFACE,
            border_color=C_CYAN,
            text_color=C_CYAN,
            font_size=sp(9.5),
            size_hint=(None, None),
            size=(dp(56), dp(20)),
            pos_hint={"right": 0.97, "top": 0.96},
            opacity=0.0,
        )
        self.preview_box.add_widget(self.replace_badge)

        self.add_widget(self.preview_box)

    def _sync_card(self, *_args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size
        self._bd_line.rounded_rectangle = (
            self.x,
            self.y,
            self.width,
            self.height,
            dp(14),
        )

    def _sync_preview(self, instance, *_args):
        self._paper_rect.pos = instance.pos
        self._paper_rect.size = instance.size
        self._dash_line.rounded_rectangle = (
            instance.x,
            instance.y,
            instance.width,
            instance.height,
            dp(10),
        )

    def set_image(self, path):
        self.image_path = path or ""
        if self.image_path and os.path.exists(self.image_path):
            self.img_widget.source = self.image_path
            self.img_widget.reload()
            self.img_widget.opacity = 1.0
            self.empty_box.opacity = 0.0
            self.replace_badge.opacity = 0.95
            self._paper_color.rgba = C_PAPER
            self._dash_color.rgba = C_CYAN_TINT
            self._bd_color.rgba = self._filled_border_color
            self.title_lbl.color = C_TEXT
        else:
            self.img_widget.source = ""
            self.img_widget.opacity = 0.0
            self.empty_box.opacity = 1.0
            self.replace_badge.opacity = 0.0
            self._paper_color.rgba = C_SURFACE_ALT
            self._dash_color.rgba = C_BORDER
            self._bd_color.rgba = self._empty_border_color
            self.title_lbl.color = C_MUTED

    def shake_error(self):
        """Quick horizontal shake and crimson border flash for missing-slot validation."""
        Animation.cancel_all(self)
        orig_x = self.x
        shift = dp(8)
        anim = (
            Animation(x=orig_x - shift, d=0.045, t="out_quad")
            + Animation(x=orig_x + shift, d=0.06, t="in_out_quad")
            + Animation(x=orig_x - shift * 0.6, d=0.055, t="in_out_quad")
            + Animation(x=orig_x + shift * 0.6, d=0.055, t="in_out_quad")
            + Animation(x=orig_x, d=0.05, t="out_quad")
        )
        anim.start(self)

        self._bd_color.rgba = C_CRIMSON
        Clock.schedule_once(
            lambda _dt: setattr(
                self._bd_color,
                "rgba",
                self._filled_border_color if self.image_path else self._empty_border_color,
            ),
            0.55,
        )

    def on_release(self):
        self.on_select_callback(self.slot_index)


class SignatureDrawingCanvas(StencilView):
    """Crisp off-white drawing paper with smooth dark-ink strokes and fade-out guide."""

    has_stroke = BooleanProperty(False)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._lines = []
        with self.canvas.before:
            Color(*C_PAPER)
            self._bg_rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(16)])
            self._baseline_color = Color(0.58, 0.64, 0.72, 0.35)
            self._baseline = Line(points=[0, 0, 1, 0], width=dp(1.1))
        self.bind(pos=self._update_bg, size=self._update_bg)

        self.hint_lbl = Label(
            text="Sign here with your finger or stylus",
            font_size=sp(15),
            color=(0.35, 0.42, 0.52, 0.75),
            halign="center",
            valign="middle",
        )
        self.add_widget(self.hint_lbl)

    def _update_bg(self, *_args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size
        pad_x = dp(32)
        base_y = self.y + self.height * 0.28
        self._baseline.points = [self.x + pad_x, base_y, self.right - pad_x, base_y]
        self.hint_lbl.pos = self.pos
        self.hint_lbl.size = self.size

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        if not self.has_stroke:
            Animation(opacity=0.0, d=0.18).start(self.hint_lbl)
        with self.canvas:
            Color(*C_INK)
            line = Line(points=[touch.x, touch.y], width=dp(3.2), cap="round", joint="round")
        touch.ud["sig_line"] = line
        self._lines.append(line)
        self.has_stroke = True
        return True

    def on_touch_move(self, touch):
        if "sig_line" in touch.ud and self.collide_point(*touch.pos):
            touch.ud["sig_line"].points += [touch.x, touch.y]
            return True
        return super().on_touch_move(touch)

    def clear_strokes(self):
        for line in self._lines:
            self.canvas.remove(line)
        self._lines.clear()
        self.has_stroke = False
        Animation(opacity=1.0, d=0.18).start(self.hint_lbl)

    def export_signature_png(self, out_path):
        """Export strokes on clean off-white paper without guide baseline or hint."""
        prev_alpha = self._baseline_color.a
        prev_hint_op = self.hint_lbl.opacity
        self._baseline_color.a = 0.0
        self.hint_lbl.opacity = 0.0
        try:
            self.export_to_png(out_path)
        finally:
            self._baseline_color.a = prev_alpha
            self.hint_lbl.opacity = prev_hint_op


class InteractiveCropWidget(FloatLayout):
    """
    Displays an image with an interactive draggable/resizable crop rectangle
    and maps the crop box back to exact pixel coordinates on confirm.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.image_path = ""
        self.img_w = 1
        self.img_h = 1

        self.crop_x = 0.0
        self.crop_y = 0.0
        self.crop_w = 100.0
        self.crop_h = 100.0
        self._drag_mode = None
        self._drag_start = (0.0, 0.0)
        self._orig_box = (0.0, 0.0, 100.0, 100.0)

        self.img_widget = Image(
            source="",
            fit_mode="contain",
            size_hint=(1, 1),
            pos_hint={"x": 0, "y": 0},
        )
        self.add_widget(self.img_widget)

        self.overlay = Widget(size_hint=(1, 1), pos_hint={"x": 0, "y": 0})
        self.add_widget(self.overlay)
        self.bind(pos=self._on_layout_change, size=self._on_layout_change)

    def load_image(self, path):
        self.image_path = path
        mat = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if mat is None:
            raise ValueError(f"Cannot load image: {path}")
        self.img_h, self.img_w = mat.shape[:2]
        self.img_widget.source = path
        self.img_widget.reload()
        Clock.schedule_once(lambda _dt: self.reset_crop_box(), 0.05)

    def _get_displayed_image_rect(self):
        if self.width <= 0 or self.height <= 0 or self.img_w <= 0 or self.img_h <= 0:
            return self.x, self.y, max(self.width, 1), max(self.height, 1)
        scale = min(self.width / self.img_w, self.height / self.img_h)
        dw = self.img_w * scale
        dh = self.img_h * scale
        dx = self.x + (self.width - dw) / 2.0
        dy = self.y + (self.height - dh) / 2.0
        return dx, dy, dw, dh

    def reset_crop_box(self):
        dx, dy, dw, dh = self._get_displayed_image_rect()
        self.crop_w = dw * 0.8
        self.crop_h = dh * 0.55
        self.crop_x = dx + (dw - self.crop_w) / 2.0
        self.crop_y = dy + (dh - self.crop_h) / 2.0
        self._redraw_overlay()

    def _on_layout_change(self, *_args):
        if self.image_path:
            self.reset_crop_box()

    def _clamp_box(self):
        dx, dy, dw, dh = self._get_displayed_image_rect()
        min_size = dp(36)
        self.crop_w = max(min_size, min(self.crop_w, dw))
        self.crop_h = max(min_size, min(self.crop_h, dh))
        self.crop_x = max(dx, min(self.crop_x, dx + dw - self.crop_w))
        self.crop_y = max(dy, min(self.crop_y, dy + dh - self.crop_h))

    def _redraw_overlay(self):
        self.overlay.canvas.clear()
        dx, dy, dw, dh = self._get_displayed_image_rect()
        cx, cy, cw, ch = self.crop_x, self.crop_y, self.crop_w, self.crop_h
        with self.overlay.canvas:
            Color(0, 0, 0, 0.60)
            Rectangle(pos=(dx, cy + ch), size=(dw, max(0, (dy + dh) - (cy + ch))))
            Rectangle(pos=(dx, dy), size=(dw, max(0, cy - dy)))
            Rectangle(pos=(dx, cy), size=(max(0, cx - dx), ch))
            Rectangle(pos=(cx + cw, cy), size=(max(0, (dx + dw) - (cx + cw)), ch))

            Color(*C_CYAN)
            Line(rectangle=(cx, cy, cw, ch), width=dp(2.0))

            hr = dp(9)
            Color(*C_TEXT)
            for hx, hy in ((cx, cy), (cx + cw, cy), (cx, cy + ch), (cx + cw, cy + ch)):
                RoundedRectangle(pos=(hx - hr, hy - hr), size=(2 * hr, 2 * hr), radius=[dp(4)])

    def on_touch_down(self, touch):
        if not self.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        cx, cy, cw, ch = self.crop_x, self.crop_y, self.crop_w, self.crop_h
        tol = dp(24)
        corners = {
            "bl": (cx, cy),
            "br": (cx + cw, cy),
            "tl": (cx, cy + ch),
            "tr": (cx + cw, cy + ch),
        }
        for name, (hx, hy) in corners.items():
            if abs(touch.x - hx) <= tol and abs(touch.y - hy) <= tol:
                self._drag_mode = name
                self._drag_start = (touch.x, touch.y)
                self._orig_box = (cx, cy, cw, ch)
                return True

        if cx <= touch.x <= cx + cw and cy <= touch.y <= cy + ch:
            self._drag_mode = "move"
            self._drag_start = (touch.x, touch.y)
            self._orig_box = (cx, cy, cw, ch)
            return True
        return super().on_touch_down(touch)

    def on_touch_move(self, touch):
        if self._drag_mode is None:
            return super().on_touch_move(touch)
        dx, dy, dw, dh = self._get_displayed_image_rect()
        ox, oy, ow, oh = self._orig_box
        mx = touch.x - self._drag_start[0]
        my = touch.y - self._drag_start[1]
        min_s = dp(36)

        if self._drag_mode == "move":
            self.crop_x = ox + mx
            self.crop_y = oy + my
        elif self._drag_mode == "bl":
            nx = max(dx, min(ox + mx, ox + ow - min_s))
            ny = max(dy, min(oy + my, oy + oh - min_s))
            self.crop_w = (ox + ow) - nx
            self.crop_h = (oy + oh) - ny
            self.crop_x, self.crop_y = nx, ny
        elif self._drag_mode == "br":
            self.crop_w = max(min_s, min(ow + mx, (dx + dw) - ox))
            ny = max(dy, min(oy + my, oy + oh - min_s))
            self.crop_h = (oy + oh) - ny
            self.crop_y = ny
        elif self._drag_mode == "tl":
            nx = max(dx, min(ox + mx, ox + ow - min_s))
            self.crop_w = (ox + ow) - nx
            self.crop_x = nx
            self.crop_h = max(min_s, min(oh + my, (dy + dh) - oy))
        elif self._drag_mode == "tr":
            self.crop_w = max(min_s, min(ow + mx, (dx + dw) - ox))
            self.crop_h = max(min_s, min(oh + my, (dy + dh) - oy))

        self._clamp_box()
        self._redraw_overlay()
        return True

    def on_touch_up(self, touch):
        if self._drag_mode is not None:
            self._drag_mode = None
            return True
        return super().on_touch_up(touch)

    def save_cropped_image(self, out_path):
        """Crop the original image using the current overlay rectangle and save to out_path."""
        mat = cv2.imread(self.image_path, cv2.IMREAD_UNCHANGED)
        if mat is None:
            raise ValueError(f"Could not read source image: {self.image_path}")

        dx, dy, dw, dh = self._get_displayed_image_rect()
        x1_norm = (self.crop_x - dx) / max(dw, 1e-6)
        x2_norm = (self.crop_x + self.crop_w - dx) / max(dw, 1e-6)
        y_top_norm = ((dy + dh) - (self.crop_y + self.crop_h)) / max(dh, 1e-6)
        y_bot_norm = ((dy + dh) - self.crop_y) / max(dh, 1e-6)

        px1 = max(0, min(self.img_w - 1, int(round(x1_norm * self.img_w))))
        px2 = max(px1 + 1, min(self.img_w, int(round(x2_norm * self.img_w))))
        py1 = max(0, min(self.img_h - 1, int(round(y_top_norm * self.img_h))))
        py2 = max(py1 + 1, min(self.img_h, int(round(y_bot_norm * self.img_h))))

        cropped = mat[py1:py2, px1:px2]
        if not cv2.imwrite(out_path, cropped):
            raise IOError(f"Failed to save cropped image to {out_path}")
        return out_path


# ==============================================================================
# Overlay Components: Bottom Sheet & Error Toast
# ==============================================================================
class BottomSheetMenu(FloatLayout):
    """Translucent backdrop + animated slide-up action sheet."""

    def __init__(self, on_draw, on_camera, on_gallery, **kwargs):
        super().__init__(**kwargs)
        self.on_draw_cb = on_draw
        self.on_camera_cb = on_camera
        self.on_gallery_cb = on_gallery
        self.is_open = False
        self.opacity = 0.0
        self.disabled = True

        with self.canvas.before:
            self._backdrop_color = Color(*C_BACKDROP)
            self._backdrop_rect = Rectangle(pos=self.pos, size=self.size)
        self.bind(pos=self._sync_bg, size=self._sync_bg)

        self.sheet_h = dp(268)
        self.sheet = BoxLayout(
            orientation="vertical",
            padding=dp(16),
            spacing=dp(10),
            size_hint=(1, None),
            height=self.sheet_h,
            pos=(0, -self.sheet_h),
        )
        with self.sheet.canvas.before:
            Color(*C_SURFACE)
            self._sheet_rect = RoundedRectangle(
                pos=self.sheet.pos,
                size=self.sheet.size,
                radius=[dp(22), dp(22), 0, 0],
            )
            Color(*C_BORDER)
            self._sheet_line = Line(
                rounded_rectangle=(
                    self.sheet.x,
                    self.sheet.y,
                    self.sheet.width,
                    self.sheet.height,
                    dp(22),
                ),
                width=dp(1.2),
            )
        self.sheet.bind(pos=self._sync_sheet, size=self._sync_sheet)

        self.title_lbl = Label(
            text="Select Input Method",
            font_size=sp(15),
            bold=True,
            color=C_TEXT,
            size_hint_y=None,
            height=dp(26),
        )
        self.sheet.add_widget(self.title_lbl)

        btn_draw = RoundedButton(
            text="Draw Signature",
            fill_color=C_CYAN_TINT,
            border_color=C_CYAN,
            text_color=C_CYAN,
            size_hint_y=None,
            height=dp(48),
        )
        btn_cam = RoundedButton(
            text="Take Photo",
            fill_color=C_VIOLET_TINT,
            border_color=C_VIOLET,
            text_color=C_TEXT,
            size_hint_y=None,
            height=dp(48),
        )
        btn_gal = RoundedButton(
            text="Choose from Gallery",
            fill_color=C_SURFACE_ALT,
            border_color=C_BORDER,
            text_color=C_TEXT,
            size_hint_y=None,
            height=dp(48),
        )
        btn_cancel = RoundedButton(
            text="Cancel",
            fill_color=(0.14, 0.17, 0.25, 1),
            border_color=C_BORDER,
            text_color=C_MUTED,
            size_hint_y=None,
            height=dp(42),
        )

        btn_draw.bind(on_release=lambda *_: self._pick(self.on_draw_cb))
        btn_cam.bind(on_release=lambda *_: self._pick(self.on_camera_cb))
        btn_gal.bind(on_release=lambda *_: self._pick(self.on_gallery_cb))
        btn_cancel.bind(on_release=lambda *_: self.close())

        for w in (btn_draw, btn_cam, btn_gal, btn_cancel):
            self.sheet.add_widget(w)
        self.add_widget(self.sheet)

    def _sync_bg(self, *_args):
        self._backdrop_rect.pos = self.pos
        self._backdrop_rect.size = self.size

    def _sync_sheet(self, *_args):
        self._sheet_rect.pos = self.sheet.pos
        self._sheet_rect.size = self.sheet.size
        self._sheet_line.rounded_rectangle = (
            self.sheet.x,
            self.sheet.y,
            self.sheet.width,
            self.sheet.height,
            dp(22),
        )

    def open(self, title_text):
        self.title_lbl.text = title_text
        self.is_open = True
        self.disabled = False
        self.sheet.y = -self.sheet_h
        Animation.cancel_all(self)
        Animation.cancel_all(self.sheet)
        Animation(opacity=1.0, d=0.18).start(self)
        Animation(y=0, d=0.22, t="out_cubic").start(self.sheet)

    def close(self, after_cb=None):
        self.is_open = False
        Animation.cancel_all(self)
        Animation.cancel_all(self.sheet)
        anim_s = Animation(y=-self.sheet_h, d=0.18, t="in_cubic")
        anim_o = Animation(opacity=0.0, d=0.18)

        def _done(*_args):
            self.disabled = True
            if after_cb:
                after_cb()

        anim_s.bind(on_complete=_done)
        anim_s.start(self.sheet)
        anim_o.start(self)

    def _pick(self, cb):
        self.close(after_cb=cb)

    def on_touch_down(self, touch):
        if not self.is_open:
            return False
        if self.sheet.collide_point(*touch.pos):
            return super().on_touch_down(touch)
        self.close()
        return True


class ErrorToast(BoxLayout):
    """Animated top validation error toast banner that auto-dismisses after 2.8s."""

    def __init__(self, **kwargs):
        super().__init__(
            orientation="horizontal",
            padding=(dp(14), dp(10)),
            size_hint=(0.92, None),
            height=dp(52),
            pos_hint={"center_x": 0.5},
            opacity=0.0,
            **kwargs,
        )
        self._hide_ev = None
        with self.canvas.before:
            Color(0.18, 0.06, 0.09, 0.96)
            self._bg_rect = RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(14)])
            Color(*C_CRIMSON)
            self._bd_line = Line(
                rounded_rectangle=(self.x, self.y, self.width, self.height, dp(14)),
                width=dp(1.3),
            )
        self.lbl = Label(
            text="",
            font_size=sp(12.5),
            bold=True,
            color=C_TEXT,
            halign="center",
            valign="middle",
        )
        self.lbl.bind(size=lambda w, s: setattr(w, "text_size", s))
        self.add_widget(self.lbl)
        self.bind(pos=self._sync, size=self._sync)

    def _sync(self, *_args):
        self._bg_rect.pos = self.pos
        self._bg_rect.size = self.size
        self._bd_line.rounded_rectangle = (
            self.x,
            self.y,
            self.width,
            self.height,
            dp(14),
        )

    def show_message(self, message, parent_height):
        if self._hide_ev is not None:
            self._hide_ev.cancel()
            self._hide_ev = None
        self.lbl.text = message
        Animation.cancel_all(self)
        self.y = parent_height + dp(10)
        self.opacity = 0.0
        target_y = parent_height - self.height - dp(14)
        (Animation(y=target_y, opacity=1.0, d=0.25, t="out_back")).start(self)
        self._hide_ev = Clock.schedule_once(
            lambda _dt: self.dismiss(parent_height), 2.8
        )

    def dismiss(self, parent_height):
        Animation.cancel_all(self)
        Animation(y=parent_height + dp(10), opacity=0.0, d=0.20, t="in_cubic").start(self)


# ==============================================================================
# Application Screens (SplashScreen, HomeScreen, DrawScreen, CropScreen)
# ==============================================================================
class SplashScreen(Screen):
    """1.2s animated intro screen with logo/emblem glow fade & scale."""

    def __init__(self, app_ref, **kwargs):
        super().__init__(**kwargs)
        self.app_ref = app_ref
        self._scheduled = False

        root = FloatLayout()
        with root.canvas.before:
            Color(*C_BG)
            self._bg = Rectangle(pos=root.pos, size=root.size)
        root.bind(
            pos=lambda w, v: setattr(self._bg, "pos", v),
            size=lambda w, v: setattr(self._bg, "size", v),
        )

        self.card = BoxLayout(
            orientation="vertical",
            spacing=dp(12),
            size_hint=(None, None),
            size=(dp(260), dp(230)),
            pos_hint={"center_x": 0.5, "center_y": 0.52},
            opacity=0.0,
        )
        with self.card.canvas.before:
            PushMatrix()
            self._scale = Scale(0.9, 0.9, 1.0, origin=self.card.center)
        with self.card.canvas.after:
            PopMatrix()
        self.card.bind(pos=self._sync_scale, size=self._sync_scale)

        emblem = FloatLayout(size_hint=(None, None), size=(dp(120), dp(120)), pos_hint={"center_x": 0.5})
        with emblem.canvas.before:
            Color(0.0, 0.90, 1.0, 0.16)
            self._glow = Ellipse(pos=emblem.pos, size=emblem.size)
            Color(*C_CYAN)
            self._ring = Line(circle=(0, 0, dp(56)), width=dp(1.8))
        emblem.bind(pos=self._sync_emblem, size=self._sync_emblem)

        logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), LOGO_FILENAME)
        if os.path.exists(logo_path):
            emblem.add_widget(
                Image(
                    source=logo_path,
                    fit_mode="contain",
                    size_hint=(0.74, 0.74),
                    pos_hint={"center_x": 0.5, "center_y": 0.5},
                )
            )
        else:
            emblem.add_widget(
                Label(text="SV", font_size=sp(32), bold=True, color=C_CYAN)
            )

        title = Label(
            text="Signature Verifier",
            font_size=sp(22),
            bold=True,
            color=C_TEXT,
            size_hint_y=None,
            height=dp(32),
        )
        sub = Label(
            text="Biometric Cyber-Ink AI",
            font_size=sp(12.5),
            color=C_MUTED,
            size_hint_y=None,
            height=dp(20),
        )

        self.card.add_widget(emblem)
        self.card.add_widget(title)
        self.card.add_widget(sub)
        root.add_widget(self.card)
        self.add_widget(root)

    def _sync_scale(self, *_args):
        self._scale.origin = self.card.center

    def _sync_emblem(self, instance, *_args):
        self._glow.pos = instance.pos
        self._glow.size = instance.size
        self._ring.circle = (instance.center_x, instance.center_y, min(instance.width, instance.height) * 0.48)

    def on_enter(self, *_args):
        if self._scheduled:
            return
        self._scheduled = True
        self.card.opacity = 0.0
        self._scale.x = 0.9
        self._scale.y = 0.9
        Animation(opacity=1.0, d=0.65, t="out_cubic").start(self.card)
        Animation(x=1.0, y=1.0, d=0.75, t="out_back").start(self._scale)
        Clock.schedule_once(lambda _dt: self.app_ref.finish_splash(), 1.2)


class HomeScreen(Screen):
    """Main verification dashboard with 3 reference slots, 1 hero test slot, and animations."""

    def __init__(self, app_ref, **kwargs):
        super().__init__(**kwargs)
        self.app_ref = app_ref
        self._pulse_anim = None
        self._count_ev = None

        self.root_float = FloatLayout()
        with self.root_float.canvas.before:
            Color(*C_BG)
            self._bg = Rectangle(pos=self.root_float.pos, size=self.root_float.size)
        self.root_float.bind(
            pos=lambda w, v: setattr(self._bg, "pos", v),
            size=lambda w, v: setattr(self._bg, "size", v),
        )

        body = BoxLayout(orientation="vertical", padding=(dp(14), dp(10)), spacing=dp(10))

        # 1. Top Header Bar
        header = BoxLayout(orientation="horizontal", size_hint_y=None, height=dp(56), spacing=dp(8))
        title_lbl = Label(
            text="Signature Verifier",
            font_size=sp(19),
            bold=True,
            color=C_TEXT,
            halign="left",
            valign="middle",
        )
        title_lbl.bind(size=lambda w, s: setattr(w, "text_size", s))

        self.status_pill = StatusPill(
            text="AI Ready",
            size_hint=(None, None),
            size=(dp(88), dp(28)),
            pos_hint={"center_y": 0.5},
        )
        clear_btn = RoundedButton(
            text="Clear All",
            fill_color=C_SURFACE,
            border_color=C_BORDER,
            text_color=C_MUTED,
            font_size=sp(11.5),
            radius=dp(10),
            size_hint=(None, None),
            size=(dp(76), dp(32)),
            pos_hint={"center_y": 0.5},
        )
        clear_btn.bind(on_release=lambda *_: self.app_ref.clear_all_slots())

        header.add_widget(title_lbl)
        header.add_widget(self.status_pill)
        header.add_widget(clear_btn)
        body.add_widget(header)

        # 2. Upper Reference Section (3 cards + animated score pills below each)
        ref_hdr = Label(
            text="REFERENCE SIGNATURES (3)",
            font_size=sp(11),
            bold=True,
            color=C_MUTED,
            size_hint_y=None,
            height=dp(16),
            halign="left",
            valign="middle",
        )
        ref_hdr.bind(size=lambda w, s: setattr(w, "text_size", s))
        body.add_widget(ref_hdr)

        refs_section = BoxLayout(orientation="vertical", size_hint_y=0.38, spacing=dp(6))
        refs_row = BoxLayout(orientation="horizontal", spacing=dp(10))
        pills_row = BoxLayout(
            orientation="horizontal", spacing=dp(10), size_hint_y=None, height=dp(28)
        )

        self.ref_cards = []
        self.ref_pills = []
        for idx in range(3):
            card = SignatureSlotCard(
                slot_index=idx,
                title_text=f"Ref {idx + 1}",
                on_select_callback=self.app_ref.open_slot_options,
                is_hero=False,
            )
            pill = StatusPill(
                text="--%",
                fill_color=C_SURFACE,
                border_color=C_BORDER,
                text_color=C_MUTED,
                font_size=sp(11),
                opacity=0.45,
            )
            self.ref_cards.append(card)
            self.ref_pills.append(pill)
            refs_row.add_widget(card)
            pills_row.add_widget(pill)

        refs_section.add_widget(refs_row)
        refs_section.add_widget(pills_row)
        body.add_widget(refs_section)

        # 3. Middle Test Signature Hero Section (centered 78% width)
        test_hdr = Label(
            text="TEST SIGNATURE TO VERIFY",
            font_size=sp(11),
            bold=True,
            color=C_MUTED,
            size_hint_y=None,
            height=dp(16),
            halign="center",
            valign="middle",
        )
        test_hdr.bind(size=lambda w, s: setattr(w, "text_size", s))
        body.add_widget(test_hdr)

        mid_wrap = BoxLayout(orientation="horizontal", size_hint_y=0.33)
        mid_wrap.add_widget(Widget(size_hint_x=0.11))
        self.test_card = SignatureSlotCard(
            slot_index=3,
            title_text="Test Signature",
            on_select_callback=self.app_ref.open_slot_options,
            is_hero=True,
            size_hint_x=0.78,
        )
        mid_wrap.add_widget(self.test_card)
        mid_wrap.add_widget(Widget(size_hint_x=0.11))
        body.add_widget(mid_wrap)

        # 4. Animated Verification Result Banner
        self.result_card = BoxLayout(
            orientation="vertical",
            padding=(dp(12), dp(8)),
            spacing=dp(6),
            size_hint_y=None,
            height=dp(74),
            opacity=0.85,
        )
        with self.result_card.canvas.before:
            self._res_bg_color = Color(*C_SURFACE)
            self._res_bg_rect = RoundedRectangle(
                pos=self.result_card.pos, size=self.result_card.size, radius=[dp(14)]
            )
            self._res_bd_color = Color(*C_BORDER)
            self._res_bd_line = Line(
                rounded_rectangle=(
                    self.result_card.x,
                    self.result_card.y,
                    self.result_card.width,
                    self.result_card.height,
                    dp(14),
                ),
                width=dp(1.2),
            )
        self.result_card.bind(pos=self._sync_result_card, size=self._sync_result_card)

        res_top = BoxLayout(orientation="horizontal", spacing=dp(8), size_hint_y=None, height=dp(32))
        self.verdict_pill = StatusPill(
            text="READY",
            fill_color=C_SURFACE_ALT,
            border_color=C_BORDER,
            text_color=C_MUTED,
            size_hint=(None, None),
            size=(dp(106), dp(28)),
        )
        self.score_big_lbl = Label(
            text="Add 3 references & 1 test signature",
            font_size=sp(13.5),
            bold=True,
            color=C_MUTED,
            halign="right",
            valign="middle",
        )
        self.score_big_lbl.bind(size=lambda w, s: setattr(w, "text_size", s))
        res_top.add_widget(self.verdict_pill)
        res_top.add_widget(self.score_big_lbl)

        # Confidence bar
        self.conf_bar = Widget(size_hint_y=None, height=dp(8))
        self._conf_pct = 0.0
        with self.conf_bar.canvas:
            Color(*C_SURFACE_ALT)
            self._bar_bg = RoundedRectangle(
                pos=self.conf_bar.pos, size=self.conf_bar.size, radius=[dp(4)]
            )
            self._bar_fill_color = Color(*C_CYAN)
            self._bar_fill = RoundedRectangle(
                pos=self.conf_bar.pos, size=(0, dp(8)), radius=[dp(4)]
            )
        self.conf_bar.bind(pos=self._sync_bar, size=self._sync_bar)

        self.result_card.add_widget(res_top)
        self.result_card.add_widget(self.conf_bar)
        body.add_widget(self.result_card)

        # 5. Bottom Action Dock (height: dp(64))
        dock = BoxLayout(orientation="horizontal", spacing=dp(10), size_hint_y=None, height=dp(64))
        self.compare_btn = RoundedButton(
            text="Compare Refs",
            fill_color=C_VIOLET_TINT,
            border_color=C_VIOLET,
            text_color=C_TEXT,
            font_size=sp(14.5),
            radius=dp(16),
            size_hint_y=None,
            height=dp(54),
        )
        self.compare_btn.bind(on_release=lambda *_: self.app_ref.run_compare_three())

        self.verify_btn = RoundedButton(
            text="Verify Match",
            fill_color=C_CYAN,
            border_color=C_VIOLET,
            text_color=C_INK,
            font_size=sp(15),
            radius=dp(16),
            size_hint_y=None,
            height=dp(54),
        )
        self.verify_btn.bind(on_release=lambda *_: self.app_ref.run_prediction())

        dock.add_widget(self.compare_btn)
        dock.add_widget(self.verify_btn)
        body.add_widget(dock)

        self.root_float.add_widget(body)

        # Overlay: Bottom Sheet & Error Toast
        self.bottom_sheet = BottomSheetMenu(
            on_draw=self.app_ref._start_drawing,
            on_camera=self.app_ref._start_camera,
            on_gallery=self.app_ref._start_file_picker,
        )
        self.error_toast = ErrorToast()
        self.root_float.add_widget(self.bottom_sheet)
        self.root_float.add_widget(self.error_toast)

        self.add_widget(self.root_float)

    def _sync_result_card(self, *_args):
        self._res_bg_rect.pos = self.result_card.pos
        self._res_bg_rect.size = self.result_card.size
        self._res_bd_line.rounded_rectangle = (
            self.result_card.x,
            self.result_card.y,
            self.result_card.width,
            self.result_card.height,
            dp(14),
        )

    def _sync_bar(self, *_args):
        self._bar_bg.pos = self.conf_bar.pos
        self._bar_bg.size = self.conf_bar.size
        self._bar_fill.pos = self.conf_bar.pos
        self._bar_fill.size = (
            self.conf_bar.width * max(0.0, min(1.0, self._conf_pct / 100.0)),
            self.conf_bar.height,
        )

    def get_slot_card(self, slot_idx):
        return self.ref_cards[slot_idx] if slot_idx < 3 else self.test_card

    def reset_compare_pills(self):
        for pill in self.ref_pills:
            Animation.cancel_all(pill)
            pill.update_state("--%", C_SURFACE, C_BORDER, C_MUTED)
            pill.opacity = 0.45

    def reset_result_banner(self, message="Ready. Tap Verify Match or Compare Refs."):
        if self._count_ev:
            self._count_ev.cancel()
            self._count_ev = None
        self._res_bg_color.rgba = C_SURFACE
        self._res_bd_color.rgba = C_BORDER
        self.verdict_pill.update_state("READY", C_SURFACE_ALT, C_BORDER, C_MUTED)
        self.score_big_lbl.text = message
        self.score_big_lbl.color = C_MUTED
        self._conf_pct = 0.0
        self._sync_bar()

    def start_loading_pulse(self, label="Analyzing..."):
        self.status_pill.update_state(label, C_CYAN_TINT, C_CYAN, C_CYAN)
        Animation.cancel_all(self.status_pill)
        self._pulse_anim = (
            Animation(opacity=0.45, d=0.4) + Animation(opacity=1.0, d=0.4)
        )
        self._pulse_anim.repeat = True
        self._pulse_anim.start(self.status_pill)

    def stop_loading_pulse(self, ready=True):
        if self._pulse_anim:
            self._pulse_anim.stop(self.status_pill)
            self._pulse_anim = None
        self.status_pill.opacity = 1.0
        if ready:
            self.status_pill.update_state("AI Ready", C_MINT_TINT, C_MINT, C_MINT)
        else:
            self.status_pill.update_state("Model Error", C_CRIMSON_TINT, C_CRIMSON, C_CRIMSON)

    def animate_compare_pills(self, common_pcts, keep_flags):
        for i, (pill, pct, keep) in enumerate(zip(self.ref_pills, common_pcts, keep_flags)):
            fill = C_MINT_TINT if keep else C_CRIMSON_TINT
            border = C_MINT if keep else C_CRIMSON
            txt_c = C_MINT if keep else C_CRIMSON
            tag = "KEEP" if keep else "FIX"
            pill.update_state(f"{pct:.0f}% {tag}", fill, border, txt_c)
            pill.opacity = 0.0
            Clock.schedule_once(
                lambda _dt, p=pill: Animation(opacity=1.0, d=0.25, t="out_cubic").start(p),
                i * 0.07,
            )

    def animate_verify_result(self, is_similar, target_pct, distance):
        if self._count_ev:
            self._count_ev.cancel()
            self._count_ev = None

        accent = C_MINT if is_similar else C_CRIMSON
        tint = C_MINT_TINT if is_similar else C_CRIMSON_TINT
        verdict = "SIMILAR" if is_similar else "DIFFERENT"

        self._res_bg_color.rgba = tint
        self._res_bd_color.rgba = accent
        self._bar_fill_color.rgba = accent
        self.verdict_pill.update_state(verdict, tint, accent, accent)
        self.score_big_lbl.color = C_TEXT

        self.result_card.opacity = 0.2
        Animation(opacity=1.0, d=0.28, t="out_cubic").start(self.result_card)

        start_t = time.monotonic()
        duration = 0.45

        def _step(_dt):
            frac = min(1.0, (time.monotonic() - start_t) / duration)
            eased = 1.0 - (1.0 - frac) ** 3
            cur_pct = target_pct * eased
            self._conf_pct = cur_pct
            self._sync_bar()
            self.score_big_lbl.text = f"{cur_pct:.1f}%  (d={distance:.3f})"
            if frac >= 1.0:
                self._count_ev = None
                return False
            return True

        self._count_ev = Clock.schedule_interval(_step, 1.0 / 60.0)

    def show_validation_error(self, message, missing_indices):
        self.error_toast.show_message(message, self.root_float.height)
        for idx in missing_indices:
            self.get_slot_card(idx).shake_error()


class DrawScreen(Screen):
    """Full-screen landscape signature drawing studio with 82% paper & 18% control rail."""

    def __init__(self, app_ref, **kwargs):
        super().__init__(**kwargs)
        self.app_ref = app_ref

        root = BoxLayout(orientation="horizontal", padding=dp(10), spacing=dp(10))
        with root.canvas.before:
            Color(*C_BG)
            self._bg = Rectangle(pos=root.pos, size=root.size)
        root.bind(
            pos=lambda w, v: setattr(self._bg, "pos", v),
            size=lambda w, v: setattr(self._bg, "size", v),
        )

        self.draw_canvas = SignatureDrawingCanvas(size_hint_x=0.82)
        root.add_widget(self.draw_canvas)

        rail = BoxLayout(orientation="vertical", spacing=dp(10), size_hint_x=0.18)
        confirm_btn = RoundedButton(
            text="Confirm",
            fill_color=C_MINT,
            text_color=C_INK,
            font_size=sp(15),
            radius=dp(14),
        )
        confirm_btn.bind(on_release=lambda *_: self._confirm_drawing())

        reset_btn = RoundedButton(
            text="Reset",
            fill_color=C_AMBER,
            text_color=C_INK,
            font_size=sp(15),
            radius=dp(14),
        )
        reset_btn.bind(on_release=lambda *_: self._reset_with_flash())

        back_btn = RoundedButton(
            text="Back",
            fill_color=C_RED_BTN,
            text_color=C_TEXT,
            font_size=sp(15),
            radius=dp(14),
        )
        back_btn.bind(on_release=lambda *_: self.app_ref.go_to_home(direction="right"))

        rail.add_widget(confirm_btn)
        rail.add_widget(reset_btn)
        rail.add_widget(back_btn)
        root.add_widget(rail)

        self.add_widget(root)

    def on_pre_enter(self, *_args):
        self.draw_canvas.clear_strokes()
        set_android_orientation(landscape=True)

    def on_pre_leave(self, *_args):
        set_android_orientation(landscape=False)

    def _reset_with_flash(self):
        self.draw_canvas.clear_strokes()
        self.draw_canvas.opacity = 0.65
        Animation(opacity=1.0, d=0.18, t="out_quad").start(self.draw_canvas)

    def _confirm_drawing(self):
        if not self.draw_canvas.has_stroke:
            self.app_ref.show_popup_error("Empty Canvas", "Please draw a signature before confirming.")
            return
        out_path = self.app_ref.make_slot_temp_path("drawn")
        self.draw_canvas.export_signature_png(out_path)
        self.app_ref.assign_slot_image(self.app_ref.active_slot, out_path)
        self.app_ref.go_to_home(direction="right")


class CropScreen(Screen):
    """Dedicated dark framing & crop screen with Back, Retake, and Crop & Confirm."""

    def __init__(self, app_ref, **kwargs):
        super().__init__(**kwargs)
        self.app_ref = app_ref

        root = BoxLayout(orientation="vertical", padding=dp(12), spacing=dp(10))
        with root.canvas.before:
            Color(*C_BG)
            self._bg = Rectangle(pos=root.pos, size=root.size)
        root.bind(
            pos=lambda w, v: setattr(self._bg, "pos", v),
            size=lambda w, v: setattr(self._bg, "size", v),
        )

        hint = Label(
            text="Frame the signature inside the cyan crop box",
            size_hint_y=None,
            height=dp(26),
            font_size=sp(13),
            bold=True,
            color=C_TEXT,
        )
        root.add_widget(hint)

        self.crop_widget = InteractiveCropWidget()
        root.add_widget(self.crop_widget)

        btn_row = BoxLayout(
            orientation="horizontal", spacing=dp(8), size_hint_y=None, height=dp(52)
        )
        back_btn = RoundedButton(
            text="Back",
            fill_color=C_SURFACE,
            border_color=C_BORDER,
            text_color=C_MUTED,
            font_size=sp(14),
            radius=dp(14),
        )
        back_btn.bind(on_release=lambda *_: self.app_ref.go_to_home(direction="right"))

        retake_btn = RoundedButton(
            text="Retake",
            fill_color=C_VIOLET_TINT,
            border_color=C_VIOLET,
            text_color=C_TEXT,
            font_size=sp(14),
            radius=dp(14),
        )
        retake_btn.bind(on_release=lambda *_: self.app_ref.retake_active_source())

        confirm_btn = RoundedButton(
            text="Crop & Confirm",
            fill_color=C_MINT,
            text_color=C_INK,
            font_size=sp(14),
            radius=dp(14),
        )
        confirm_btn.bind(on_release=lambda *_: self._confirm_crop())

        btn_row.add_widget(back_btn)
        btn_row.add_widget(retake_btn)
        btn_row.add_widget(confirm_btn)
        root.add_widget(btn_row)

        self.add_widget(root)

    def load_source(self, path):
        self.crop_widget.load_image(path)

    def _confirm_crop(self):
        try:
            out_path = self.app_ref.make_slot_temp_path("cropped")
            self.crop_widget.save_cropped_image(out_path)
            self.app_ref.assign_slot_image(self.app_ref.active_slot, out_path)
            self.app_ref.go_to_home(direction="right")
        except Exception as exc:
            self.app_ref.show_popup_error("Crop Error", str(exc))


# ==============================================================================
# Main Kivy Application
# ==============================================================================
class SignatureVerifierApp(App):
    def build(self):
        self.title = "Signature Verifier"
        if platform not in ("android", "ios"):
            Window.size = (420, 780)
        Window.clearcolor = C_BG

        self.slot_paths = [None, None, None, None]  # 0..2 = refs, 3 = test
        self.active_slot = 0
        self.last_input_mode = "gallery"
        self.engine = None
        self._model_error = None
        self._busy = False

        self.cache_dir = os.path.join(
            self.user_data_dir if platform == "android" else tempfile.gettempdir(),
            "sig_verifier_cache",
        )
        os.makedirs(self.cache_dir, exist_ok=True)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidate_paths = [
            os.path.join(base_dir, MODEL_FILENAME),
            os.path.join(base_dir, "..", "models", MODEL_FILENAME),
        ]
        model_path = next(
            (os.path.abspath(p) for p in candidate_paths if os.path.exists(p)),
            candidate_paths[0],
        )
        try:
            self.engine = SignatureVerifierEngine(model_path)
        except Exception as exc:
            self._model_error = str(exc)

        self.sm = ScreenManager(transition=FadeTransition(duration=0.35))
        self.splash_screen = SplashScreen(self, name="splash")
        self.home_screen = HomeScreen(self, name="home")
        self.draw_screen = DrawScreen(self, name="draw")
        self.crop_screen = CropScreen(self, name="crop")

        self.sm.add_widget(self.splash_screen)
        self.sm.add_widget(self.home_screen)
        self.sm.add_widget(self.draw_screen)
        self.sm.add_widget(self.crop_screen)
        self.sm.current = "splash"

        if self.engine is None:
            self.home_screen.stop_loading_pulse(ready=False)
        else:
            self.home_screen.stop_loading_pulse(ready=True)

        return self.sm

    def finish_splash(self):
        if self.sm.current == "splash":
            self.sm.transition = FadeTransition(duration=0.35)
            self.sm.current = "home"

    def make_slot_temp_path(self, prefix):
        return os.path.join(self.cache_dir, f"{prefix}_{int(time.time() * 1000)}.png")

    def go_to_home(self, direction="right"):
        self.sm.transition = SlideTransition(direction=direction, duration=0.22)
        self.sm.current = "home"

    def show_popup_error(self, title, message):
        content = BoxLayout(orientation="vertical", padding=dp(12), spacing=dp(10))
        lbl = Label(text=message, halign="center", valign="middle", color=C_TEXT, font_size=sp(13))
        lbl.bind(size=lambda w, s: setattr(w, "text_size", s))
        ok_btn = RoundedButton(
            text="OK",
            fill_color=C_CYAN,
            text_color=C_INK,
            size_hint_y=None,
            height=dp(42),
        )
        content.add_widget(lbl)
        content.add_widget(ok_btn)
        popup = Popup(title=title, content=content, size_hint=(0.86, 0.34))
        ok_btn.bind(on_release=popup.dismiss)
        popup.open()

    def clear_all_slots(self):
        if self._busy:
            return
        self.slot_paths = [None, None, None, None]
        for idx in range(4):
            self.home_screen.get_slot_card(idx).set_image(None)
        self.home_screen.reset_compare_pills()
        self.home_screen.reset_result_banner("Add 3 references & 1 test signature")

    def assign_slot_image(self, slot_idx, path):
        self.slot_paths[slot_idx] = path
        self.home_screen.get_slot_card(slot_idx).set_image(path)
        if slot_idx < 3:
            self.home_screen.reset_compare_pills()
        self.home_screen.reset_result_banner()

    def open_slot_options(self, slot_idx):
        if self._busy:
            return
        self.active_slot = slot_idx
        slot_name = f"Reference {slot_idx + 1}" if slot_idx < 3 else "Test Signature"
        action = "Replace" if self.slot_paths[slot_idx] else "Set"
        self.home_screen.bottom_sheet.open(f"{action} {slot_name}")

    def _start_drawing(self):
        self.sm.transition = SlideTransition(direction="left", duration=0.22)
        self.sm.current = "draw"

    def retake_active_source(self):
        if self.last_input_mode == "camera":
            self._start_camera()
        else:
            self._start_file_picker()

    def _start_file_picker(self):
        self.last_input_mode = "gallery"

        def _after_perms(_granted):
            if platform == "android":
                try:
                    from plyer import filechooser
                    filechooser.open_file(
                        on_selection=self._on_file_chosen,
                        filters=[["Image files", "*.png", "*.jpg", "*.jpeg", "*.bmp"]],
                    )
                    return
                except Exception:
                    pass
            self._open_kivy_filechooser()

        request_android_permissions_if_needed(_after_perms)

    def _open_kivy_filechooser(self):
        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(8))
        start_dir = os.path.expanduser("~")
        chooser = FileChooserIconView(
            path=start_dir,
            filters=["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG", "*.bmp"],
        )
        box.add_widget(chooser)

        row = BoxLayout(size_hint_y=None, height=dp(44), spacing=dp(8))
        select_btn = RoundedButton(text="Select", fill_color=C_CYAN, text_color=C_INK)
        cancel_btn = RoundedButton(text="Cancel", fill_color=C_SURFACE_ALT, text_color=C_MUTED)
        row.add_widget(select_btn)
        row.add_widget(cancel_btn)
        box.add_widget(row)

        popup = Popup(title="Choose Signature Image", content=box, size_hint=(0.94, 0.86))
        select_btn.bind(
            on_release=lambda *_: (
                popup.dismiss(),
                self._on_file_chosen(chooser.selection),
            )
        )
        cancel_btn.bind(on_release=popup.dismiss)
        popup.open()

    def _on_file_chosen(self, selection):
        if not selection:
            return
        Clock.schedule_once(lambda _dt: self._open_crop_screen(selection[0]), 0)

    def _start_camera(self):
        self.last_input_mode = "camera"

        def _after_perms(granted):
            if not granted:
                self.home_screen.show_validation_error(
                    "Camera permission is required to take a photo.", []
                )
                return
            out_path = self.make_slot_temp_path("camera")
            try:
                from plyer import camera
                camera.take_picture(filename=out_path, on_complete=self._on_camera_complete)
            except Exception as exc:
                self.show_popup_error(
                    "Camera Unavailable",
                    f"Camera capture is not available on this device ({exc}).\nUse 'Choose from Gallery' instead.",
                )

        request_android_permissions_if_needed(_after_perms)

    def _on_camera_complete(self, filepath):
        if filepath and os.path.exists(filepath):
            Clock.schedule_once(lambda _dt: self._open_crop_screen(filepath), 0)

    def _open_crop_screen(self, path):
        try:
            self.crop_screen.load_source(path)
            self.sm.transition = SlideTransition(direction="left", duration=0.22)
            self.sm.current = "crop"
        except Exception as exc:
            self.show_popup_error("Image Load Error", str(exc))

    def _ensure_engine(self):
        if self.engine is None:
            self.show_popup_error(
                "Model Not Loaded",
                self._model_error or f"Could not load {MODEL_FILENAME}.",
            )
            return False
        return True

    def run_compare_three(self):
        if self._busy:
            return
        missing_idx = [i for i in range(3) if not self.slot_paths[i]]
        if missing_idx:
            names = ", ".join(f"Ref {i + 1}" for i in missing_idx)
            self.home_screen.show_validation_error(
                f"Missing signature(s): {names}", missing_idx
            )
            return
        if not self._ensure_engine():
            return

        self._busy = True
        self.home_screen.start_loading_pulse("Comparing...")
        ref_paths = list(self.slot_paths[:3])

        def _worker():
            try:
                res = self.engine.compare_three_references(ref_paths)
                Clock.schedule_once(lambda _dt: self._on_compare_done(res), 0)
            except Exception as exc:
                traceback.print_exc()
                err = str(exc)
                Clock.schedule_once(lambda _dt: self._on_worker_error("Comparison Error", err), 0)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_compare_done(self, res):
        self._busy = False
        self.home_screen.stop_loading_pulse(ready=True)
        self.home_screen.animate_compare_pills(res["common_pcts"], res["keep_flags"])
        if not any(res["keep_flags"]):
            self.home_screen.error_toast.show_message(
                "None of the 3 references match consistently.",
                self.home_screen.root_float.height,
            )

    def run_prediction(self):
        if self._busy:
            return
        missing_idx = [i for i in range(3) if not self.slot_paths[i]]
        if not self.slot_paths[3]:
            missing_idx.append(3)
        if missing_idx:
            names = ", ".join(
                f"Ref {i + 1}" if i < 3 else "Test Signature" for i in missing_idx
            )
            self.home_screen.show_validation_error(
                f"Missing signature(s): {names}", missing_idx
            )
            return
        if not self._ensure_engine():
            return

        self._busy = True
        self.home_screen.start_loading_pulse("Verifying...")
        ref_paths = list(self.slot_paths[:3])
        test_path = self.slot_paths[3]

        def _worker():
            try:
                res = self.engine.verify_test_signature(ref_paths, test_path)
                Clock.schedule_once(lambda _dt: self._on_predict_done(res), 0)
            except Exception as exc:
                traceback.print_exc()
                err = str(exc)
                Clock.schedule_once(lambda _dt: self._on_worker_error("Prediction Error", err), 0)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_predict_done(self, res):
        self._busy = False
        self.home_screen.stop_loading_pulse(ready=True)
        self.home_screen.animate_verify_result(
            res["is_similar"], res["match_pct"], res["distance"]
        )

    def _on_worker_error(self, title, err_msg):
        self._busy = False
        self.home_screen.stop_loading_pulse(ready=self.engine is not None)
        self.show_popup_error(title, err_msg)


if __name__ == "__main__":
    SignatureVerifierApp().run()
