"""MuJoCo window for the module preview: 3D view + a left panel (Tab) with the module's controls.

MuJoCo's classic viewer (mujoco.viewer) has fixed menus that Python cannot change, so this window draws its own
panel with MuJoCo's 2D drawing calls (mjr_label / mjr_text / mjr_rectangle) in a glfw window.
(Corrected 2026-12-03: MuJoCo 4.x also ships MuJoCo Studio (mujoco.studio), whose Python ViewerPlugin can add Dear
ImGui panels; tested on Ubuntu/Wayland: no usable window (force-killed through XWayland), so not used.) preview_module.py
decides what goes into the panel; this file only draws it and handles the mouse and keys.

Mouse (as in MuJoCo): left drag = rotate, right drag = move, scroll or middle drag = zoom; with Shift: rotate/move
horizontally. Shift+Tab = right panel (if given). Drag a panel's inner edge to resize it; hover over a row cut off
with '..' to see its full text. Over a panel: click a row, click a section header to fold it, scroll to scroll the panel. Keys: Tab = panel on/off, Backspace = on_reset callback, Esc = close.
"""

import time

import glfw
import mujoco
import numpy as np

# colours (r, g, b) of the panel, close to MuJoCo's own menus
# Colour is kept for state (research: ISA-101 / WCAG); headers are neutral with a thin light accent. Selected vs
# unselected buttons about 3:1 contrast (WCAG minimum for UI parts); white text on ACTIVE about 5:1.
BG = (0.12, 0.12, 0.13)
TITLE = (0.30, 0.30, 0.34)
SECTION = (0.21, 0.21, 0.24)
ACCENT = (0.62, 0.64, 0.68)
ITEM = (0.15, 0.15, 0.17)
ACTIVE = (0.26, 0.42, 0.80)
ACTIVE_TEXT = (0.55, 0.70, 1.00)  # text colour for "changed" values
TEXT = (1.0, 1.0, 1.0)
DIM = (0.70, 0.70, 0.72)


# ---------------------------------------------------------------- panel items
class Title:
    def __init__(self, text):
        self.text = text


class Section:
    """Header row; click it to fold / unfold the rows below it (up to the next section)."""

    def __init__(self, title, open_=True):
        self.title, self.open = title, open_

    def click(self, frac):
        self.open = not self.open


class Check:
    def __init__(self, label, get, set_):
        self.label, self.get, self.set = label, get, set_

    def click(self, frac):
        self.set(not self.get())


class Choice:
    """Label on the left (label_frac of the row), one box per option on the right. display: {option: shown text}
    for options too long for their box (the value itself stays the same), or a function option -> shown text
    (e.g. a box that shows a live value)."""

    def __init__(self, label, options, get, set_, label_frac=0.5, display=None):
        self.label, self.options, self.get, self.set = label, list(options), get, set_
        self.label_frac, self.display = label_frac, (display if callable(display) else dict(display or {}))

    def shown(self, opt):
        return str(safe(lambda: self.display(opt), opt)) if callable(self.display) else self.display.get(opt, opt)

    def click(self, frac):
        if frac < self.label_frac or not self.options:
            return
        i = int((frac - self.label_frac) / (1 - self.label_frac) * len(self.options))
        self.set(self.options[min(i, len(self.options) - 1)])


class Info:
    """Two left-aligned columns: label | value. get() -> value text, or (text, (r, g, b)). indent: sub-row."""

    def __init__(self, label, get, indent=False, label_frac=0.42):
        self.label, self.get, self.indent, self.label_frac = label, get, indent, label_frac


class Buttons:
    """One row of buttons side by side: [(label, action), ...]."""

    def __init__(self, buttons):
        self.buttons = list(buttons)

    def click(self, frac):
        i = min(int(frac * len(self.buttons)), len(self.buttons) - 1)
        self.buttons[i][1]()


# ---------------------------------------------------------------- drawing (window and offscreen)
def safe(fn, default="-"):
    """Call a row's getter; a missing or renamed YAML field shows as a dash instead of closing the window."""
    try:
        return fn()
    except Exception:  # noqa: BLE001
        return default


def fit(con, text, max_px):
    """Shorten text with '..' so that it fits into max_px (MuJoCo labels do not clip)."""
    text = str(text)
    widths = [con.charWidth[ord(c)] if ord(c) < 127 else con.charWidth[ord("?")] for c in text]
    if sum(widths) <= max_px:
        return text
    dots, total = sum(con.charWidth[ord(".")] for _ in range(2)), 0
    for i, w in enumerate(widths):
        if total + w + dots > max_px:
            return text[:i] + ".."
        total += w
    return text


def text_in(con, rect, text, color, bg, x_px):
    """Left-aligned text in a box (mjr_text works relative to the box mjr_rectangle just drew)."""
    mujoco.mjr_rectangle(rect, *bg, 1.0)
    y = max(0.0, (rect.height - con.charHeight) / 2) / max(rect.height, 1) + 0.12
    mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, text, con, x_px / max(rect.width, 1), y, *color)


class PanelRenderer:
    def __init__(self, items, width_px=430, row_px=34):
        self.items, self.width, self.row = items, width_px, row_px
        self.hits = []  # (y0, y1, item, left, width) in framebuffer pixels, from the top
        self.cut = []   # (y0, y1, left, width, full text) of rows whose text was shortened with '..'
        self.total = 0  # height of all rows, for the scrollbar
        self.offset = 0  # scroll, pixels

    def visible(self):
        shown, open_ = [], True
        for it in self.items:
            if isinstance(it, (Title, Section)):
                shown.append(it)
                open_ = it.open if isinstance(it, Section) else True
            elif open_:
                shown.append(it)
        return shown

    def draw(self, con, height, scale=1.0, x0=0):
        """Draw the panel with its left edge at x0 (pixels); returns its width."""
        w, row, pad = int(self.width * scale), int(self.row * scale), int(6 * scale)
        font = mujoco.mjtFont.mjFONT_NORMAL
        mujoco.mjr_rectangle(mujoco.MjrRect(int(x0), 0, w, height), *BG, 1.0)
        shown = self.visible()
        total = len(shown) * row + 2 * pad
        self.total = total
        self.offset = max(0, min(self.offset, total - height))
        self.hits, self.cut = [], []

        def note_cut(r, shown_text, full_text):
            if shown_text != full_text:
                self.cut.append((height - (r.bottom + r.height), height - r.bottom, r.left, r.width, full_text))
        y = height - pad + self.offset  # top edge of the next row (OpenGL y goes up)
        for it in shown:
            r = mujoco.MjrRect(int(x0) + pad, y - row, w - 2 * pad, row - 2)
            y -= row
            if r.bottom > height or r.bottom + r.height < 0:
                if not isinstance(it, (Title, Info)):
                    self.hits.append((height - (r.bottom + r.height), height - r.bottom, it, r.left, r.width))
                continue
            if isinstance(it, Title):
                mujoco.mjr_label(r, font, fit(con, it.text, r.width - 10), *TITLE, 1.0, *TEXT, con)
            elif isinstance(it, Section):  # neutral header, thin accent bar on the left, title left-aligned
                text_in(con, r, ("-  " if it.open else "+  ") + it.title, TEXT, SECTION, 12 * scale)
                mujoco.mjr_rectangle(mujoco.MjrRect(r.left, r.bottom, max(1, int(4 * scale)), r.height), *ACCENT, 1.0)
            elif isinstance(it, Check):
                on = bool(safe(it.get, False))
                full = ("[x]  " if on else "[  ]  ") + it.label
                shown_t = fit(con, full, r.width - 10)
                mujoco.mjr_label(r, font, shown_t, *(ACTIVE if on else ITEM), 1.0, *TEXT, con)
                note_cut(r, shown_t, it.label)
            elif isinstance(it, Choice):
                lw = int(r.width * it.label_frac)
                label = safe(it.label) if callable(it.label) else it.label  # a function: e.g. the knob's live value
                shown_t = fit(con, label, lw - 14)
                text_in(con, mujoco.MjrRect(r.left, r.bottom, lw - 2, r.height), shown_t, TEXT, BG, 6 * scale)
                note_cut(r, shown_t, label)
                n = max(len(it.options), 1)
                ow = (r.width - lw) // n
                cur = safe(it.get, None)
                for i, opt in enumerate(it.options):
                    mujoco.mjr_label(mujoco.MjrRect(r.left + lw + i * ow, r.bottom, ow - 2, r.height), font,
                                     fit(con, it.shown(opt), ow - 8), *(ACTIVE if opt == cur else ITEM),
                                     1.0, *TEXT, con)
            elif isinstance(it, Info):
                val = safe(it.get)
                text, col = val if isinstance(val, tuple) else (val, TEXT)
                ind = int((24 if it.indent else 6) * scale)
                lw = int(r.width * it.label_frac)
                shown_l, shown_v = fit(con, it.label, lw - ind - 4), fit(con, text, r.width - lw - 10)
                text_in(con, mujoco.MjrRect(r.left, r.bottom, lw, r.height), shown_l, DIM if it.indent else TEXT, BG, ind)
                text_in(con, mujoco.MjrRect(r.left + lw, r.bottom, r.width - lw, r.height), shown_v, col, BG, 4 * scale)
                if shown_l != it.label or shown_v != str(text):
                    note_cut(r, "", f"{it.label}:  {text}")
            elif isinstance(it, Buttons):
                n = len(it.buttons)
                bw = r.width // n
                for i, (label, _) in enumerate(it.buttons):
                    mujoco.mjr_label(mujoco.MjrRect(r.left + i * bw, r.bottom, bw - 2, r.height), font,
                                     fit(con, label, bw - 8), *ITEM, 1.0, *TEXT, con)
            if not isinstance(it, (Title, Info)):
                self.hits.append((height - (r.bottom + r.height), height - r.bottom, it, r.left, r.width))
        if total > height:  # thin scrollbar on the panel's inner edge
            bar_h = max(int(30 * scale), int(height * height / total))
            bar_y = int((height - bar_h) * (1 - self.offset / max(total - height, 1)))
            mujoco.mjr_rectangle(mujoco.MjrRect(int(x0) + w - int(4 * scale), bar_y, int(3 * scale), bar_h), *ACCENT, 0.8)
        return w

    def tooltip(self, x, y_top):
        """Full text of the shortened row under (x, y_top), or None."""
        for y0, y1, left, width, full in self.cut:
            if y0 <= y_top < y1 and left <= x <= left + width:
                return full
        return None

    def click(self, x, y_top):
        for y0, y1, it, left, width in self.hits:
            if y0 <= y_top < y1 and left <= x <= left + width:
                it.click((x - left) / max(width, 1))
                return True
        return False

    def scroll(self, pixels):
        self.offset = max(0, self.offset + int(pixels))


# ---------------------------------------------------------------- window
class Viewer:
    """viewer = Viewer(model, data, items, title); viewer.run(step=..., draw_extra=..., overlays=...)."""

    def __init__(self, model, data, items, title="MuJoCo", size=(1500, 950), panel=True, right_items=None):
        """right_items: optional function returning the right panel's items (rebuilt every frame); Shift+Tab."""
        self.model, self.data = model, data
        if not glfw.init():
            raise RuntimeError("glfw could not start (no display?)")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(size[0], size[1], title, None, None)
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.cam, self.opt = mujoco.MjvCamera(), mujoco.MjvOption()
        self.scn = mujoco.MjvScene(model, maxgeom=20000)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.panel = PanelRenderer(items)
        self.show_panel = panel
        self.right_items = right_items
        self.right = PanelRenderer([], width_px=460)
        self.show_right = False
        self._right_x = None
        self.on_reset = None
        self._buttons = {glfw.MOUSE_BUTTON_LEFT: False, glfw.MOUSE_BUTTON_RIGHT: False,
                         glfw.MOUSE_BUTTON_MIDDLE: False}
        self._last = (0.0, 0.0)
        self._drag = None       # 'left' / 'right' while resizing a panel by its inner edge
        self._mouse = (0.0, 0.0)
        self._resize_cursor = glfw.create_standard_cursor(glfw.HRESIZE_CURSOR)
        self._cursor_set = False
        self._panel_w = 0
        glfw.set_key_callback(self.win, self._key)
        glfw.set_mouse_button_callback(self.win, self._mouse_button)
        glfw.set_cursor_pos_callback(self.win, self._cursor)
        glfw.set_scroll_callback(self.win, self._scroll)

    # ---- input
    def _scale(self):
        fw, _ = glfw.get_framebuffer_size(self.win)
        ww, _ = glfw.get_window_size(self.win)
        return fw / max(ww, 1)

    def _key(self, win, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_TAB and mods & glfw.MOD_SHIFT:
            self.show_right = not self.show_right and self.right_items is not None
        elif key == glfw.KEY_TAB:
            self.show_panel = not self.show_panel
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_BACKSPACE and self.on_reset:
            self.on_reset()

    def _edge(self, x):
        """'left' / 'right' if window-x is on a panel's inner edge (resize handle), else None."""
        s, grip = self._scale(), 6
        if self.show_panel and abs(x * s - self._panel_w) <= grip * s:
            return "left"
        if self._right_x is not None and abs(x * s - self._right_x) <= grip * s:
            return "right"
        return None

    def _mouse_button(self, win, button, action, mods):
        self._buttons[button] = action == glfw.PRESS
        x, y = glfw.get_cursor_pos(win)
        self._last = (x, y)
        if button == glfw.MOUSE_BUTTON_LEFT:
            self._drag = self._edge(x) if action == glfw.PRESS else None
            if self._drag:
                self._buttons[button] = False
                return
        s = self._scale()
        if action == glfw.PRESS and button == glfw.MOUSE_BUTTON_LEFT and self.show_panel:
            if x * s < self._panel_w and self.panel.click(x * s, y * s):
                self._buttons[button] = False  # a click in the panel does not turn the camera
        if action == glfw.PRESS and self._right_x is not None and x * s >= self._right_x:
            self.right.click(x * s, y * s)
            self._buttons[button] = False

    def _cursor(self, win, x, y):
        dx, dy = x - self._last[0], y - self._last[1]
        self._last = (x, y)
        self._mouse = (x, y)
        on_edge = self._drag or self._edge(x)
        if bool(on_edge) != self._cursor_set:  # show the <-> cursor over a resize handle
            glfw.set_cursor(win, self._resize_cursor if on_edge else None)
            self._cursor_set = bool(on_edge)
        if self._drag:  # resize: panel width follows the mouse (window pixels, 260..900)
            ww, _ = glfw.get_window_size(win)
            if self._drag == "left":
                self.panel.width = int(min(max(x, 260), 900))
            else:
                self.right.width = int(min(max(ww - x, 260), 900))
            return
        if not any(self._buttons.values()):
            return
        shift = (glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
                 or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS)
        if self._buttons[glfw.MOUSE_BUTTON_RIGHT]:
            act = mujoco.mjtMouse.mjMOUSE_MOVE_H if shift else mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif self._buttons[glfw.MOUSE_BUTTON_LEFT]:
            act = mujoco.mjtMouse.mjMOUSE_ROTATE_H if shift else mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            act = mujoco.mjtMouse.mjMOUSE_ZOOM
        _, h = glfw.get_window_size(win)
        mujoco.mjv_moveCamera(self.model, act, dx / h, dy / h, self.cam)  # MuJoCo 4.x: no scene argument

    def _scroll(self, win, xoff, yoff):
        x, _ = glfw.get_cursor_pos(win)
        if self.show_panel and x * self._scale() < self._panel_w:
            self.panel.scroll(-yoff * 40 * self._scale())
            return
        if self._right_x is not None and x * self._scale() >= self._right_x:
            self.right.scroll(-yoff * 40 * self._scale())
            return
        mujoco.mjv_moveCamera(self.model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * yoff, self.cam)

    def _draw_tooltip(self, fw, fh, sc):
        """Box with the full text of a shortened row under the mouse."""
        mx, my = self._mouse[0] * sc, self._mouse[1] * sc
        full = None
        if self.show_panel and mx < self._panel_w:
            full = self.panel.tooltip(mx, my)
        elif self._right_x is not None and mx >= self._right_x:
            full = self.right.tooltip(mx, my)
        if not full:
            return
        w = sum(self.con.charWidth[ord(c)] if ord(c) < 127 else self.con.charWidth[ord("?")] for c in full)
        w, h = int(w + 20 * sc), int(self.con.charHeight + 12 * sc)
        x = int(min(mx + 14 * sc, fw - w - 4))
        y = int(max(fh - my - h - 14 * sc, 4))
        mujoco.mjr_rectangle(mujoco.MjrRect(x - 1, y - 1, w + 2, h + 2), *ACCENT, 1.0)
        text_in(self.con, mujoco.MjrRect(x, y, w, h), full, TEXT, TITLE, 10 * sc)

    # ---- loop
    def run(self, step=None, draw_extra=None, overlays=None, fps=60):
        """step(): advance the simulation for one frame; draw_extra(scn): add marker geoms after the scene update;
        overlays(): list of (gridpos, left text, right text) drawn over the 3D view."""
        while not glfw.window_should_close(self.win):
            t0 = time.time()
            if step:
                step()
            fw, fh = glfw.get_framebuffer_size(self.win)
            mujoco.mjv_updateScene(self.model, self.data, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
            if draw_extra:
                draw_extra(self.scn)
            sc = self._scale()
            self._panel_w = int(self.panel.width * sc) if self.show_panel else 0
            right_w = int(self.right.width * sc) if self.show_right else 0
            self._right_x = fw - right_w if self.show_right else None
            view = mujoco.MjrRect(self._panel_w, 0, fw - self._panel_w - right_w, fh)
            mujoco.mjr_render(view, self.scn, self.con)
            if self.show_panel:
                self.panel.draw(self.con, fh, sc)
            if self.show_right:
                self.right.items = self.right_items()
                self.right.draw(self.con, fh, sc, x0=self._right_x)
            for gridpos, a, b in (overlays() if overlays else []):
                mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, gridpos, view, a, b, self.con)
            self._draw_tooltip(fw, fh, sc)
            glfw.swap_buffers(self.win)
            glfw.poll_events()
            time.sleep(max(0.0, 1.0 / fps - (time.time() - t0)))
        self.con.free()
        glfw.terminate()


def render_offscreen(model, data, items, cam, draw_extra=None, overlays=None, size=(1600, 1000), panel=True,
                     right_items=None):
    """Same picture as the window (panel included) as an RGB array; needs an offscreen GL (e.g. MUJOCO_GL=egl)."""
    gl = mujoco.GLContext(*size)
    gl.make_current()
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
    scn, opt = mujoco.MjvScene(model, maxgeom=20000), mujoco.MjvOption()
    mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scn)
    if draw_extra:
        draw_extra(scn)
    w, h = size
    pr = PanelRenderer(items)
    rr = PanelRenderer(right_items or [], width_px=460)
    pw = pr.width if panel else 0
    rw = rr.width if right_items else 0
    view = mujoco.MjrRect(pw, 0, w - pw - rw, h)
    mujoco.mjr_render(view, scn, con)
    if panel:
        pr.draw(con, h)
    if right_items:
        rr.draw(con, h, x0=w - rw)
    for gridpos, a, b in (overlays() if overlays else []):
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, gridpos, view, a, b, con)
    rgb = np.zeros((h, w, 3), np.uint8)
    mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, w, h), con)
    con.free()
    gl.free()
    return np.flipud(rgb)
