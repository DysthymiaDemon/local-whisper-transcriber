"""Animated CPU limit picker for setup. Only the standard library is available here."""
from __future__ import annotations

import math
import random
import struct
import time
import tkinter as tk
import zlib
from typing import Callable


# Label, CPU ceiling, label ink, track gradient, travel speed (track widths/s).
LEVELS = (
    ("Paused", 0, "#52525b", ("#e9e9ed",) * 3, 0),
    ("Light", 25, "#1667b7", ("#47afff", "#288cf6", "#2684f7"), 0.045),
    ("Medium", 50, "#1062ce", ("#149bff", "#117afa", "#316af9"), 0.18),
    ("High", 75, "#414ed0", ("#0285ff", "#3e6af7", "#6552eb"), 0.52),
    ("Ultra", 100, "#8041df", ("#0285ff", "#684df1", "#a14bf4"), 1.25),
)
LIGHT = 1


def _image(master, width, height, pixel):
    """Small RGBA sprites for Tk 8.6. Build once, then move canvas items each frame."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # PNG row filter
        for x in range(width):
            raw.extend(pixel(x, y))
    header = struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
           chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))
    return tk.PhotoImage(master=master, data=png, format="png")


def _thumb(master, radius):
    center = radius + 5

    def pixel(x, y):
        distance = math.hypot(x - center, y - center)
        if distance <= radius:
            shade = 255 - round(42 * max(0, distance - radius + 1))
            return shade, shade, shade, 255
        shadow = max(0, math.hypot(x - center, y - center - 1) - radius)
        return 25, 25, 52, round(50 * math.exp(-shadow * 0.65))

    return _image(master, 2 * center + 1, 2 * center + 1, pixel)


def _spark(master, level, depth, scale):
    """A bright leading dot with a soft, tapered tail pointing against the motion."""
    tail = round((0, 0, 2, 7, 32)[level] * depth * scale)
    radius = (0.7 + depth * 0.7) * scale
    pad = math.ceil(radius * 3)

    def pixel(x, y):
        dx, dy = x - pad, y - pad
        head = math.exp(-(dx * dx + dy * dy) / (radius * radius))
        glow = 0.18 * math.exp(-(dx * dx + dy * dy) / (5 * radius * radius))
        streak = 0
        if 0 < dx < tail:
            streak = (1 - dx / tail) ** 1.5 * math.exp(-((dy / (radius * 0.76)) ** 2))
        return 255, 255, 255, round(min(1, max(head, streak) + glow) * (95 + 156 * depth))

    return _image(master, tail + pad * 2 + 1, pad * 2 + 1, pixel)


def _rail(master, width, height, colors):
    stops = [bytes.fromhex(color[1:]) for color in colors]
    column = []
    for x in range(width):
        t = 2 * x / (width - 1)
        a, b = stops[:2] if t < 1 else stops[1:]
        column.append(tuple(round(i + (j - i) * (t if t < 1 else t - 1)) for i, j in zip(a, b)))
    r = height / 2

    def pixel(x, y):
        edge = max(0, r - min(x, width - x - 1) - 0.5)
        alpha = min(1, max(0, r + 0.5 - math.hypot(edge, y + 0.5 - r)))
        return *column[x], round(255 * alpha)

    return _image(master, width, height, pixel)


class SetupSpeedSlider(tk.Canvas):
    def __init__(self, parent, change: Callable[[int], bool], *, animate=True):
        self.scale_factor = min(1.6, max(1.0, parent.winfo_fpixels("1i") / 96))
        s = self.scale_factor
        super().__init__(parent, width=180, height=round(91 * s), bg="white", bd=0,
                         highlightthickness=0, takefocus=True, cursor="hand2")
        self.change = change
        self.animate = animate
        self.index = self.resume_index = LIGHT
        self.position = self.percent / 100
        self.dragging = False
        self._timer = None
        self._last = time.monotonic()
        self._travel = 0.0
        self._width = 0
        self._rails = {}
        self._thumbs = [_thumb(self, round(r * s)) for r in (14, 16)]
        self._sparks = [[_spark(self, level, depth, s) for depth in (0.35, 0.68, 1)]
                        for level in range(len(LEVELS))]
        rng = random.Random(740)
        self._stars = [(rng.random(), rng.uniform(-0.72, 0.72), rng.uniform(0.55, 1.2), i % 3)
                       for i in range(38)]
        self.bind("<Configure>", self._layout)
        self.bind("<Map>", self._start)
        self.bind("<Unmap>", self._stop)
        self.bind("<Destroy>", self._stop)
        self.bind("<Button-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<FocusIn>", self._focus)
        self.bind("<FocusOut>", self._focus)
        for key, delta in (("Left", -1), ("Down", -1), ("Right", 1), ("Up", 1)):
            self.bind("<" + key + ">", lambda e, d=delta: self.select(self.index + d))
        self.bind("<Home>", lambda e: self.select(LIGHT))
        self.bind("<End>", lambda e: self.select(len(LEVELS) - 1))
        self.bind("<space>", lambda e: self._toggle_pause())
        self.bind("<m>", lambda e: self.toggle_motion())

    @property
    def percent(self):
        return LEVELS[self.index][1]

    def _layout(self, event):
        s = self.scale_factor
        self._width = max(64, min(round(420 * s), event.width - round(16 * s)))
        self._left = round((event.width - self._width) / 2)
        self._y = round(66 * s)
        self._height = 2 * round(12 * s)
        self.delete("all")
        self._rails.clear()
        self._particle_level = None
        self._base = _rail(self, self._width, self._height, ("#e9e9ed",) * 3)
        self.create_image(self._left, self._y, image=self._base, anchor="w")
        self._fill = tk.PhotoImage(master=self, width=self._width, height=self._height)
        self.create_image(self._left, self._y, image=self._fill, anchor="w")
        self._ticks = []
        for _, percent, *_ in LEVELS:
            x = self._x(percent / 100)
            r = round(2 * s)
            self._ticks.append(self.create_oval(x-r, self._y-r, x+r, self._y+r, outline=""))
        self._particles = [self.create_image(0, 0, anchor="w") for _ in self._stars]
        self._ring = self.create_oval(0, 0, 0, 0, outline="#4285ef", width=2, state="hidden")
        self._knob = self.create_image(0, 0)
        self._name = self.create_text(event.width / 2, 13*s, font=("Segoe UI", -round(16*s), "bold"))
        self._value = self.create_text(event.width / 2, 34*s, font=("Segoe UI", -round(13*s)), fill="#56565f")
        self._pause_x = self._left + 14*s
        self._pause_icon()
        self._reset = self.create_text(self._left + self._width - 14*s, 22*s, text="↺", fill="#74747d",
                                       font=("Segoe UI Symbol", -round(21*s)))
        self._focus()
        self._update_label()
        self._paint()

    def _x(self, position):
        return self._left + round((self._width - self._height) * position + self._height / 2)

    def _focus(self, event=None):
        if self._width:
            focused = self.focus_get() is self and not self.dragging
            self.itemconfigure(self._ring, state="normal" if focused else "hidden")

    def _press(self, event):
        self.focus_set()
        if event.y < self._y - self._height:
            if abs(event.x - self.coords(self._reset)[0]) < 20 * self.scale_factor:
                self.select(LIGHT)
            elif abs(event.x - self._pause_x) < 20 * self.scale_factor:
                self._toggle_pause()
            return
        self.dragging = True
        self._focus()
        self._drag(event)

    def _drag(self, event):
        if self.dragging:
            self.position = max(0, min(1, (event.x - self._x(0)) / (self._width - self._height)))
            self.select(round(self.position * (len(LEVELS) - 1)))

    def _release(self, event):
        if self.dragging:
            self.dragging = False
            self._focus()
            self.select(self.index)

    def select(self, index):
        index = max(0, min(len(LEVELS) - 1, index))
        if index != self.index:
            if self.change(LEVELS[index][1]):
                was_paused = self.percent == 0
                if index == 0:
                    self.resume_index = self.index
                self.index = index
                self._update_label()
                if self.percent == 0:
                    self._stop()
                    self._pause_icon()
                elif was_paused:
                    self._pause_icon()
                    self._start()
            else:
                self.itemconfigure(self._name, text="CPU limit unchanged", fill="#a33b27")
                self.position = self.percent / 100
        if (not self.animate or self.percent == 0) and not self.dragging:
            self.position = self.percent / 100
        self._paint()

    def _update_label(self):
        name, percent, ink, *_ = LEVELS[self.index]
        self.itemconfigure(self._name, text=name, fill=ink)
        self.itemconfigure(self._value, text=f"{percent}% CPU limit" if percent else "Drag right to resume")

    def _paint(self):
        if not self._width:
            return
        x = self._x(self.position)
        if self.index not in self._rails:
            self._rails[self.index] = _rail(self, self._width, self._height, LEVELS[self.index][3])
        fill = x - self._left
        if getattr(self, "_drawn", None) != (self._fill, fill, self.index):
            self._fill.blank()
            self.tk.call(self._fill, "copy", self._rails[self.index], "-from", 0, 0, fill, self._height)
            self._drawn = self._fill, fill, self.index
            for i, item in enumerate(self._ticks):
                self.itemconfigure(item, fill="#acacb5" if i > self.index else "#a7c9ff",
                                   state="hidden" if self.percent == 100 else "normal")
        r = round(18 * self.scale_factor)
        self.coords(self._knob, x, self._y)
        self.itemconfigure(self._knob, image=self._thumbs[self.dragging])
        self.coords(self._ring, x-r, self._y-r, x+r, self._y+r)
        if self._particle_level != self.index:
            for item, star in zip(self._particles, self._stars):
                self.itemconfigure(item, image=self._sparks[self.index][star[3]])
            self._particle_level = self.index
        for item, star in zip(self._particles, self._stars):
            origin, y, speed, depth = star
            spark = self._sparks[self.index][depth]
            offset = (origin - speed * self._travel) % 1 * self._width
            visible = self.percent > 0 and 6 < offset < fill - spark.width() + 6
            if visible:
                self.coords(item, self._left + offset, self._y + y * self._height / 2)
            else:
                self.coords(item, -spark.width(), 0)

    def _pause_icon(self):
        self.delete("pause")
        x, s = self._pause_x, self.scale_factor
        if self.percent:
            for dx in (-3, 3):
                self.create_line(x+dx*s, 17*s, x+dx*s, 27*s, width=round(2*s), capstyle="round",
                                 fill="#74747d", tags="pause")
        else:
            self.create_polygon(x-4*s, 16*s, x+6*s, 22*s, x-4*s, 28*s, fill="#74747d", tags="pause")

    def _toggle_pause(self):
        self.select(self.resume_index if not self.percent else 0)

    def toggle_motion(self):
        self.animate = not self.animate
        if self.animate:
            self._start()
        else:
            self._stop()
            self.position = self.percent / 100
            self._paint()

    def _start(self, event=None):
        if self.animate and self.percent and self._timer is None and self.winfo_ismapped():
            self._last = time.monotonic()
            self._tick()

    def _tick(self):
        now = time.monotonic()
        elapsed = min(now - self._last, 0.08)
        self._last = now
        if not self.dragging:
            target = self.percent / 100
            self.position += (target - self.position) * (1 - math.exp(-22 * elapsed))
            if abs(target - self.position) < 0.001:
                self.position = target
        self._travel += elapsed * LEVELS[self.index][4]
        self._paint()
        self._timer = self.after(24 if self.percent == 100 else 33, self._tick)

    def _stop(self, event=None):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
