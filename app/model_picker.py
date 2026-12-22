"""Local hardware detection and the setup model chooser. No network or runtime packages."""
from __future__ import annotations

import ctypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Hardware:
    cpu: str
    threads: int
    ram_gib: int
    adapters: tuple[str, ...]
    force_cpu: bool = False
    vulkan_loader: bool = False

    @property
    def amd_gpu(self) -> bool:
        return self.vulkan_loader and not self.force_cpu and any("radeon" in n.lower() for n in self.adapters)

    @property
    def intel_gpu(self) -> bool:
        return not self.force_cpu and any(
            re.search(r"\biris(?:\(r\))?\s+xe\b|\barc\b", name, re.I) for name in self.adapters
        )

    @property
    def description(self) -> str:
        ram = f"{self.ram_gib} GB RAM" if self.ram_gib else "RAM unknown"
        threads = f"{self.threads} threads" if self.threads else "Thread count unknown"
        return f"{self.cpu or 'CPU unknown'}   ·   {threads}   ·   {ram}   ·   {', '.join(self.adapters) or 'GPU unknown'}"


def detect_hardware(adapters: list[str], force_cpu: bool) -> Hardware:
    cpu = ""
    memory = ctypes.c_ulonglong()
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        try:
            if not ctypes.WinDLL("kernel32").GetPhysicallyInstalledSystemMemory(ctypes.byref(memory)):
                memory.value = 0
        except (AttributeError, OSError):
            pass
    loader = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "vulkan-1.dll"
    return Hardware(cpu, os.cpu_count() or 0, int(memory.value // 2**20), tuple(adapters), force_cpu,
                    os.name == "nt" and loader.is_file())


def recommendation(pc: Hardware, installed: str | None = None) -> tuple[str, str]:
    # A reusable CPU model stays available, but should not hide a Radeon upgrade.
    # Working installations bypass the picker on ordinary launches.
    if (pc.amd_gpu and not pc.intel_gpu and pc.ram_gib >= 8
            and not (installed or "").startswith("vulkan-")):
        if pc.ram_gib >= 16:
            return "vulkan-turbo", "AMD Radeon and Vulkan detected. Turbo can use the GPU with automatic CPU fallback."
        return "vulkan-small-en", "AMD Radeon and Vulkan detected. Small English uses less shared memory."
    if (installed and (installed != "intel-openvino" or pc.intel_gpu)
            and (not installed.startswith("vulkan-") or pc.amd_gpu)):
        return installed, "Your verified model is ready to use. No model download needed."
    if pc.intel_gpu:
        return "intel-openvino", "Your Intel GPU can run OpenVINO, leaving the CPU available for meetings."
    if pc.threads >= 8 and pc.ram_gib >= 16 and pc.cpu:
        return "openai-turbo", "Turbo is recommended because this PC has at least 8 CPU threads and 16 GB of RAM."
    return "openai-small-en", "Small English uses less memory and processing time when resources are limited or unknown."


@dataclass(frozen=True)
class Option:
    name: str
    guidance: str
    model_size: str
    setup_space: str  # Approximate free space including packages and temporary copies on a fresh install.


OPTIONS = {
    "vulkan-turbo": Option("Whisper Large V3 Turbo · AMD GPU", "Multilingual with CPU fallback", "2.49 GB", "6 GB"),
    "vulkan-small-en": Option("Whisper Small English · AMD GPU", "English only with CPU fallback", "780 MB", "2.5 GB"),
    "openai-turbo": Option("Whisper Large V3 Turbo", "Multilingual model for detailed transcription", "817 MB", "3.6 GB"),
    "openai-small-en": Option("Whisper Small English", "English only, faster with some loss of accuracy", "247 MB", "2 GB"),
    "cpu-only": Option("Distil Large V3.5", "English only, high accuracy on CPU", "1.52 GB", "4.3 GB"),
    "intel-openvino": Option("OpenVINO Turbo INT8", "Multilingual model accelerated by Intel graphics", "828 MB", "3.6 GB"),
}


def already_installed(key: str, installed: str | None) -> bool:
    """A verified Vulkan installation also contains its complete CPU model."""
    return installed is not None and key in (installed, installed.replace("vulkan-", "openai-"))


def build_picker(parent, pc: Hardware, choices, installed: str | None, on_change: Callable, custom=False):
    """Use a scrollable content area so the Install and Cancel buttons stay reachable at high DPI."""
    import tkinter as tk
    from tkinter import ttk

    canvas = tk.Canvas(parent, bg="white", highlightthickness=0)
    scroll = ttk.Scrollbar(parent, command=canvas.yview)
    canvas.pack(fill="both", expand=True)
    def scroll_visible(first, last):
        scroll.set(first, last)
        if float(first) == 0 and float(last) == 1:
            scroll.pack_forget()
        elif not scroll.winfo_manager():
            scroll.pack(side="right", fill="y", before=canvas)
    canvas.configure(yscrollcommand=scroll_visible)
    panel = tk.Frame(canvas, bg="white")
    item = canvas.create_window(0, 0, window=panel, anchor="nw")
    canvas.bind("<Configure>", lambda e: canvas.itemconfigure(item, width=e.width))
    panel.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

    def wheel(event):
        if canvas.winfo_ismapped() and panel.winfo_height() > canvas.winfo_height():
            canvas.yview_scroll(-int(event.delta / 120), "units")
    parent.winfo_toplevel().bind("<MouseWheel>", wheel, add="+")

    def label(text, color="#435167", size=10, bold=False):
        widget = tk.Label(panel, text=text, anchor="w", justify="left", fg=color, bg="white",
                          font=("Segoe UI", size, "bold" if bold else "normal"))
        widget.pack(fill="x", padx=16, pady=2)
        widget.bind("<Configure>", lambda e: widget.configure(wraplength=max(200, e.width - 8)))
        return widget

    recommended, reason = recommendation(pc, installed)
    label("Keep your custom model" if custom else "Choose a speech model", "#172642", 14, True)
    label(pc.description)
    if custom:
        label("Setup will keep your custom path and install only the required packages.", "#196749")
        return
    label(reason, "#196749")
    selected = tk.StringVar(value=recommended)
    rows = {}
    by_key = {b.key: b for b in choices}

    def refresh():
        key = selected.get()
        for row_key, (frame, radio, subtitle) in rows.items():
            active = key == row_key
            bg = "#eff6ff" if active else "white"
            frame.configure(bg=bg, highlightbackground="#3877c6" if active else "#d9e0ea")
            radio.configure(bg=bg, activebackground=bg, selectcolor=bg)
            subtitle.configure(bg=bg)
        on_change(by_key[key])

    for backend in choices:
        key = backend.key
        vulkan = key.startswith("vulkan-")
        if vulkan and not pc.amd_gpu:
            continue
        option = OPTIONS[key]
        detail = option.guidance
        disabled = key == "intel-openvino" and not pc.intel_gpu
        if disabled:
            detail = "CPU-only mode enabled" if pc.force_cpu else "Requires Intel Iris Xe or Arc graphics"
        provider = "OpenAI + NuGet" if vulkan else "OpenAI" if key.startswith("openai-") else "Hugging Face"
        device = "Vulkan" if vulkan else "Intel GPU" if key == "intel-openvino" else "CPU"
        download = "Installed" if already_installed(key, installed) else backend.model_downloads[0].approx_size
        frame = tk.Frame(panel, highlightthickness=1)
        frame.pack(fill="x", padx=16, pady=5)
        radio = tk.Radiobutton(frame, text=option.name, variable=selected, value=key, command=refresh,
                               anchor="w", font=("Segoe UI", 10, "bold"), fg="#15294a",
                               state="disabled" if disabled else "normal", highlightthickness=0)
        radio.grid(row=0, column=0, sticky="w", padx=5, pady=(6, 0))
        frame.columnconfigure(0, weight=1)
        if key == recommended:
            tk.Label(frame, text="Recommended", fg="#12653e", bg="#d7f6e5", padx=8,
                     font=("Segoe UI", 9, "bold")).grid(row=0, column=1, sticky="e", padx=10)
        subtitle = tk.Label(frame, text=f"{device}  ·  {provider}  ·  {download}  ·  {detail}",
                            anchor="w", fg="#58667b", justify="left", font=("Segoe UI", 9))
        subtitle.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(29, 8), pady=(0, 8))
        subtitle.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(180, e.width - 8)))
        if not disabled:
            for widget in (frame, subtitle):
                widget.bind("<Button-1>", lambda e, r=radio: r.invoke())
        rows[key] = frame, radio, subtitle
    refresh()
