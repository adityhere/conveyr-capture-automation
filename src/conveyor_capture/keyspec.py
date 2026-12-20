"""Key specifications such as "enter", "f5", "ctrl+shift+c" or "vk:0x22".

Parsing is pure Python so configs can be validated anywhere; conversion to
pynput objects happens only when keys are actually sent or listened for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

MODIFIERS = {"ctrl", "shift", "alt", "cmd", "win"}

NAMED_KEYS = {
    "enter", "space", "tab", "esc", "backspace", "delete", "insert", "home", "end",
    "page_up", "page_down", "up", "down", "left", "right", "print_screen", "pause",
    "media_play_pause", "media_next", "media_previous", "media_volume_up",
    "media_volume_down", "media_volume_mute", "menu",
    *(f"f{i}" for i in range(1, 25)),
}

ALIASES = {"return": "enter", "escape": "esc", "pgup": "page_up", "pgdn": "page_down",
           "pageup": "page_up", "pagedown": "page_down", "control": "ctrl", "del": "delete",
           "windows": "win", "super": "win"}


@dataclass(frozen=True)
class KeySpec:
    modifiers: tuple
    # A named key ("f5"), a single character ("c") or an int virtual-key code.
    key: Union[str, int]

    def __str__(self) -> str:
        k = f"vk:0x{self.key:02x}" if isinstance(self.key, int) else self.key
        return "+".join([*self.modifiers, k])


def parse_key_spec(spec: str) -> KeySpec:
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Key spec must be a non-empty string")
    parts = [p.strip().lower() for p in spec.split("+")]
    if spec.strip().endswith("++"):  # "ctrl++" means ctrl and the plus key
        parts = parts[:-2] + ["+"]
    *mods, key = parts
    mods = [ALIASES.get(m, m) for m in mods]
    for m in mods:
        if m not in MODIFIERS:
            raise ValueError(f"Unknown modifier {m!r} in key spec {spec!r}")
    if key.startswith("vk:"):
        try:
            code = int(key[3:], 0)
        except ValueError:
            raise ValueError(f"Bad virtual-key code in {spec!r}") from None
        if not 0 < code < 256:
            raise ValueError(f"Virtual-key code out of range in {spec!r}")
        return KeySpec(tuple(mods), code)
    key = ALIASES.get(key, key)
    if key in NAMED_KEYS or len(key) == 1:
        return KeySpec(tuple(mods), key)
    raise ValueError(f"Unknown key {key!r} in key spec {spec!r}")


def to_pynput(spec: KeySpec):
    """Return (modifier_keys, main_key) as pynput objects."""
    from pynput.keyboard import Key, KeyCode

    mod_map = {"ctrl": Key.ctrl, "shift": Key.shift, "alt": Key.alt, "cmd": Key.cmd, "win": Key.cmd}
    mods = [mod_map[m] for m in spec.modifiers]
    if isinstance(spec.key, int):
        main = KeyCode.from_vk(spec.key)
    elif len(spec.key) == 1:
        main = KeyCode.from_char(spec.key)
    else:
        main = getattr(Key, spec.key)
    return mods, main


def describe_pynput_key(key) -> str:
    """Turn a key reported by a pynput listener into a spec usable in the config."""
    name = getattr(key, "name", None)
    if name:
        return ALIASES.get(name, name)
    char = getattr(key, "char", None)
    if char and char.isprintable():
        return char.lower()
    vk: Optional[int] = getattr(key, "vk", None)
    return f"vk:0x{vk:02x}" if vk is not None else str(key)


def matches(spec: KeySpec, key) -> bool:
    """True if a key reported by a pynput listener is the main key of spec."""
    if isinstance(spec.key, int):
        return getattr(key, "vk", None) == spec.key
    return describe_pynput_key(key) == spec.key
