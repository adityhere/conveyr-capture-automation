from pathlib import Path

import pytest
import yaml

from conveyor_capture.config import ConfigError, ZoneConfig, load_config, save_calibration
from conveyor_capture.keyspec import parse_key_spec
from conveyor_capture.parsing import parse_value, parse_values, unique_values

ROOT = Path(__file__).resolve().parents[1]


def test_example_config_loads():
    cfg = load_config(ROOT / "config.example.yaml")
    assert cfg.mode == "shadow"
    assert cfg.detection.formats == ["Code128", "Code39"]
    assert cfg.parsing.identifiers["1T"] == "lot"


def test_defaults_without_file():
    cfg = load_config(None, {"calibration_file": None})
    assert cfg.trigger.method == "log_only"


def test_calibration_overrides_zone_and_paths_are_relative(tmp_path):
    (tmp_path / "config.yaml").write_text("zone:\n  trigger_line: 0.2\nlogging:\n  dir: mylogs\n")
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.zone.trigger_line == 0.2
    save_calibration(cfg, ZoneConfig(rect=[10, 20, 300, 200], direction="right_to_left", trigger_line=0.7))
    cfg2 = load_config(tmp_path / "config.yaml")
    assert cfg2.zone.rect == [10, 20, 300, 200]
    assert cfg2.zone.direction == "right_to_left"
    assert cfg2.zone.trigger_line == 0.7
    assert cfg2.resolve_path(cfg2.logging.dir) == tmp_path / "mylogs"


@pytest.mark.parametrize("bad", [
    {"mode": "fast"},
    {"zone": {"direction": "sideways"}},
    {"zone": {"trigger_line": 1.5}},
    {"trigger": {"method": "uia"}},
    {"trigger": {"method": "key", "key": "hyper+x"}},
    {"trigger": {"method": "mouse"}},
    {"source": {"type": "video"}},
])
def test_invalid_config_rejected(bad):
    with pytest.raises((ConfigError, ValueError)):
        load_config(None, {"calibration_file": None, **bad})


def test_unknown_key_warns(caplog, tmp_path):
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"detection": {"formatz": ["Code128"]}}))
    load_config(tmp_path / "c.yaml")
    assert "detection.formatz" in caplog.text


@pytest.mark.parametrize("spec,expected", [
    ("enter", ((), "enter")),
    ("Return", ((), "enter")),
    ("F5", ((), "f5")),
    ("PgDn", ((), "page_down")),
    ("ctrl+shift+c", (("ctrl", "shift"), "c")),
    ("vk:0x22", ((), 0x22)),
])
def test_key_specs(spec, expected):
    k = parse_key_spec(spec)
    assert (k.modifiers, k.key) == expected


def test_data_identifiers():
    ids = load_config(None, {"calibration_file": None}).parsing.identifiers
    assert parse_value("1TLOT2291", ids) == ("lot", "LOT2291")
    assert parse_value("1PXYZ", ids) == ("supplier_part", "XYZ")
    assert parse_value("Q2500", ids) == ("quantity", "2500")
    assert parse_value("12345", ids) is None
    fields = parse_values(["P74HC595D", "Q2500", "S1", "S2"], ids)
    assert fields == {"part": "74HC595D", "quantity": "2500", "serial": ["1", "2"]}
    assert unique_values(["PABC", "S123", "1TLOT"], ["S", "1T"]) == {"S123", "1TLOT"}
    assert unique_values(["PABC"], []) == set()
