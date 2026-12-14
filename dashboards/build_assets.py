"""Generate Coupler.io-inspired 1920x1080 Power BI backgrounds and a styled .pbix copy."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"

W, H = 1920, 1080
SCALE = 2  # Supersample 2x -> 1920x1080 for crisp edges

KPI_GRADIENTS = [
    ((91, 76, 230), (124, 58, 237)),   # Purple
    ((29, 78, 216), (3, 105, 161)),    # Royal Blue
    ((2, 132, 199), (14, 165, 233)),   # Sky Cyan
    ((5, 150, 105), (16, 185, 129)),   # Emerald
    ((225, 29, 72), (244, 63, 94)),    # Coral Rose
]

PAGES_META = [
    ("bg_page1_pulse.png", "Dutch Grid Imbalance Dashboard", 0, True),
    ("bg_page2_weather.png", "Weather & Renewable Cannibalization", 1, False),
    ("bg_page3_forecast.png", "Forecast Error Drives Imbalance Cost", 2, False),
]

TAB_LABELS = ["Executive Pulse", "Weather & Wind", "Forecast Error"]


def _gradient_rect(
    width: int,
    height: int,
    c1: tuple[int, int, int],
    c2: tuple[int, int, int],
    radius: int = 0,
) -> Image.Image:
    """Create a smooth horizontal linear gradient RGBA rectangle with optional rounded corners."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    arr = (1.0 - x) * np.array(c1, dtype=np.float32) + x * np.array(c2, dtype=np.float32)
    arr = np.repeat(arr, height, axis=0).clip(0, 255).astype(np.uint8)
    grad = Image.fromarray(arr, mode="RGB").convert("RGBA")

    if radius > 0:
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, width - 1, height - 1], radius=radius, fill=255)
        grad.putalpha(mask)
    return grad


def render_background(
    dest_path: Path,
    title: str,
    active_tab: int,
    include_kpi_cards: bool,
) -> None:
    """Render a 1920x1080 SaaS-style Power BI background PNG."""
    sw, sh = W * SCALE, H * SCALE
    s = SCALE

    img = Image.new("RGBA", (sw, sh), (207, 225, 247, 255))  # #CFE1F7 outer frame
    draw = ImageDraw.Draw(img)

    # Inner rounded stage shell (#F3F6FC)
    draw.rounded_rectangle(
        [16 * s, 14 * s, 1904 * s, 1066 * s],
        radius=24 * s,
        fill=(243, 246, 252, 255),
    )

    # Top white header strip
    header_mask = Image.new("L", (1888 * s, 90 * s), 0)
    ImageDraw.Draw(header_mask).rounded_rectangle(
        [0, 0, 1888 * s - 1, 120 * s], radius=24 * s, fill=255
    )
    header_img = Image.new("RGBA", (1888 * s, 90 * s), (255, 255, 255, 255))
    header_img.putalpha(header_mask)
    img.alpha_composite(header_img, (16 * s, 14 * s))

    # Subtle header bottom divider
    draw.line([(16 * s, 104 * s), (1904 * s, 104 * s)], fill=(226, 232, 240, 255), width=1 * s)

    # Left icon badge (cyan -> royal blue) + lightning bolt polygon
    badge = _gradient_rect(54 * s, 54 * s, (14, 165, 233), (29, 78, 216), radius=14 * s)
    img.alpha_composite(badge, (36 * s, 32 * s))
    bolt = [
        (67 * s, 41 * s),
        (53 * s, 61 * s),
        (62 * s, 61 * s),
        (59 * s, 77 * s),
        (73 * s, 56 * s),
        (64 * s, 56 * s),
    ]
    draw.polygon(bolt, fill=(255, 255, 255, 255))

    # Header Title & Subtitle
    f_title = ImageFont.truetype(FONT_BOLD, 25 * s)
    f_sub = ImageFont.truetype(FONT_REG, 11 * s)
    f_tab = ImageFont.truetype(FONT_BOLD, 13 * s)
    f_pill = ImageFont.truetype(FONT_BOLD, 12 * s)
    f_foot = ImageFont.truetype(FONT_REG, 12 * s)

    draw.text((104 * s, 28 * s), title, font=f_title, fill=(15, 23, 42, 255))
    draw.text(
        (104 * s, 65 * s),
        "NL GRID & WEATHER WAREHOUSE   •   TENNET 15M   •   NED.NL 10M   •   KNMI EDR 10M",
        font=f_sub,
        fill=(100, 116, 139, 255),
    )

    # Curved navy-to-royal-blue nav strip on top-right
    nav_w, nav_h = 840 * s, 72 * s
    nav_x, nav_y = 1064 * s, 14 * s
    nav_grad = _gradient_rect(nav_w, nav_h, (11, 59, 140), (29, 78, 216), radius=0)
    nav_mask = Image.new("L", (nav_w, nav_h), 0)
    nd = ImageDraw.Draw(nav_mask)
    nd.rounded_rectangle([0, -30 * s, nav_w + 30 * s, nav_h - 1], radius=36 * s, fill=255)
    # Round top-right corner to match stage shell
    shell_corner = Image.new("L", (nav_w, nav_h), 255)
    cd = ImageDraw.Draw(shell_corner)
    cd.rectangle([nav_w - 24 * s, 0, nav_w, 24 * s], fill=0)
    cd.pieslice([nav_w - 48 * s, 0, nav_w, 48 * s], 270, 360, fill=255)
    nav_mask = Image.fromarray(np.minimum(np.array(nav_mask), np.array(shell_corner)))
    nav_grad.putalpha(nav_mask)
    img.alpha_composite(nav_grad, (nav_x, nav_y))

    # Navigation pills inside nav bar
    px = nav_x + 36 * s
    py = nav_y + 16 * s
    for idx, label in enumerate(TAB_LABELS):
        pw = 186 * s
        ph = 40 * s
        if idx == active_tab:
            pill = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            ImageDraw.Draw(pill).rounded_rectangle(
                [0, 0, pw - 1, ph - 1],
                radius=10 * s,
                fill=(255, 255, 255, 55),
                outline=(255, 255, 255, 110),
                width=1 * s,
            )
            img.alpha_composite(pill, (px, py))
            txt_fill = (255, 255, 255, 255)
        else:
            txt_fill = (203, 213, 225, 235)
        bbox = draw.textbbox((0, 0), label, font=f_tab)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((px + (pw - tw) / 2, py + (ph - th) / 2 - 2 * s), label, font=f_tab, fill=txt_fill)
        px += pw + 12 * s

    # Far-right status pill ("Jun - Dec 2026")
    badge_x, badge_y, badge_w, badge_h = 1710 * s, nav_y + 16 * s, 174 * s, 40 * s
    draw.rounded_rectangle(
        [badge_x, badge_y, badge_x + badge_w, badge_y + badge_h],
        radius=10 * s,
        fill=(255, 255, 255, 255),
    )
    pill_txt = "Jun – Dec 2026"
    pb = draw.textbbox((0, 0), pill_txt, font=f_pill)
    draw.text(
        (badge_x + (badge_w - (pb[2] - pb[0])) / 2, badge_y + (badge_h - (pb[3] - pb[1])) / 2 - 2 * s),
        pill_txt,
        font=f_pill,
        fill=(29, 78, 216, 255),
    )

    # Page 1 vibrant gradient KPI card backplates (aligned to x=34, gap=18, w=356, y=122, h=136)
    if include_kpi_cards:
        for i, (c1, c2) in enumerate(KPI_GRADIENTS):
            kx = (34 + i * (356 + 18)) * s
            ky = 122 * s
            kw, kh = 356 * s, 136 * s
            card = _gradient_rect(kw, kh, c1, c2, radius=14 * s)
            img.alpha_composite(card, (kx, ky))

    # Bottom footer gradient banner (y=1022, h=44)
    foot_w, foot_h = 1888 * s, 44 * s
    foot = _gradient_rect(foot_w, foot_h, (67, 56, 202), (29, 78, 216), radius=0)
    fmask = Image.new("L", (foot_w, foot_h), 0)
    ImageDraw.Draw(fmask).rounded_rectangle(
        [0, -24 * s, foot_w - 1, foot_h - 1], radius=24 * s, fill=255
    )
    foot.putalpha(fmask)
    img.alpha_composite(foot, (16 * s, 1022 * s))

    foot_txt = "NL Grid & Weather Portfolio   •   18,436 15-min ISPs   •   DuckDB + dbt Gold + Power BI"
    fb = draw.textbbox((0, 0), foot_txt, font=f_foot)
    draw.text(
        ((sw - (fb[2] - fb[0])) / 2, 1022 * s + (foot_h - (fb[3] - fb[1])) / 2 - 2 * s),
        foot_txt,
        font=f_foot,
        fill=(241, 245, 249, 255),
    )

    out = img.resize((W, H), Image.Resampling.LANCZOS).convert("RGB")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(dest_path, format="PNG", optimize=True)


def _lit(val: str) -> dict:
    return {"expr": {"Literal": {"Value": val}}}


def _color(hex_code: str) -> dict:
    return {"solid": {"color": _lit(f"'{hex_code}'")}}


def _set_title(vc: dict, text: str) -> None:
    objs = vc["visual"].setdefault("visualContainerObjects", {})
    objs["title"] = [
        {
            "properties": {
                "show": _lit("true"),
                "text": _lit(f"'{text}'"),
            }
        }
    ]


def style_pbix(src_pbix: Path, dst_pbix: Path, theme_path: Path, assets_dir: Path) -> None:
    """Create a non-destructive styled .pbix copy with embedded theme, backgrounds, and grid layout."""
    dst_pbix.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_pbix, dst_pbix)

    with zipfile.ZipFile(src_pbix, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}

    # 1. Remove SecurityBindings (powerbi rejects modified PBIX archives if stale SecurityBindings remains)
    items.pop("SecurityBindings", None)

    ct_xml = items["[Content_Types].xml"].decode("utf-8")
    ct_xml = ct_xml.replace('<Override PartName="/SecurityBindings" ContentType="" />', "")
    if 'Extension="png"' not in ct_xml:
        ct_xml = ct_xml.replace(
            '<Default Extension="json" ContentType="" />',
            '<Default Extension="json" ContentType="" /><Default Extension="png" ContentType="image/png" />',
        )
    items["[Content_Types].xml"] = ct_xml.encode("utf-8")

    theme_name = "nl_grid_coupler_theme.json"
    items[f"Report/StaticResources/RegisteredResources/{theme_name}"] = theme_path.read_bytes()

    for bg_file, _, _, _ in PAGES_META:
        items[f"Report/StaticResources/RegisteredResources/{bg_file}"] = (assets_dir / bg_file).read_bytes()

    # 2. Update Report/definition/report.json with custom theme & registered resources
    report_json = json.loads(items["Report/definition/report.json"].decode("utf-8"))
    report_json["themeCollection"]["customTheme"] = {
        "name": theme_name,
        "reportVersionAtImport": {"visual": "2.15.0", "report": "3.4.0", "page": "2.3.1"},
        "type": "RegisteredResources",
    }
    reg_items = [{"name": theme_name, "path": theme_name, "type": "CustomTheme"}]
    for bg_file, _, _, _ in PAGES_META:
        reg_items.append({"name": bg_file, "path": bg_file, "type": "Image"})

    report_json["resourcePackages"] = [
        rp for rp in report_json.get("resourcePackages", []) if rp.get("name") != "RegisteredResources"
    ]
    report_json["resourcePackages"].append(
        {"name": "RegisteredResources", "type": "RegisteredResources", "items": reg_items}
    )
    items["Report/definition/report.json"] = json.dumps(report_json, separators=(",", ":")).encode("utf-8")

    # 3. Attach 1920x1080 background PNG to each page.json via valid PBIR ResourcePackageItem expr
    page_bg_map = {
        "58946f0a92184dcd8ddd": "bg_page1_pulse.png",
        "41ba525d45c0bc871a74": "bg_page2_weather.png",
        "f2634a742c268d854f91": "bg_page3_forecast.png",
    }
    for pid, bg_file in page_bg_map.items():
        pkey = f"Report/definition/pages/{pid}/page.json"
        pjson = json.loads(items[pkey].decode("utf-8"))
        pobjs = pjson.setdefault("objects", {})
        pobjs["background"] = [
            {
                "properties": {
                    "image": {
                        "image": {
                            "name": _lit(f"'{bg_file}'"),
                            "url": {
                                "expr": {
                                    "ResourcePackageItem": {
                                        "PackageName": "RegisteredResources",
                                        "PackageType": 1,
                                        "ItemName": bg_file,
                                    }
                                }
                            },
                            "scaling": _lit("'Fit'"),
                        }
                    },
                    "transparency": _lit("0D"),
                }
            }
        ]
        items[pkey] = json.dumps(pjson, separators=(",", ":")).encode("utf-8")

    # 4. Page 1 ("58946f0a92184dcd8ddd"): Remove duplicate kpi slivers & align cards + charts
    p1_kpi_slivers = {
        "4393dd4eb2f242559024",
        "6e757de2547649463e38",
        "a64e15d91c086871815e",
        "a875f05c055feebd96dc",
        "03a0bc400e36ed457e7d",
    }
    for vid in p1_kpi_slivers:
        items.pop(f"Report/definition/pages/58946f0a92184dcd8ddd/visuals/{vid}/visual.json", None)

    p1_cards = [
        ("d8505e1096c26e1bbd3f", 0),  # Avg Shortage Price
        ("44eab93ab6e47599541a", 1),  # Avg Surplus Price
        ("1b3bbd0a1c970bde2705", 2),  # Imbalance Spread
        ("d1b46f0d5fbc56f7a517", 3),  # % Negative Price ISPs
        ("ea182f1c7d6415cfdc05", 4),  # Chaotic Dual-Pricing Rate %
    ]
    for vid, idx in p1_cards:
        vkey = f"Report/definition/pages/58946f0a92184dcd8ddd/visuals/{vid}/visual.json"
        vc = json.loads(items[vkey].decode("utf-8"))
        vc["position"].update(
            {
                "x": 34 + idx * (356 + 18),
                "y": 122,
                "width": 356,
                "height": 136,
                "z": 1000 + idx * 100,
                "tabOrder": 1000 + idx * 100,
            }
        )
        items[vkey] = json.dumps(vc, separators=(",", ":")).encode("utf-8")

    # Page 1 LineChart: move Surplus from Y2 -> Y and align left half
    vkey_line = "Report/definition/pages/58946f0a92184dcd8ddd/visuals/25f327b0b9a0747fcd81/visual.json"
    vc_line = json.loads(items[vkey_line].decode("utf-8"))
    vc_line["position"].update({"x": 34, "y": 276, "width": 1080, "height": 730, "z": 2000})
    qs = vc_line["visual"]["query"]["queryState"]
    if "Y2" in qs and qs["Y2"].get("projections"):
        qs["Y"]["projections"].extend(qs["Y2"]["projections"])
        del qs["Y2"]
    _set_title(vc_line, "Daily Shortage vs. Surplus Imbalance Price (€/MWh)")
    items[vkey_line] = json.dumps(vc_line, separators=(",", ":")).encode("utf-8")

    # Page 1 Heatmap Matrix
    vkey_piv = "Report/definition/pages/58946f0a92184dcd8ddd/visuals/ee4692f91fce6b523c4d/visual.json"
    vc_piv = json.loads(items[vkey_piv].decode("utf-8"))
    vc_piv["position"].update({"x": 1132, "y": 276, "width": 754, "height": 392, "z": 2100})
    _set_title(vc_piv, "Negative Surplus Price Rate (%): Local Hour × Month")
    items[vkey_piv] = json.dumps(vc_piv, separators=(",", ":")).encode("utf-8")

    # Page 1 Donut
    vkey_don = "Report/definition/pages/58946f0a92184dcd8ddd/visuals/689ed2f6092141c34258/visual.json"
    vc_don = json.loads(items[vkey_don].decode("utf-8"))
    vc_don["position"].update({"x": 1132, "y": 686, "width": 754, "height": 320, "z": 2200})
    _set_title(vc_don, "TenneT Regulation State Split (-1, 0, 1, 2)")
    items[vkey_don] = json.dumps(vc_don, separators=(",", ":")).encode("utf-8")

    # 5. Page 2 ("41ba525d45c0bc871a74"): Clean 4-quadrant + left slicer/map layout & ascending Wind Ramp sort
    p2_layout = {
        "62ee590f20fa34d6cdd7": (34, 122, 460, 118, "Season Filter"),
        "d3449cfe03b7e4070846": (34, 258, 460, 748, "KNMI Stations (Coastal vs. Inland)"),
        "641410d4872728c26f27": (512, 122, 678, 424, "15-min Wind Ramp Volatility vs. Dual-Pricing"),
        "350f5c4ace7b05080490": (1208, 122, 678, 424, "Coastal Wind Speed vs. Negative Price Rate"),
        "60ac6b94cd7078e9e7c4": (512, 564, 1374, 442, "Solar Irradiance vs. Surplus Price (€/MWh)"),
    }
    for vid, (x, y, w, h, title) in p2_layout.items():
        vkey = f"Report/definition/pages/41ba525d45c0bc871a74/visuals/{vid}/visual.json"
        vc = json.loads(items[vkey].decode("utf-8"))
        vc["position"].update({"x": x, "y": y, "width": w, "height": h})
        if vid != "62ee590f20fa34d6cdd7":
            _set_title(vc, title)
        if vid == "641410d4872728c26f27":
            vc["visual"]["query"]["sortDefinition"] = {
                "sort": [
                    {
                        "field": {
                            "Column": {
                                "Expression": {"SourceRef": {"Entity": "fct_grid_imbalance_15m"}},
                                "Property": "Wind Ramp Bucket",
                            }
                        },
                        "direction": "Ascending",
                    }
                ],
            }
        items[vkey] = json.dumps(vc, separators=(",", ":")).encode("utf-8")

    # 6. Page 3 ("f2634a742c268d854f91"): Clean 2-row grid + ascending Renewable Error Bucket sort
    p3_layout = {
        "feef460b18c017115404": (34, 122, 690, 416, "Solar Forecast vs. Actual by Local Hour (MW)"),
        "ac85c8f00b3712b57d0d": (742, 122, 690, 416, "Wind Forecast vs. Actual by Month (MW)"),
        "f53b08b2b34540edfc40": (1450, 122, 436, 416, "Season Filter"),
        "49d58d812abe36fe5382": (34, 556, 917, 450, "Wind Forecast Error vs. Shortage Price (€/MWh)"),
        "2b1fea24eb9302a13b47": (969, 556, 917, 450, "Renewable Error Regime vs. Price & Negative Rate"),
    }
    for vid, (x, y, w, h, title) in p3_layout.items():
        vkey = f"Report/definition/pages/f2634a742c268d854f91/visuals/{vid}/visual.json"
        vc = json.loads(items[vkey].decode("utf-8"))
        vc["position"].update({"x": x, "y": y, "width": w, "height": h})
        if vid != "f53b08b2b34540edfc40":
            _set_title(vc, title)
        if vid == "2b1fea24eb9302a13b47":
            vc["visual"]["query"]["sortDefinition"] = {
                "sort": [
                    {
                        "field": {
                            "Column": {
                                "Expression": {"SourceRef": {"Entity": "fct_grid_imbalance_15m"}},
                                "Property": "Renewable Error Bucket",
                            }
                        },
                        "direction": "Ascending",
                    }
                ],
            }
        items[vkey] = json.dumps(vc, separators=(",", ":")).encode("utf-8")

    with zipfile.ZipFile(dst_pbix, "w") as zout:
        for name, data in items.items():
            comp = zipfile.ZIP_STORED if name == "DataModel" else zipfile.ZIP_DEFLATED
            zout.writestr(name, data, compress_type=comp)


def main() -> None:
    assets_dir = Path("dashboards/assets")
    for fname, title, active_tab, kpis in PAGES_META:
        render_background(assets_dir / fname, title, active_tab, kpis)
        print(f"Rendered {assets_dir / fname}")

    src_pbix = Path("energy_pbi_project.pbix")
    dst_pbix = Path("dashboards/nl_grid_weather_pro.pbix")
    theme_path = Path("dashboards/nl_grid_coupler_theme.json")
    style_pbix(src_pbix, dst_pbix, theme_path, assets_dir)
    print(f"Built styled PBIX: {dst_pbix}")


if __name__ == "__main__":
    main()
