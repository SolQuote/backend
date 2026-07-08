"""Quote engine — arithmetic over a per-region configuration.

Every number a customer sees carries a human-readable formula string
("how we got this", per the design). Regions are config, not code:
US-Oregon and AU-NSW ship to prove the parameterization (research/04 §2, §6).
"""

from __future__ import annotations

from ..schemas import LayoutResult, LineItem, Quote, QuoteRequest
from .layout import compute_layout

REGION_CONFIG_VERSION = "v2026.1"

REGIONS: dict[str, dict] = {
    "us-or": {
        "label": "Oregon, United States",
        "currency": "USD",
        "symbol": "$",
        "edge_setback_m": 0.46,     # IRC R324.6.2 ridge setback
        "pathway_m": 0.91,          # IRC R324.6.1 access pathways
        "fire_rule": "US residential — IRC R324.6",
        "price_per_watt": {"good": 2.50, "better": 2.70, "best": 3.10},
        "tier_blurbs": {
            "good": "value hardware · 12-yr workmanship warranty",
            "better": "standard hardware · 25-yr warranty",
            "best": "premium panels · battery-ready · 25-yr warranty",
        },
        "hardware_share": 0.55,
        "specific_yield_kwh_per_kw": 1250,   # Portland-class yield
        "tariff_kwh": 0.19,
        "incentive_pct": 0.18,
        "incentive_label": "Regional incentives — Oregon",
        "incentive_formula": (
            "Incentives are a per-region configuration. Applied here: Oregon state + utility "
            "rebates. (The US federal 25D residential credit ended Dec 31, 2025 and is not included.)"
        ),
    },
    "au-nsw": {
        "label": "New South Wales, Australia",
        "currency": "AUD",
        "symbol": "A$",
        "edge_setback_m": 0.30,     # wind-zone edge margin, AS/NZS 1170.2 App B (no fire setbacks)
        "pathway_m": 0.0,
        "fire_rule": "AU — wind-zone edge margins (AS/NZS 1170.2), no fire setbacks",
        "price_per_watt": {"good": 1.00, "better": 1.15, "best": 1.35},
        "tier_blurbs": {
            "good": "value hardware · 10-yr workmanship warranty",
            "better": "standard hardware · 25-yr warranty",
            "best": "premium panels · battery-ready · 25-yr warranty",
        },
        "hardware_share": 0.50,
        "specific_yield_kwh_per_kw": 1460,   # ~4 kWh/day/kW
        "tariff_kwh": 0.32,
        "incentive_pct": 0.0,  # AU $/W benchmarks are quoted post-STC already
        "incentive_label": "STC rebate — included in price",
        "incentive_formula": "AU prices are quoted after the federal STC rebate (5-yr deeming from 2026-01-01).",
    },
}


def _money(symbol: str, n: float) -> str:
    return f"{symbol}{round(n):,}"


def compute_quote(req: QuoteRequest) -> Quote:
    region = REGIONS.get(req.options.region, REGIONS["us-or"])
    layout: LayoutResult = compute_layout(req.roof_model, req.options)
    sym = region["symbol"]
    ppw = region["price_per_watt"][req.tier]

    watts = layout.active_panels * layout.panel.watts
    gross = watts * ppw
    incentive = gross * region["incentive_pct"]
    net = gross - incentive
    hardware = gross * region["hardware_share"]
    install = gross - hardware
    savings = layout.yearly_kwh * region["tariff_kwh"]
    payback = (net / savings) if savings else 0.0

    items = [
        LineItem(
            id="hw", label="Hardware", value_display=_money(sym, hardware),
            formula=(f"{layout.active_panels} panels × {layout.panel.watts} W + inverter + racking "
                     f"≈ {int(region['hardware_share'] * 100)}% of system cost = {_money(sym, hardware)}"),
        ),
        LineItem(
            id="inst", label="Installation", value_display=_money(sym, install),
            formula=(f"labor, permitting & interconnection ≈ {int((1 - region['hardware_share']) * 100)}% "
                     f"of system cost = {_money(sym, install)}"),
        ),
        LineItem(
            id="inc", label=region["incentive_label"],
            value_display=("−" + _money(sym, incentive)) if incentive else "included",
            negative=True, formula=region["incentive_formula"],
        ),
        LineItem(
            id="prod", label="Yearly production",
            value_display=f"{round(layout.yearly_kwh):,} kWh",
            formula=(f"{layout.active_panels} panels × {layout.panel.watts} W × "
                     f"{region['specific_yield_kwh_per_kw']} kWh/kW regional yield × per-face "
                     f"orientation factors = {round(layout.yearly_kwh):,} kWh/yr"),
        ),
        LineItem(
            id="sav", label="Est. first-year savings", value_display=_money(sym, savings),
            formula=(f"{round(layout.yearly_kwh):,} kWh × {sym}{region['tariff_kwh']}/kWh "
                     f"(your utility rate) = {_money(sym, savings)}"),
        ),
        LineItem(
            id="pay", label="Simple payback", value_display=f"≈ {payback:.1f} years",
            formula=(f"{_money(sym, net)} net cost ÷ {_money(sym, savings)}/yr savings "
                     f"≈ {payback:.1f} years"),
        ),
    ]

    return Quote(
        tier=req.tier,
        tier_blurb=region["tier_blurbs"][req.tier],
        currency=region["currency"],
        net_price=round(net, 2),
        net_price_display=_money(sym, net),
        line_items=items,
        region_label=region["label"],
        region_config_version=REGION_CONFIG_VERSION,
        layout=layout,
    )
