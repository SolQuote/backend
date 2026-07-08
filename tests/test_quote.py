"""Quote engine tests: tier math, incentives, formula strings, region parameterization."""

from app.engine.quote import REGIONS, compute_quote
from app.schemas import LayoutOptions, QuoteRequest, RoofFace, RoofModel, SourceInfo


def make_request(tier="better", region="us-or") -> QuoteRequest:
    model = RoofModel(
        source=SourceInfo(type="manual", provider="test"),
        faces=[RoofFace(
            id="f1", name="South face",
            polygon=[(0, 0), (12.4, 0), (12.4, 3.4), (0, 3.4)],
            tilt_deg=22.0, azimuth_deg=180.0, tilt_source="user",
        )],
    )
    return QuoteRequest(
        roof_model=model,
        options=LayoutOptions(region=region, monthly_bill=165.0),
        tier=tier,
    )


def test_tiers_are_ordered():
    good = compute_quote(make_request("good")).net_price
    better = compute_quote(make_request("better")).net_price
    best = compute_quote(make_request("best")).net_price
    assert good < better < best


def test_incentive_reduces_price():
    q = compute_quote(make_request())
    region = REGIONS["us-or"]
    watts = q.layout.active_panels * q.layout.panel.watts
    gross = watts * region["price_per_watt"]["better"]
    assert q.net_price == round(gross * (1 - region["incentive_pct"]), 2)
    inc = next(i for i in q.line_items if i.id == "inc")
    assert inc.negative
    assert "25D" in inc.formula  # honesty note about the expired federal credit


def test_every_line_item_has_a_formula():
    q = compute_quote(make_request())
    assert len(q.line_items) == 6
    for item in q.line_items:
        assert item.formula.strip(), f"line item {item.id} missing its 'how we got this'"


def test_region_parameterization():
    us = compute_quote(make_request(region="us-or"))
    au = compute_quote(make_request(region="au-nsw"))
    assert us.currency == "USD" and au.currency == "AUD"
    assert au.net_price != us.net_price
    # Same roof yields more kWh in NSW (higher specific yield) — but only if the
    # face suits the hemisphere; the model faces south so factors differ. Just
    # assert both computed a positive yield.
    assert us.layout.yearly_kwh > 0 and au.layout.yearly_kwh > 0


def test_payback_consistency():
    q = compute_quote(make_request())
    sav = next(i for i in q.line_items if i.id == "sav")
    pay = next(i for i in q.line_items if i.id == "pay")
    assert "years" in pay.value_display
    assert sav.value_display in pay.formula
