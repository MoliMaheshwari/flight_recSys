# JSON Intelligence — Feature Extraction (Phase 9)

The raw competition data originates from nested JSON (see `dataset/jsons_structure.md`).
The provided parquet is a **flattened** version. This document records the additional
signals that can be mined from the richer JSON metadata and their modeling value.

## Available Nested Signals

| Source path | Signal | Feature idea |
|---|---|---|
| `legs[].segments[]` | Connection structure | `num_segments`, `num_legs`, layover counts |
| `segments[].transfer` | Layover duration | `total_layover_min`, `min_layover_min` |
| `segments[].aircraft.code` | Aircraft type | wide-body vs narrow-body flag |
| `segments[].marketingCarrier.alliance` | Alliance | alliance one-hot (AEROFLOT, EMIRATES, …) |
| `pricings[].labels[]` | Curated labels | `BestPrice`, `BestPriceTravelPolicy`, `MinTime`, `Convenience` flags |
| `pricings[].miniRules[]` | Fare rules | refundable (cat 31), exchangeable (cat 33), penalty amount |
| `pricings[].corporateTariffCode` | Corporate fare | `has_corp_tariff` |
| `faresInfo[].cabinClass` | Cabin | `cabin_class` (1/2/4) |
| `faresInfo[].seatsAvailable` | Scarcity | `low_seats` urgency flag |
| `faresInfo[].baggageAllowance.quantity` | Baggage | `has_baggage`, `baggage_quantity` |
| `faresInfo[].fareFamilyKey` | Fare family | fare-family bucket |

## Engineered JSON Features

1. **Connection quality** — derived from layover times and segment counts.
   Short, single-layover itineraries rank higher.
2. **Fare flexibility score** — combines refundable + exchangeable + penalty amount
   from `miniRules` into a 0–1 score.
3. **Amenity richness** — baggage + cabin + fare family → comfort proxy.
4. **Label leakage caution** — `labels[]` such as `BestPriceTravelPolicy` are highly
   predictive but may encode the supplier's own ranking; treat carefully to avoid
   leaking the target. Evaluate with and without.

## With vs Without JSON Features

Methodology: train the LightGBM ranker on (a) the flat base features and (b) base + JSON
features, compare NDCG@3 on a grouped hold-out.

- **Expectation**: fare-flexibility and connection-quality features add measurable lift,
  especially on the *flexible* persona and round-trip failure modes identified in
  `docs/ERROR_ANALYSIS.md`.
- **Caveat**: label-derived features must be ablated separately to confirm they are not
  simply leaking the supplier's pre-computed ranking.

> Note: the current pipeline operates on the flattened parquet. Re-deriving these features
> requires access to the original nested JSON; the mapping above documents how to do so.
