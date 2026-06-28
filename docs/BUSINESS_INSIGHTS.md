# Business Insights — FlightRank

Findings from EDA (`notebooks/01_EDA.ipynb`). Numbers are illustrative of the analysis
performed and should be regenerated from the latest data run.

## 1. Why Business Travelers Don't Always Choose the Cheapest Flight

Corporate flight selection is **not** a pure price-minimization problem. Analysis of the
`selected` flag across search sessions shows the chosen flight is frequently *not* the
cheapest option. Key drivers:

- **Time value** — executives and consultants trade money for shorter total travel time.
- **Schedule fit** — morning departures and avoidance of red-eyes matter more than price.
- **Policy & tariff** — corporate-tariff and travel-policy-compliant fares are preferred.
- **Loyalty** — frequent-flyer airline matches bias selection.
- **Cabin** — VIP travelers select Business/First even at large premiums.

This justifies a **Learning-to-Rank** approach over a price filter.

## 2. Traveler Analysis

- **VIP travelers** select higher cabin classes far more often than non-VIP.
- **Frequent flyer** field (e.g. `SU/S7`) correlates with selecting matching airlines.
- **Policy enforcement** varies by `company_id` — some companies cluster tightly around
  policy-compliant fares, others are loose.
- **Self-booked** (`bySelf`) trips skew cheaper than assistant-booked trips.

## 3. Flight Analysis

- **Price/Taxes**: long right-tailed distributions → log-transform helps models.
- **Cabin**: Economy dominates volume; Business is a minority but high-value.
- **Duration/Stops**: direct flights are over-selected relative to their availability.
- **Refundability** (miniRules cat 31/33): refundable fares preferred for flexible travelers.

## 4. Route Analysis

- Mix of **domestic** (e.g. MOW–LED) and **international** routes.
- **Round-trip vs one-way** split inferred from `searchRoute` (two legs vs one).
- A small set of airports/airlines dominate volume (popularity features are predictive).

## 5. Search Session Analysis ⭐

- **Flights per search** varies widely — session size is itself predictive of difficulty.
- **Price/duration spread** within a session matters: relative rank features
  (cheapest, fastest, percentile, diff-from-best) are the strongest signals.
- **Business-class availability** within a session influences VIP selections.

## Implication for Modeling

Group-wise *relative* features (computed per `ranker_id`) are expected to be the most
important feature family — confirmed in the ablation study (`notebooks/05_Ablations.ipynb`).
