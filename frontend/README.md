# FlightRank Frontend

React + TailwindCSS dashboard for the FlightRank recommendation API.

## Pages

- **Search** — pick persona, company, and trade-off sliders; submit a session.
- **Results** — ranked flights with ML/policy/persona score bars + explanations.
- **Compare** — side-by-side comparison of two selected flights with pros/cons.
- **Policy Simulator** — adjust corporate policy and see compliance impact live.

## Run

```bash
npm install
npm start          # http://localhost:3000
```

The dev server proxies API requests to `http://localhost:8000` (see `proxy` in
`package.json`). Start the API first:

```bash
# from project root
uvicorn api.main:app --reload --port 8000
```

## Build

```bash
npm run build      # outputs to build/
```

## Stack

- React 18
- TailwindCSS (via CDN in `public/index.html`)
- axios for API calls
- lucide-react for icons

## Notes

The demo uses 5 sample flights hard-coded in `SearchPage.js` / `PolicySimulator.js`.
Replace these with a real search form wired to your flight inventory for production.
