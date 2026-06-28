import React, { useState } from 'react';
import axios from 'axios';

const SAMPLE_FLIGHTS = [
  { ranker_id: 1, flight_id: 101, total_price: 8500, taxes: 850, duration_min: 160, cabin_class: 1, num_stops: 0, airline: 'SU', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'SU', company_id: 57323, corporate_tariff: -1, sex: false, by_self: true, is_round_trip: 0, seats_available: 5, baggage_quantity: 1, dep_hour: 9, is_morning: 1, is_direct: 1, is_major_airline: 1, is_red_eye: 0 },
  { ranker_id: 1, flight_id: 102, total_price: 6200, taxes: 620, duration_min: 200, cabin_class: 1, num_stops: 1, airline: 'S7', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'S7', company_id: 57323, corporate_tariff: -1, sex: false, by_self: true, is_round_trip: 0, seats_available: 12, baggage_quantity: 1, dep_hour: 14, is_morning: 0, is_direct: 0, is_major_airline: 1, is_red_eye: 0 },
  { ranker_id: 1, flight_id: 103, total_price: 15000, taxes: 1500, duration_min: 145, cabin_class: 2, num_stops: 0, airline: 'SU', origin: 'MOW', destination: 'LED', is_vip: true, frequent_flyer: 'SU', company_id: 57323, corporate_tariff: 1234, sex: false, by_self: false, is_round_trip: 0, seats_available: 2, baggage_quantity: 2, dep_hour: 7, is_morning: 1, is_direct: 1, is_major_airline: 1, is_red_eye: 0 },
  { ranker_id: 1, flight_id: 104, total_price: 5800, taxes: 580, duration_min: 240, cabin_class: 1, num_stops: 2, airline: 'UT', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'NONE', company_id: 57323, corporate_tariff: -1, sex: true, by_self: true, is_round_trip: 0, seats_available: 20, baggage_quantity: 0, dep_hour: 23, is_morning: 0, is_direct: 0, is_major_airline: 0, is_red_eye: 1 },
];

export default function PolicySimulator() {
  const [maxPrice, setMaxPrice] = useState(10000);
  const [noRedEye, setNoRedEye] = useState(false);
  const [maxStops, setMaxStops] = useState(2);
  const [allowBusiness, setAllowBusiness] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const simulate = async () => {
    setLoading(true);
    try {
      const resp = await axios.post('/simulate_policy', {
        flights: SAMPLE_FLIGHTS,
        max_price: maxPrice,
        allowed_cabin_classes: allowBusiness ? [1, 2] : [1],
        no_red_eye: noRedEye,
        max_stops: maxStops,
        preferred_airlines: [],
        blocked_airlines: [],
      });
      setResult(resp.data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-2 gap-6">
      {/* Controls */}
      <div className="bg-white rounded-2xl shadow-md p-6">
        <h2 className="text-xl font-bold text-gray-800 mb-6">Policy Simulator</h2>
        <p className="text-sm text-gray-500 mb-6">Adjust corporate travel policies and see how many flights comply.</p>

        <div className="space-y-5">
          <div>
            <label className="text-sm font-medium text-gray-700">Max Price: {maxPrice.toLocaleString()}</label>
            <input type="range" min="3000" max="20000" step="500" value={maxPrice}
              onChange={e => setMaxPrice(parseInt(e.target.value))}
              className="w-full mt-1 accent-blue-600" />
          </div>

          <div>
            <label className="text-sm font-medium text-gray-700">Max Stops: {maxStops}</label>
            <input type="range" min="0" max="3" step="1" value={maxStops}
              onChange={e => setMaxStops(parseInt(e.target.value))}
              className="w-full mt-1 accent-blue-600" />
          </div>

          <div className="flex items-center justify-between">
            <label className="text-sm font-medium text-gray-700">No Red-Eye Flights</label>
            <button
              onClick={() => setNoRedEye(!noRedEye)}
              className={`w-12 h-6 rounded-full transition-colors ${noRedEye ? 'bg-blue-600' : 'bg-gray-200'}`}
            >
              <div className={`w-5 h-5 bg-white rounded-full shadow transition-transform mx-0.5 ${noRedEye ? 'translate-x-6' : ''}`} />
            </button>
          </div>

          <div className="flex items-center justify-between">
            <label className="text-sm font-medium text-gray-700">Allow Business Class</label>
            <button
              onClick={() => setAllowBusiness(!allowBusiness)}
              className={`w-12 h-6 rounded-full transition-colors ${allowBusiness ? 'bg-blue-600' : 'bg-gray-200'}`}
            >
              <div className={`w-5 h-5 bg-white rounded-full shadow transition-transform mx-0.5 ${allowBusiness ? 'translate-x-6' : ''}`} />
            </button>
          </div>
        </div>

        <button
          onClick={simulate}
          disabled={loading}
          className="w-full mt-6 bg-blue-600 text-white py-3 rounded-xl font-semibold hover:bg-blue-700 disabled:opacity-50 transition-colors"
        >
          {loading ? 'Simulating...' : 'Simulate Policy'}
        </button>
      </div>

      {/* Results */}
      <div className="bg-white rounded-2xl shadow-md p-6">
        <h3 className="text-lg font-bold text-gray-800 mb-4">Simulation Results</h3>
        {!result ? (
          <p className="text-gray-400 text-sm">Run simulation to see results</p>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-4 mb-6">
              <div className="bg-green-50 rounded-xl p-4 text-center">
                <p className="text-3xl font-black text-green-600">{result.compliant_count}</p>
                <p className="text-sm text-green-700">Compliant</p>
              </div>
              <div className="bg-red-50 rounded-xl p-4 text-center">
                <p className="text-3xl font-black text-red-500">{result.non_compliant_count}</p>
                <p className="text-sm text-red-600">Non-Compliant</p>
              </div>
            </div>

            {Object.keys(result.violations_summary).length > 0 && (
              <div className="mb-4">
                <p className="text-sm font-medium text-gray-700 mb-2">Violation Types</p>
                {Object.entries(result.violations_summary).map(([type, count]) => (
                  <div key={type} className="flex justify-between text-sm py-1 border-b border-gray-50">
                    <span className="text-gray-600">{type}</span>
                    <span className="font-medium text-red-500">{count}x</span>
                  </div>
                ))}
              </div>
            )}

            <div className="space-y-2">
              {result.scored_flights.map((f) => (
                <div key={f.flight_id} className={`flex items-center justify-between p-3 rounded-lg ${f.compliant ? 'bg-green-50' : 'bg-red-50'}`}>
                  <div>
                    <span className="text-sm font-medium">Flight #{f.flight_id}</span>
                    {f.violations.length > 0 && (
                      <p className="text-xs text-red-500 mt-0.5">{f.violations[0]}</p>
                    )}
                  </div>
                  <div className="text-right">
                    <span className={`text-sm font-bold ${f.compliant ? 'text-green-600' : 'text-red-500'}`}>
                      {(f.policy_score * 100).toFixed(0)}%
                    </span>
                    <p className="text-xs text-gray-400">{f.compliant ? '✓ OK' : '✗ Violation'}</p>
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
