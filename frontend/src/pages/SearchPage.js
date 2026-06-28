import React, { useState } from 'react';
import axios from 'axios';

const PERSONAS = ['consultant', 'executive', 'sales', 'engineer'];

const SAMPLE_FLIGHTS = [
  { ranker_id: 1, flight_id: 101, total_price: 8500, taxes: 850, duration_min: 160, cabin_class: 1, num_stops: 0, airline: 'SU', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'SU', company_id: 57323, corporate_tariff: -1, sex: false, by_self: true, is_round_trip: 0, seats_available: 5, baggage_quantity: 1, dep_hour: 9, is_morning: 1, is_direct: 1, is_major_airline: 1, is_red_eye: 0 },
  { ranker_id: 1, flight_id: 102, total_price: 6200, taxes: 620, duration_min: 200, cabin_class: 1, num_stops: 1, airline: 'S7', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'S7', company_id: 57323, corporate_tariff: -1, sex: false, by_self: true, is_round_trip: 0, seats_available: 12, baggage_quantity: 1, dep_hour: 14, is_morning: 0, is_direct: 0, is_major_airline: 1, is_red_eye: 0 },
  { ranker_id: 1, flight_id: 103, total_price: 15000, taxes: 1500, duration_min: 145, cabin_class: 2, num_stops: 0, airline: 'SU', origin: 'MOW', destination: 'LED', is_vip: true, frequent_flyer: 'SU', company_id: 57323, corporate_tariff: 1234, sex: false, by_self: false, is_round_trip: 0, seats_available: 2, baggage_quantity: 2, dep_hour: 7, is_morning: 1, is_direct: 1, is_major_airline: 1, is_red_eye: 0 },
  { ranker_id: 1, flight_id: 104, total_price: 5800, taxes: 580, duration_min: 240, cabin_class: 1, num_stops: 2, airline: 'UT', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'NONE', company_id: 57323, corporate_tariff: -1, sex: true, by_self: true, is_round_trip: 0, seats_available: 20, baggage_quantity: 0, dep_hour: 23, is_morning: 0, is_direct: 0, is_major_airline: 0, is_red_eye: 1 },
  { ranker_id: 1, flight_id: 105, total_price: 9800, taxes: 980, duration_min: 155, cabin_class: 1, num_stops: 0, airline: 'SU', origin: 'MOW', destination: 'LED', is_vip: false, frequent_flyer: 'SU/S7', company_id: 57323, corporate_tariff: -1, sex: false, by_self: false, is_round_trip: 0, seats_available: 3, baggage_quantity: 1, dep_hour: 11, is_morning: 1, is_direct: 1, is_major_airline: 1, is_red_eye: 0 },
];

export default function SearchPage({ onResults }) {
  const [persona, setPersona] = useState('consultant');
  const [companyId, setCompanyId] = useState('57323');
  const [costConv, setCostConv] = useState(0.5);
  const [timePrice, setTimePrice] = useState(0.5);
  const [policyFlex, setPolicyFlex] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSearch = async () => {
    setLoading(true);
    setError('');
    try {
      const resp = await axios.post('/recommend', {
        flights: SAMPLE_FLIGHTS,
        persona_id: persona,
        company_id: parseInt(companyId) || null,
        top_k: 5,
        cost_vs_convenience: costConv,
        time_vs_price: timePrice,
        policy_vs_flexibility: policyFlex,
      });
      onResults({ ...resp.data, allFlights: SAMPLE_FLIGHTS });
    } catch (e) {
      setError(e.response?.data?.detail || e.message || 'API error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-2xl mx-auto">
      <div className="bg-white rounded-2xl shadow-md p-8">
        <h2 className="text-xl font-bold text-gray-800 mb-6">Search Flights</h2>

        {/* Persona */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-2">Traveler Persona</label>
          <div className="grid grid-cols-4 gap-2">
            {PERSONAS.map(p => (
              <button
                key={p}
                onClick={() => setPersona(p)}
                className={`py-2 px-3 rounded-lg text-sm font-medium capitalize border transition-colors ${
                  persona === p
                    ? 'bg-blue-600 text-white border-blue-600'
                    : 'bg-white text-gray-600 border-gray-200 hover:border-blue-300'
                }`}
              >
                {p}
              </button>
            ))}
          </div>
        </div>

        {/* Company ID */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-2">Company ID</label>
          <input
            type="number"
            value={companyId}
            onChange={e => setCompanyId(e.target.value)}
            className="w-full border border-gray-200 rounded-lg px-4 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            placeholder="e.g. 57323"
          />
        </div>

        {/* Tradeoff Sliders */}
        <div className="mb-6 space-y-4">
          <h3 className="text-sm font-medium text-gray-700">Preference Sliders</h3>

          <Slider label="Cost ↔ Convenience" value={costConv} onChange={setCostConv}
            leftLabel="Cheapest" rightLabel="Most Convenient" />
          <Slider label="Price ↔ Speed" value={timePrice} onChange={setTimePrice}
            leftLabel="Cheapest" rightLabel="Fastest" />
          <Slider label="Policy ↔ Flexibility" value={policyFlex} onChange={setPolicyFlex}
            leftLabel="Strict Policy" rightLabel="Full Flexibility" />
        </div>

        {error && (
          <div className="mb-4 p-3 bg-red-50 border border-red-200 rounded-lg text-red-600 text-sm">{error}</div>
        )}

        <button
          onClick={handleSearch}
          disabled={loading}
          className="w-full bg-blue-600 text-white py-3 rounded-xl font-semibold hover:bg-blue-700 disabled:opacity-50 transition-colors"
        >
          {loading ? 'Searching...' : 'Find Best Flights'}
        </button>

        <p className="text-xs text-gray-400 mt-3 text-center">Using 5 sample flights for demo</p>
      </div>
    </div>
  );
}

function Slider({ label, value, onChange, leftLabel, rightLabel }) {
  return (
    <div>
      <div className="flex justify-between text-xs text-gray-500 mb-1">
        <span>{leftLabel}</span>
        <span className="font-medium text-gray-700">{label}</span>
        <span>{rightLabel}</span>
      </div>
      <input
        type="range" min="0" max="1" step="0.05"
        value={value}
        onChange={e => onChange(parseFloat(e.target.value))}
        className="w-full accent-blue-600"
      />
    </div>
  );
}
