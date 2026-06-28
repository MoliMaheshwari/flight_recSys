import React, { useState } from 'react';

const CABIN_COLORS = {
  Economy: 'bg-gray-100 text-gray-700',
  Business: 'bg-blue-100 text-blue-700',
  First: 'bg-yellow-100 text-yellow-700',
  'Premium Economy': 'bg-purple-100 text-purple-700',
};

function ScoreBar({ label, value, color }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-xs text-gray-500 w-16">{label}</span>
      <div className="flex-1 bg-gray-100 rounded-full h-2">
        <div
          className={`h-2 rounded-full ${color}`}
          style={{ width: `${Math.round(value * 100)}%` }}
        />
      </div>
      <span className="text-xs font-medium text-gray-600 w-10 text-right">
        {(value * 100).toFixed(0)}%
      </span>
    </div>
  );
}

function FlightCard({ flight, rank, onSelect, selected }) {
  const isTop = rank === 1;
  return (
    <div
      className={`relative bg-white rounded-xl border-2 p-5 cursor-pointer transition-all ${
        isTop ? 'border-blue-500 shadow-md' : selected ? 'border-green-400' : 'border-gray-100 hover:border-gray-300'
      }`}
      onClick={() => onSelect(flight)}
    >
      {isTop && (
        <span className="absolute -top-3 left-4 bg-blue-500 text-white text-xs font-bold px-3 py-1 rounded-full">
          ⭐ Top Pick
        </span>
      )}
      {selected && !isTop && (
        <span className="absolute -top-3 left-4 bg-green-500 text-white text-xs font-bold px-3 py-1 rounded-full">
          ✓ Selected
        </span>
      )}

      <div className="flex justify-between items-start mb-3">
        <div>
          <span className="text-lg font-bold text-gray-800">{flight.airline}</span>
          <span className={`ml-2 text-xs px-2 py-0.5 rounded-full ${CABIN_COLORS[flight.cabin] || 'bg-gray-100 text-gray-600'}`}>
            {flight.cabin}
          </span>
        </div>
        <span className="text-xl font-bold text-blue-700">{flight.price.toLocaleString()}</span>
      </div>

      <div className="flex gap-4 text-sm text-gray-500 mb-3">
        <span>⏱ {Math.floor(flight.duration_min / 60)}h {flight.duration_min % 60}m</span>
        <span>{flight.stops === 0 ? '✈ Direct' : `🔄 ${flight.stops} stop${flight.stops > 1 ? 's' : ''}`}</span>
        <span>#{rank} ranked</span>
      </div>

      <div className="space-y-1 mb-3">
        <ScoreBar label="ML" value={flight.ml_score} color="bg-blue-400" />
        <ScoreBar label="Policy" value={flight.policy_score} color="bg-green-400" />
        <ScoreBar label="Persona" value={flight.persona_score} color="bg-purple-400" />
      </div>

      <p className="text-xs text-gray-500 italic">{flight.explanation}</p>
    </div>
  );
}

export default function ResultsPage({ results, onCompare }) {
  const [selected, setSelected] = useState([]);

  if (!results) {
    return (
      <div className="text-center py-20 text-gray-400">
        <p className="text-4xl mb-4">✈</p>
        <p>Run a search to see recommendations</p>
      </div>
    );
  }

  const { recommendations, categories, session_stats, persona } = results;

  const toggleSelect = (flight) => {
    setSelected(prev => {
      const exists = prev.find(f => f.flight_id === flight.flight_id);
      if (exists) return prev.filter(f => f.flight_id !== flight.flight_id);
      if (prev.length >= 2) return [prev[1], flight];
      return [...prev, flight];
    });
  };

  return (
    <div>
      {/* Stats bar */}
      <div className="bg-white rounded-xl border border-gray-100 p-4 mb-6 flex flex-wrap gap-6 items-center">
        <div>
          <span className="text-sm text-gray-500">Persona</span>
          <p className="font-semibold capitalize text-blue-700">{persona}</p>
        </div>
        <div>
          <span className="text-sm text-gray-500">Options Analyzed</span>
          <p className="font-semibold">{session_stats?.total_options}</p>
        </div>
        {session_stats?.price_range && (
          <div>
            <span className="text-sm text-gray-500">Price Range</span>
            <p className="font-semibold">
              {session_stats.price_range.min.toLocaleString()} – {session_stats.price_range.max.toLocaleString()}
            </p>
          </div>
        )}
        <div className="ml-auto flex gap-2">
          {Object.entries(categories || {}).map(([cat, id]) => (
            <span key={cat} className="text-xs bg-blue-50 text-blue-700 px-2 py-1 rounded-full">
              {cat}: #{id}
            </span>
          ))}
        </div>
      </div>

      {/* Cards */}
      <div className="grid gap-4">
        {recommendations.map((f) => (
          <FlightCard
            key={f.flight_id}
            flight={f}
            rank={f.rank}
            onSelect={toggleSelect}
            selected={selected.some(s => s.flight_id === f.flight_id)}
          />
        ))}
      </div>

      {/* Compare CTA */}
      {selected.length === 2 && (
        <div className="fixed bottom-6 right-6">
          <button
            onClick={() => onCompare(selected)}
            className="bg-blue-600 text-white px-6 py-3 rounded-xl shadow-xl font-semibold hover:bg-blue-700 transition-colors"
          >
            Compare {selected[0].airline} vs {selected[1].airline} →
          </button>
        </div>
      )}
    </div>
  );
}
