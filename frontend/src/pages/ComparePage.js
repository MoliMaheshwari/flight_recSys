import React, { useState, useEffect } from 'react';
import axios from 'axios';

const WINNER_COLORS = { A: 'text-green-600 font-bold', B: 'text-green-600 font-bold', tie: 'text-gray-400' };

function DimRow({ label, a, b, winner }) {
  return (
    <tr className="border-b border-gray-50">
      <td className={`py-2 px-3 text-sm ${winner === 'A' ? WINNER_COLORS.A : ''}`}>{a}</td>
      <td className="py-2 px-3 text-sm text-center text-gray-500 font-medium">{label}</td>
      <td className={`py-2 px-3 text-sm text-right ${winner === 'B' ? WINNER_COLORS.B : ''}`}>{b}</td>
    </tr>
  );
}

export default function ComparePage({ flights }) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (flights?.length === 2) {
      compare(flights[0], flights[1]);
    }
  }, [flights]);

  const compare = async (a, b) => {
    setLoading(true);
    try {
      const resp = await axios.post('/compare', { flight_a: a, flight_b: b });
      setResult(resp.data);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  if (!flights || flights.length < 2) {
    return (
      <div className="text-center py-20 text-gray-400">
        <p>Select 2 flights from Results to compare them.</p>
      </div>
    );
  }

  if (loading) return <div className="text-center py-20 text-gray-500">Comparing flights...</div>;
  if (!result) return null;

  const { summary, flight_a, flight_b, winner_by_dimension } = result;
  const fa = flights[0];
  const fb = flights[1];

  return (
    <div>
      <h2 className="text-xl font-bold text-gray-800 mb-2">Flight Comparison</h2>
      <p className="text-gray-500 mb-6">{summary}</p>

      <div className="grid grid-cols-3 gap-0 bg-white rounded-2xl shadow-md overflow-hidden">
        {/* Header */}
        <div className="bg-blue-50 p-4 text-center">
          <p className="text-lg font-bold text-blue-800">{flight_a.airline}</p>
          <p className="text-2xl font-black text-blue-700">{flight_a.price}</p>
        </div>
        <div className="bg-gray-50 p-4 text-center flex items-center justify-center">
          <span className="text-gray-400 font-medium">vs</span>
        </div>
        <div className="bg-blue-50 p-4 text-center">
          <p className="text-lg font-bold text-blue-800">{flight_b.airline}</p>
          <p className="text-2xl font-black text-blue-700">{flight_b.price}</p>
        </div>

        {/* Dimension table */}
        <div className="col-span-3 p-4">
          <table className="w-full">
            <tbody>
              <DimRow label="Price" a={flight_a.price} b={flight_b.price} winner={winner_by_dimension.price} />
              <DimRow label="Duration" a={flight_a.duration} b={flight_b.duration} winner={winner_by_dimension.duration} />
              <DimRow label="Cabin" a={flight_a.cabin} b={flight_b.cabin} winner={winner_by_dimension.cabin} />
              <DimRow label="Stops" a={`${flight_a.stops} stop${flight_a.stops !== 1 ? 's' : ''}`} b={`${flight_b.stops} stop${flight_b.stops !== 1 ? 's' : ''}`} winner={winner_by_dimension.stops} />
            </tbody>
          </table>
        </div>

        {/* Pros / Cons */}
        <div className="p-4 border-t border-gray-100">
          <p className="text-xs font-semibold text-green-600 mb-1">PROS</p>
          {flight_a.pros.map((p, i) => <p key={i} className="text-sm text-gray-700">✓ {p}</p>)}
          <p className="text-xs font-semibold text-red-400 mt-2 mb-1">CONS</p>
          {flight_a.cons.map((c, i) => <p key={i} className="text-sm text-gray-500">✗ {c}</p>)}
        </div>
        <div className="p-4 border-t border-gray-100" />
        <div className="p-4 border-t border-gray-100">
          <p className="text-xs font-semibold text-green-600 mb-1">PROS</p>
          {flight_b.pros.map((p, i) => <p key={i} className="text-sm text-gray-700">✓ {p}</p>)}
          <p className="text-xs font-semibold text-red-400 mt-2 mb-1">CONS</p>
          {flight_b.cons.map((c, i) => <p key={i} className="text-sm text-gray-500">✗ {c}</p>)}
        </div>
      </div>
    </div>
  );
}
