import React, { useState } from 'react';
import SearchPage from './pages/SearchPage';
import ResultsPage from './pages/ResultsPage';
import ComparePage from './pages/ComparePage';
import PolicySimulator from './pages/PolicySimulator';

const TABS = ['Search', 'Results', 'Compare', 'Policy Simulator'];

export default function App() {
  const [tab, setTab] = useState('Search');
  const [results, setResults] = useState(null);
  const [compareFlights, setCompareFlights] = useState([]);

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Header */}
      <header className="bg-blue-900 text-white px-6 py-4 shadow-lg">
        <div className="max-w-6xl mx-auto flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold tracking-tight">✈ FlightRank</h1>
            <p className="text-blue-200 text-sm">Enterprise Travel Recommendation Platform</p>
          </div>
          <nav className="flex gap-1">
            {TABS.map(t => (
              <button
                key={t}
                onClick={() => setTab(t)}
                className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
                  tab === t
                    ? 'bg-white text-blue-900'
                    : 'text-blue-200 hover:bg-blue-800'
                }`}
              >
                {t}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* Content */}
      <main className="max-w-6xl mx-auto px-6 py-8">
        {tab === 'Search' && (
          <SearchPage onResults={(r) => { setResults(r); setTab('Results'); }} />
        )}
        {tab === 'Results' && (
          <ResultsPage
            results={results}
            onCompare={(flights) => { setCompareFlights(flights); setTab('Compare'); }}
          />
        )}
        {tab === 'Compare' && (
          <ComparePage flights={compareFlights} />
        )}
        {tab === 'Policy Simulator' && (
          <PolicySimulator />
        )}
      </main>
    </div>
  );
}
