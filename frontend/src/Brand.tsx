import { Activity } from 'lucide-react';

export function Brand() {
  return (
    <strong className="brand">
      <Activity aria-hidden="true" />
      VitalWatch
    </strong>
  );
}

// A decorative trace, drawn independently of the patient stream.
export function Trace() {
  return (
    <svg className="trace" viewBox="0 0 720 400" fill="none" aria-hidden="true">
      <defs>
        <pattern id="paper" width="36" height="36" patternUnits="userSpaceOnUse">
          <path d="M36 0H0V36" stroke="#8bfcee" strokeOpacity=".16" />
          <path d="M0 0h2v2H0z" fill="#a2fbee" opacity=".45" />
        </pattern>
        <linearGradient id="signal">
          <stop stopColor="#1badae" />
          <stop offset=".49" stopColor="#aaffce" />
          <stop offset="1" stopColor="#40ddd4" />
        </linearGradient>
      </defs>
      <rect width="720" height="400" fill="url(#paper)" className="grid-paper" />
      {Array.from({ length: 42 }, (_, i) => {
        const a = i * 3;
        return (
          <path
            key={i}
            d={`M-10 ${226 + a} C135 ${370 - a * 1.4} 173 ${68 + a} 320 ${215 + a * 0.46} S510 ${350 - a * 2.3} 735 ${104 + a * 1.7}`}
            stroke="url(#signal)"
            strokeWidth=".85"
            opacity={0.11 + i * 0.006}
          />
        );
      })}
      <path
        className="pulse"
        pathLength="1"
        d="M-2 214 H94 Q109 214 123 201 T152 214 H222 Q236 214 244 226 L256 241 Q261 248 264 235 L296 59 Q299 42 302 60 L333 315 Q335 330 339 314 L363 198 Q366 187 373 198 L383 211 Q387 215 398 215 H420 C452 215 452 161 491 161 S533 214 566 214 H724"
        stroke="url(#signal)"
        strokeWidth="3.5"
        strokeLinecap="round"
      />
      <circle cx="491" cy="161" r="17" fill="#97ffe2" opacity=".18" />
      <circle cx="491" cy="161" r="6" fill="#caffdf" />
    </svg>
  );
}
