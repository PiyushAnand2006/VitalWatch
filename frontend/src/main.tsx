import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Documents } from './Documents';
import '@fontsource-variable/manrope/index.css';
import {
  ArrowRight,
  KeyRound,
  ShieldCheck,
  FileText,
  ChartNoAxesCombined,
  LogOut,
  Play,
  Pause,
  StepForward,
  RotateCcw,
  Clock3,
  HeartPulse,
  Droplets,
  Thermometer,
  ArrowUpFromLine,
  ArrowDownToLine,
  Wind,
  TrendingUp,
  ListOrdered,
  FlaskConical,
  Info,
  ChevronDown,
} from 'lucide-react';
import { Brand, Trace } from './Brand';
import './style.css';
const vitalIcons: Record<string, typeof Wind> = {
  HR: HeartPulse,
  O2Sat: Droplets,
  Temp: Thermometer,
  SBP: ArrowUpFromLine,
  DBP: ArrowDownToLine,
  Resp: Wind,
};

const RiskChart = lazy(() => import('./RiskChart'));

type Row = {
  patient_id: string;
  hour: number;
  vitals: Record<string, number | null>;
  forecast: Record<string, number>;
  score: number;
  score_change: number;
  alert: boolean;
  rule_alert: boolean;
  description: string;
};
type Snapshot = {
  event: 'snapshot';
  session_id: string;
  sequence: number;
  status: 'running' | 'paused' | 'completed';
  seconds_per_hour: number;
  hour: number;
  end_hour: number;
  prediction: {
    model: string;
    version: string;
    threshold: number;
    units: Record<string, string>;
    horizon_hours: number;
    warmup_hours: number;
  };
  patients: Row[];
};
const labels: Record<string, string> = {
  HR: 'Heart rate',
  O2Sat: 'Oxygen saturation',
  Temp: 'Temperature',
  SBP: 'Systolic pressure',
  DBP: 'Diastolic pressure',
  Resp: 'Respiratory rate',
};
function App() {
  const [token, setToken] = useState(''),
    [draft, setDraft] = useState(''),
    [message, setMessage] = useState(''),
    [demoBusy, setDemoBusy] = useState(false);
  const disconnect = useCallback((reason = '') => {
    setToken('');
    setDraft('');
    setMessage(reason);
  }, []);
  if (token) return <Session token={token} disconnect={disconnect} />;
  return (
    <main className="login">
      <aside className="cover">
        <Brand />
        <Trace />
        <div className="caption">
          <h2>
            Patient timelines
            <br />
            in motion
          </h2>
          <p>
            Follow six synthetic patients through 24 hours of vital signs, forecasts and early
            warnings.
          </p>
        </div>
      </aside>
      <section>
        <div className="gateway">
          <span className="tag">
            <FlaskConical />
            Synthetic replay &middot; Research only
          </span>
          <h1>Connect to VitalWatch</h1>
          <p>Enter the access token from your local operator to open the dashboard.</p>
          <form
            onSubmit={(event) => {
              event.preventDefault();
              if (draft.trim()) {
                setToken(draft.trim());
                setDraft('');
                setMessage('');
              }
            }}
          >
            <label htmlFor="token">Access token</label>
            <div className="token">
              <KeyRound />
              <input
                id="token"
                required
                type="password"
                autoComplete="off"
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                placeholder="Paste your token here"
                aria-label="Development access token"
              />
            </div>
            <button className="primary" disabled={!draft.trim()}>
              Connect securely <ArrowRight />
            </button>
          </form>
          <button
            className="primary"
            type="button"
            disabled={demoBusy}
            onClick={async () => {
              setDemoBusy(true);
              setMessage('');
              try {
                const response = await fetch('/api/v1/auth/demo-token', { method: 'POST' });
                if (!response.ok) throw new Error('Local demo access is unavailable.');
                const result = (await response.json()) as { access_token: string };
                setToken(result.access_token);
                setDraft('');
              } catch {
                setMessage('Could not continue. Check that the local service is running.');
              } finally {
                setDemoBusy(false);
              }
            }}
          >
            {demoBusy ? 'Connecting…' : 'Continue without token'} <ArrowRight />
          </button>
          {message && <p role="alert">{message}</p>}
          <small>
            <ShieldCheck />
            Your token stays in memory and clears when you disconnect or refresh.
          </small>
        </div>
      </section>
    </main>
  );
}
function Session({ token, disconnect }: { token: string; disconnect: (reason?: string) => void }) {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null),
    [history, setHistory] = useState<Row[]>([]);
  const [selected, setSelected] = useState(''),
    [inspectedHour, setInspectedHour] = useState<number | null>(null),
    [view, setView] = useState<'Replay' | 'Documents'>('Replay');
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [connection, setConnection] = useState('Disconnected');
  const snapshotRef = useRef<Snapshot | null>(null),
    historyRef = useRef<Row[]>([]),
    selectedRef = useRef(''),
    socketRef = useRef<WebSocket | null>(null),
    requestGeneration = useRef(0),
    retryRef = useRef<number | null>(null),
    retryCount = useRef(0),
    commandLock = useRef(false),
    tokenRef = useRef(token);
  tokenRef.current = token;
  selectedRef.current = selected;
  historyRef.current = history;

  const [sessionRequests] = useState(() => new AbortController());
  useEffect(() => () => sessionRequests.abort(), [sessionRequests]);
  const previousSessions = useRef(new Set<string>());
  const api = useCallback(
    async (path: string, init: RequestInit = {}) => {
      const response = await fetch('/api/v1' + path, {
        ...init,
        signal: init.signal ?? sessionRequests.signal,
        headers: { Authorization: `Bearer ${tokenRef.current}`, ...(init.headers || {}) },
      });
      if (!response.ok) {
        if (response.status === 401 && !init.signal?.aborted && !sessionRequests.signal.aborted)
          disconnect('Session expired or token invalid.');
        if (response.status === 401)
          throw new Error(
            'Session expired or token invalid. Connect with a fresh development token.',
          );
        if (response.status === 403)
          throw new DOMException(
            'Access denied: this account has no grant for that document patient.',
            'NotAllowedError',
          );
        if (path.startsWith('/patients/')) {
          if (response.status >= 500)
            throw new Error(
              'The document service is unavailable. Check the backend and database connection, then retry.',
            );
          if (response.status === 409)
            throw new Error('Already uploaded for this patient. Select Load documents to find it.');
          if (response.status === 413) throw new Error('Choose a smaller, non-empty file.');
          if (response.status === 415 || response.status === 400)
            throw new Error(
              'Check the file type and contents. Choose a valid PDF, PNG, JPEG, TXT or DOCX file.',
            );
        }
        throw new Error(
          `API request failed (${response.status}). Check service status and request details locally.`,
        );
      }
      return response.status === 204 ? null : response.json();
    },
    [disconnect, sessionRequests],
  );

  const acceptSnapshot = useCallback((next: Snapshot) => {
    if (!next || next.event !== 'snapshot') return;
    if (previousSessions.current.has(next.session_id)) return;
    const previous = snapshotRef.current;
    if (previous?.session_id === next.session_id && next.sequence <= previous.sequence) return;
    if (previous && previous.session_id !== next.session_id) {
      previousSessions.current.add(previous.session_id);
      requestGeneration.current++;
      historyRef.current = [];
      setHistory([]);
      setInspectedHour(null);
    }
    snapshotRef.current = next;
    setSnapshot(next);
    if (!next.patients.some((row) => row.patient_id === selectedRef.current)) {
      const first = next.patients[0]?.patient_id || '';
      selectedRef.current = first;
      setSelected(first);
    }
    const existing = new Map(
      historyRef.current.map((row) => [`${row.patient_id}:${row.hour}`, row]),
    );
    for (const row of next.patients) existing.set(`${row.patient_id}:${row.hour}`, row);
    const merged = [...existing.values()]
      .filter((row) => row.hour <= next.hour)
      .sort((a, b) => a.hour - b.hour);
    historyRef.current = merged;
    setHistory(merged);
  }, []);

  const fetchHistory = useCallback(
    async (patientId: string, expectedSession: string) => {
      if (!patientId) return;
      const generation = ++requestGeneration.current;
      try {
        const rows = (await api(
          `/replay/patients/${encodeURIComponent(patientId)}/history`,
        )) as Row[];
        const current = snapshotRef.current;
        if (
          generation !== requestGeneration.current ||
          !current ||
          current.session_id !== expectedSession
        )
          return;
        const merged = new Map(
          historyRef.current.map((row) => [`${row.patient_id}:${row.hour}`, row]),
        );
        for (const row of rows)
          if (row.patient_id === patientId && row.hour <= current.hour)
            merged.set(`${row.patient_id}:${row.hour}`, row);
        const result = [...merged.values()].sort((a, b) => a.hour - b.hour);
        historyRef.current = result;
        setHistory(result);
      } catch (cause) {
        setError(String(cause));
      }
    },
    [api],
  );

  useEffect(() => {
    if (!token) return;
    let stopped = false;
    retryCount.current = 0;
    setConnection('Connecting');
    setError('');
    const connect = () => {
      if (stopped || !tokenRef.current) return;
      if (socketRef.current && socketRef.current.readyState < WebSocket.CLOSING) return;
      const socket = new WebSocket(
        `${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/api/v1/ws/replay`,
      );
      socketRef.current = socket;
      socket.onopen = () => {
        if (stopped) return socket.close();
        socket.send(tokenRef.current);
        setConnection('Authenticating');
      };
      socket.onmessage = (event) => {
        if (stopped || socketRef.current !== socket) return;
        try {
          const next = JSON.parse(event.data) as Snapshot;
          if (next.event !== 'snapshot') throw Error();
          if (retryCount.current > 0) setError('');
          if (retryCount.current > 0 && snapshotRef.current?.session_id === next.session_id)
            void fetchHistory(selectedRef.current, next.session_id);
          retryCount.current = 0;
          setConnection('Connected');
          acceptSnapshot(next);
        } catch {
          setError('Received an invalid replay update.');
        }
      };
      socket.onerror = () => setConnection('Connection issue');
      socket.onclose = (event) => {
        if (socketRef.current === socket) socketRef.current = null;
        if (stopped) return;
        if (event.code === 4401) return disconnect('Session expired or token invalid.');
        if (event.code === 1013)
          setError('Replay service unavailable. Check the model bundle and retry.');
        if (event.code === 1008)
          setError('Replay socket closed because the client message was unsupported.');
        setConnection(`Reconnecting · last confirmed hour ${snapshotRef.current?.hour ?? '—'}`);
        const delay = Math.min(15000, 700 * 2 ** Math.min(retryCount.current++, 5));
        retryRef.current = window.setTimeout(connect, delay);
      };
    };
    connect();
    return () => {
      stopped = true;
      requestGeneration.current++;
      if (retryRef.current !== null) clearTimeout(retryRef.current);
      socketRef.current?.close(1000, 'view closed');
      socketRef.current = null;
      setConnection('Disconnected');
    };
  }, [token, disconnect, acceptSnapshot, fetchHistory]);

  useEffect(() => {
    if (selected && snapshot) void fetchHistory(selected, snapshot.session_id);
  }, [selected, snapshot?.session_id, fetchHistory]);
  const selectedRow = snapshot?.patients.find((row) => row.patient_id === selected);
  const viewedRow =
    history.find(
      (row) => row.patient_id === selected && row.hour === (inspectedHour ?? snapshot?.hour),
    ) || (inspectedHour === null ? selectedRow : undefined);

  const released = useMemo(
    () => history.filter((row) => row.patient_id === selected),
    [history, selected],
  );
  const chartHistory =
    inspectedHour === null ? released : released.filter((row) => row.hour <= inspectedHour);
  async function control(command: string, body?: object) {
    if (commandLock.current || connection !== 'Connected') return;
    if (command === 'start' || command === 'step') setInspectedHour(null);
    commandLock.current = true;
    setBusy(true);
    setError('');
    try {
      const next = await api(`/replay/${command}`, {
        method: 'POST',
        ...(body
          ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
          : {}),
      });
      acceptSnapshot(next as Snapshot);
    } catch (cause) {
      setError(String(cause));
      try {
        acceptSnapshot((await api('/replay/patients')) as Snapshot);
      } catch (refreshError) {
        setError(`${String(cause)} · State refresh failed: ${String(refreshError)}`);
      }
    } finally {
      commandLock.current = false;
      setBusy(false);
    }
  }
  return (
    <>
      <header className="top">
        <Brand />
        <nav>
          <button
            aria-current={view === 'Replay' ? 'page' : undefined}
            onClick={() => setView('Replay')}
          >
            <ChartNoAxesCombined /> Replay
          </button>
          <button
            aria-current={view === 'Documents' ? 'page' : undefined}
            onClick={() => setView('Documents')}
          >
            <FileText /> Documents
          </button>
        </nav>
        <span className="tag">
          <FlaskConical />
          Synthetic replay &middot; Research only
        </span>
        <span
          className="status"
          data-online={connection === 'Connected'}
          role="status"
          aria-live="polite"
        >
          <i /> {connection}
        </span>
        <button onClick={() => disconnect()}>
          <LogOut />
          Disconnect
        </button>
      </header>
      {view === 'Replay' ? (
        <>
          <section className="controls">
            <strong>
              <Clock3 />
              Server hour {snapshot?.hour ?? '—'} / {snapshot?.end_hour ?? '—'}
            </strong>
            <span className="mode">{snapshot?.status ?? 'Loading replay'}</span>
            <button
              className="primary"
              disabled={busy || connection !== 'Connected' || snapshot?.status === 'completed'}
              onClick={() => void control(snapshot?.status === 'running' ? 'pause' : 'start')}
            >
              {snapshot?.status === 'running' ? <Pause /> : <Play />}
              {snapshot?.status === 'running' ? 'Pause' : 'Play'}
            </button>
            <button
              disabled={busy || connection !== 'Connected' || snapshot?.status === 'completed'}
              onClick={() => void control('step')}
            >
              <StepForward /> Next hour
            </button>
            <button
              disabled={busy || connection !== 'Connected'}
              onClick={() => {
                if (
                  (snapshot?.hour ?? 49) > 49 &&
                  !window.confirm('Reset replay to its first released hour?')
                )
                  return;
                void control('reset');
              }}
            >
              <RotateCcw /> Reset
            </button>
            <label>
              Speed{' '}
              <select
                disabled={busy || connection !== 'Connected'}
                value={snapshot?.seconds_per_hour ?? 3}
                onChange={(event) =>
                  void control('speed', { seconds_per_hour: Number(event.target.value) })
                }
              >
                <option value="0.5">0.5 sec/hour</option>
                <option value="1.5">1.5 sec/hour</option>
                <option value="3">3 sec/hour</option>
                <option value="10">10 sec/hour</option>
              </select>
            </label>
          </section>
          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
          <div className="layout">
            <aside>
              <h2>
                <ListOrdered />
                Priority board
              </h2>
              {snapshot?.patients.map((row, index) => (
                <button
                  className={`patient ${selected === row.patient_id ? 'active' : ''}`}
                  key={row.patient_id}
                  aria-pressed={selected === row.patient_id}
                  onClick={() => {
                    setSelected(row.patient_id);
                    setInspectedHour(null);
                  }}
                >
                  <b>{row.patient_id}</b>
                  <span>{(row.score * 100).toFixed(1)}%</span>
                  <small className={row.alert ? 'flag' : ''}>
                    {row.alert ? 'Review flagged' : 'No flag'} · Rank {index + 1}
                  </small>
                </button>
              ))}
              {!snapshot && <p>Waiting for the authenticated replay snapshot…</p>}
            </aside>
            <main>
              {!snapshot ? (
                <div className="loading" role="status">
                  <ChartNoAxesCombined />
                  <h2>Waiting for replay data</h2>
                  <p>Scores and vital signs will appear when the simulation connects.</p>
                </div>
              ) : (
                <>
                  <div className="title">
                    <div>
                      <h1>Patient {selected || '\u2014'}</h1>
                      <span>Viewing hour {inspectedHour ?? snapshot?.hour ?? '\u2014'}</span>
                    </div>
                    <div className="score">
                      <span>Early-warning score</span>
                      <strong>
                        {viewedRow ? (viewedRow.score * 100).toFixed(1) + '%' : '\u2014'}
                      </strong>
                    </div>
                  </div>
                  <label>
                    {snapshot.status === 'running'
                      ? 'Pause to inspect earlier hours'
                      : released.length < 2
                        ? 'Advance one hour to compare readings'
                        : 'Inspect released history'}
                    <input
                      type="range"
                      aria-valuetext={'Hour ' + (inspectedHour ?? snapshot?.hour)}
                      min={released[0]?.hour ?? snapshot?.hour ?? 49}
                      max={snapshot?.hour ?? 49}
                      value={inspectedHour ?? snapshot?.hour ?? 49}
                      disabled={!snapshot || snapshot.status === 'running' || released.length < 2}
                      onChange={(event) =>
                        setInspectedHour(
                          Number(event.target.value) === snapshot?.hour
                            ? null
                            : Number(event.target.value),
                        )
                      }
                    />
                  </label>
                  {inspectedHour !== null && (
                    <button onClick={() => setInspectedHour(null)}>Return to latest</button>
                  )}
                  <div key={selected} className="readings">
                    <Suspense fallback={<p role="status">Loading risk chart…</p>}>
                      <RiskChart
                        hours={chartHistory.map((row) => row.hour)}
                        scores={chartHistory.map((row) => row.score)}
                        threshold={snapshot?.prediction.threshold}
                      />
                    </Suspense>
                    <h2>Vital signs</h2>
                    <div className="vitals">
                      {Object.entries(labels).map(([key, label]) => {
                        const Icon = vitalIcons[key];
                        return (
                          <article key={key}>
                            <small>
                              <Icon />
                              {label}
                            </small>
                            <b>
                              {viewedRow?.vitals[key] == null
                                ? 'No reading'
                                : viewedRow.vitals[key]}
                            </b>
                            {viewedRow?.vitals[key] != null && (
                              <span>{snapshot?.prediction.units[key]}</span>
                            )}
                            <aside>
                              <TrendingUp />
                              Forecast H
                              {viewedRow && snapshot
                                ? viewedRow.hour + snapshot.prediction.horizon_hours
                                : '?'}
                              :{' '}
                              {viewedRow?.forecast[key] == null
                                ? 'Unavailable'
                                : [viewedRow.forecast[key], snapshot?.prediction.units[key]].join(
                                    ' ',
                                  )}
                            </aside>
                          </article>
                        );
                      })}
                    </div>
                    <div className="evidence">
                      <h2>
                        <Info />
                        What changed
                      </h2>
                      <p>
                        {viewedRow?.description ??
                          'No released observation is available for this hour.'}
                      </p>
                      <b>
                        {viewedRow?.alert ? 'Review flagged' : 'No flag'} · Fixed rule:{' '}
                        {viewedRow?.rule_alert ? 'Flagged' : 'No flag'}
                      </b>
                      <small>
                        Score change: {(viewedRow?.score_change ?? 0) * 100 >= 0 ? '+' : ''}
                        {((viewedRow?.score_change ?? 0) * 100).toFixed(1)} percentage points ·
                        Model target: first positive dataset flag within the next{' '}
                        {snapshot?.prediction.horizon_hours ?? '—'} hours.
                      </small>
                    </div>
                    <small className="model">
                      {snapshot?.prediction.model} {snapshot?.prediction.version}
                    </small>
                  </div>
                  <details>
                    <summary>
                      Released values <ChevronDown />
                    </summary>
                    <table>
                      <thead>
                        <tr>
                          <th>Hour</th>
                          <th>Score</th>
                          <th>Flag</th>
                          {Object.entries(labels).map(([key, label]) => (
                            <th key={key}>{label}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {chartHistory.map((row) => (
                          <tr key={row.hour}>
                            <td>H{row.hour}</td>
                            <td>{(row.score * 100).toFixed(2)}%</td>
                            <td>{row.alert ? 'Review flagged' : 'No flag'}</td>
                            {Object.keys(labels).map((key) => (
                              <td key={key}>{row.vitals[key] ?? 'No reading'}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </details>
                </>
              )}
            </main>
          </div>
        </>
      ) : (
        <Documents request={api} />
      )}
    </>
  );
}
createRoot(document.getElementById('root')!).render(<App />);
