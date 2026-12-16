import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

const RiskChart = lazy(() => import('./RiskChart'));

type Row = { patient_id: string; hour: number; vitals: Record<string, number | null>; forecast: Record<string, number>; score: number; score_change: number; alert: boolean; rule_alert: boolean; description: string };
type Snapshot = { event: 'snapshot'; session_id: string; sequence: number; status: 'running' | 'paused' | 'completed'; seconds_per_hour: number; hour: number; end_hour: number; prediction: { model: string; version: string; threshold: number; units: Record<string, string>; horizon_hours: number; warmup_hours: number }; patients: Row[] };
type DocumentSummary = { id: string; source_name: string; status: string; size_bytes: number; created_at: string; updated_at: string };
const labels: Record<string, string> = { HR: 'Heart rate', O2Sat: 'Oxygen saturation', Temp: 'Temperature', SBP: 'Systolic pressure', DBP: 'Diastolic pressure', Resp: 'Respiratory rate' };

function App() {
  const [token, setToken] = useState(''), [draft, setDraft] = useState(''), [snapshot, setSnapshot] = useState<Snapshot | null>(null), [history, setHistory] = useState<Row[]>([]);
  const [selected, setSelected] = useState(''), [inspectedHour, setInspectedHour] = useState<number | null>(null), [view, setView] = useState<'Replay' | 'Documents'>('Replay');
  const [error, setError] = useState(''), [busy, setBusy] = useState(false), [connection, setConnection] = useState('Disconnected');
  const [documents, setDocuments] = useState<DocumentSummary[]>([]), [documentPatient, setDocumentPatient] = useState(''), [question, setQuestion] = useState(''), [evidence, setEvidence] = useState<any>(null), [answer, setAnswer] = useState<any>(null), [docBusy, setDocBusy] = useState(false);
  const snapshotRef = useRef<Snapshot | null>(null), historyRef = useRef<Row[]>([]), selectedRef = useRef(''), socketRef = useRef<WebSocket | null>(null), requestGeneration = useRef(0), retryRef = useRef<number | null>(null), retryCount = useRef(0), commandLock = useRef(false), tokenRef = useRef(token);
  tokenRef.current = token; selectedRef.current = selected; historyRef.current = history;

  const api = useCallback(async (path: string, init: RequestInit = {}) => {
    const response = await fetch('/api/v1' + path, { ...init, headers: { Authorization: `Bearer ${tokenRef.current}`, ...(init.headers || {}) } });
    if (!response.ok) {
      if (response.status === 401) throw new Error('Session expired or token invalid. Connect with a fresh development token.');
      if (response.status === 403) throw new Error('Access denied: this account has no grant for that document patient.');
      throw new Error(`API request failed (${response.status}). Check service status and request details locally.`);
    }
    return response.status === 204 ? null : response.json();
  }, []);

  const acceptSnapshot = useCallback((next: Snapshot) => {
    if (!next || next.event !== 'snapshot') return;
    const previous = snapshotRef.current;
    if (previous?.session_id === next.session_id && next.sequence <= previous.sequence) return;
    if (previous && previous.session_id !== next.session_id) { requestGeneration.current++; historyRef.current = []; setHistory([]); setInspectedHour(null); }
    snapshotRef.current = next; setSnapshot(next);
    if (!next.patients.some(row => row.patient_id === selectedRef.current)) { const first = next.patients[0]?.patient_id || ''; selectedRef.current = first; setSelected(first); }
    const existing = new Map(historyRef.current.map(row => [`${row.patient_id}:${row.hour}`, row]));
    for (const row of next.patients) existing.set(`${row.patient_id}:${row.hour}`, row);
    const merged = [...existing.values()].filter(row => row.hour <= next.hour).sort((a, b) => a.hour - b.hour);
    historyRef.current = merged; setHistory(merged);
  }, []);

  const fetchHistory = useCallback(async (patientId: string, expectedSession: string) => {
    if (!patientId) return;
    const generation = ++requestGeneration.current;
    try {
      const rows = await api(`/replay/patients/${encodeURIComponent(patientId)}/history`) as Row[];
      const current = snapshotRef.current;
      if (generation !== requestGeneration.current || !current || current.session_id !== expectedSession) return;
      const merged = new Map(historyRef.current.map(row => [`${row.patient_id}:${row.hour}`, row]));
      for (const row of rows) if (row.patient_id === patientId && row.hour <= current.hour) merged.set(`${row.patient_id}:${row.hour}`, row);
      const result = [...merged.values()].sort((a, b) => a.hour - b.hour); historyRef.current = result; setHistory(result);
    } catch (cause) { setError(String(cause)); }
  }, [api]);

  useEffect(() => {
    if (!token) return;
    let stopped = false; retryCount.current = 0; setConnection('Connecting'); setError('');
    const connect = () => {
      if (stopped || !tokenRef.current) return;
      if (socketRef.current && socketRef.current.readyState < WebSocket.CLOSING) return;
      const socket = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/api/v1/ws/replay`); socketRef.current = socket;
      socket.onopen = () => { if (stopped) return socket.close(); socket.send(tokenRef.current); retryCount.current = 0; setConnection('Connected');
        api('/replay/patients').then((snapshot: Snapshot) => { if (!stopped) { acceptSnapshot(snapshot); if (selectedRef.current) void fetchHistory(selectedRef.current, snapshot.session_id); } }).catch(cause => setError(String(cause)));
      };
      socket.onmessage = event => { try { acceptSnapshot(JSON.parse(event.data) as Snapshot); } catch { setError('Received an invalid replay update.'); } };
      socket.onerror = () => setConnection('Connection issue');
      socket.onclose = event => {
        if (socketRef.current === socket) socketRef.current = null;
        if (stopped) return;
        if (event.code === 4401) { setConnection('Authentication expired'); setError('Replay authentication expired. Disconnect and enter a fresh token.'); return; }
        if (event.code === 1013) setError('Replay service unavailable. Check the model bundle and retry.');
        if (event.code === 1008) setError('Replay socket closed because the client message was unsupported.');
        setConnection(`Reconnecting · last confirmed hour ${snapshotRef.current?.hour ?? '—'}`);
        const delay = Math.min(15000, 700 * 2 ** Math.min(retryCount.current++, 5)); retryRef.current = window.setTimeout(connect, delay);
      };
    };
    api('/replay/patients').then((s: Snapshot) => { if (!stopped) acceptSnapshot(s); }).catch(cause => setError(String(cause)));
    connect();
    return () => { stopped = true; requestGeneration.current++; if (retryRef.current !== null) clearTimeout(retryRef.current); socketRef.current?.close(1000, 'view closed'); socketRef.current = null; setConnection('Disconnected'); };
  }, [token, api, acceptSnapshot, fetchHistory]);

  useEffect(() => { if (selected && snapshot) void fetchHistory(selected, snapshot.session_id); }, [selected, snapshot?.session_id, fetchHistory]);
  const selectedRow = snapshot?.patients.find(row => row.patient_id === selected);
  const viewedRow = history.find(row => row.patient_id === selected && row.hour === (inspectedHour ?? snapshot?.hour)) || (inspectedHour === null ? selectedRow : undefined);
  const chartHistory = useMemo(() => history.filter(row => row.patient_id === selected && row.hour <= (inspectedHour ?? snapshot?.hour ?? 0)), [history, selected, inspectedHour, snapshot?.hour]);
  const hasPendingDocuments = documents.some(doc => doc.status === 'uploaded' || doc.status === 'processing');

  useEffect(() => {
    if (!documentPatient || !hasPendingDocuments) return;
    let attempts = 0;
    const timer = window.setInterval(async () => {
      attempts += 1;
      try {
        const page = await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`);
        setDocuments(page.items);
        if (!page.items.some((doc: DocumentSummary) => doc.status === 'uploaded' || doc.status === 'processing') || attempts >= 15) window.clearInterval(timer);
      } catch (cause) { setError(String(cause)); window.clearInterval(timer); }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [documentPatient, hasPendingDocuments, api]);

  async function control(command: string, body?: object) {
    if (commandLock.current || connection !== 'Connected') return;
    commandLock.current = true; setBusy(true); setError('');
    try { const next = await api(`/replay/${command}`, { method: 'POST', ...(body ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : {}) }); acceptSnapshot(next as Snapshot); }
    catch (cause) { setError(String(cause)); try { acceptSnapshot(await api('/replay/patients') as Snapshot); } catch (refreshError) { setError(`${String(cause)} · State refresh failed: ${String(refreshError)}`); } }
    finally { commandLock.current = false; setBusy(false); }
  }

  async function loadDocuments() {
    if (!documentPatient.trim()) { setError('Enter an authorized document patient ID first.'); return; }
    setDocBusy(true); setError('');
    try { const page = await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`); setDocuments(page.items); }
    catch (cause) { setError(String(cause)); setDocuments([]); }
    finally { setDocBusy(false); }
  }
  async function documentAction(action: string, documentId?: string) {
    if (!documentPatient.trim()) { setError('Enter an authorized document patient ID first.'); return; }
    setDocBusy(true); setError('');
    try {
      if (action === 'upload') {
        const input = document.getElementById('document-file') as HTMLInputElement; const file = input.files?.[0]; if (!file) throw new Error('Choose a document to upload.');
        const form = new FormData(); form.append('file', file); await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents`, { method: 'POST', body: form }); input.value = '';
      } else if (action === 'delete' && documentId) { if (!window.confirm('Delete this document and its indexed content?')) return; await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents/${documentId}`, { method: 'DELETE' }); }
      else if (action === 'reprocess' && documentId) await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents/${documentId}/reprocess`, { method: 'POST' });
      await loadDocuments();
    } catch (cause) { setError(String(cause)); }
    finally { setDocBusy(false); }
  }
  async function queryDocuments(mode: 'retrieve' | 'query') {
    if (!documentPatient.trim() || !question.trim()) { setError('Enter an authorized document patient ID and a question.'); return; }
    setError(''); setDocBusy(true); setEvidence(null); setAnswer(null);
    try {
      if (mode === 'retrieve') {
        const page = await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`);
        setDocuments(page.items);
      }
      const result = await api(`/patients/${encodeURIComponent(documentPatient.trim())}/${mode}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: question.trim() }) });
      if (mode === 'retrieve') setEvidence(result); else setAnswer(result);
    }
    catch (cause) { setError(String(cause)); }
    finally { setDocBusy(false); }
  }

  if (!token) return <main className="login"><header><b>VITALWATCH</b><span>SYNTHETIC REPLAY · RESEARCH ONLY</span></header><section><h1>Clinical timelines, made reviewable.</h1><p>Enter a short-lived development access token from your local operator. It remains in memory for this browser session.</p><form onSubmit={event => { event.preventDefault(); if (draft.trim()) setToken(draft.trim()); }}><input type="password" autoComplete="off" value={draft} onChange={event => setDraft(event.target.value)} placeholder="Development access token" aria-label="Development access token"/><button>Connect securely</button></form>{error && <p role="alert">{error}</p>}</section></main>;

  return <><header className="top"><b>VITALWATCH</b><nav><button aria-current={view === 'Replay' ? 'page' : undefined} onClick={() => setView('Replay')}>Replay</button><button aria-current={view === 'Documents' ? 'page' : undefined} onClick={() => setView('Documents')}>Documents</button></nav><span className="tag">SYNTHETIC REPLAY · RESEARCH ONLY</span><span className="status" role="status" aria-live="polite">● {connection}</span><button onClick={() => { socketRef.current?.close(1000, 'logout'); setToken(''); setSnapshot(null); snapshotRef.current = null; setHistory([]); historyRef.current = []; setDocuments([]); setEvidence(null); setAnswer(null); }}>Disconnect</button></header>
    {view === 'Replay' ? <><section className="controls"><strong>Server hour {snapshot?.hour ?? '—'} / {snapshot?.end_hour ?? '—'}</strong><span>{snapshot?.status ?? 'Loading replay'}</span><button disabled={busy || connection !== 'Connected' || snapshot?.status === 'completed'} onClick={() => void control(snapshot?.status === 'running' ? 'pause' : 'start')}>{snapshot?.status === 'running' ? 'Pause' : 'Play'}</button><button disabled={busy || connection !== 'Connected' || snapshot?.status === 'completed'} onClick={() => void control('step')}>Next hour</button><button disabled={busy || connection !== 'Connected'} onClick={() => { if ((snapshot?.hour ?? 49) > 49 && !window.confirm('Reset replay to its first released hour?')) return; void control('reset'); }}>Reset</button><label>Speed <select disabled={busy || connection !== 'Connected'} value={snapshot?.seconds_per_hour ?? 3} onChange={event => void control('speed', { seconds_per_hour: Number(event.target.value) })}><option value="0.5">0.5 sec/hour</option><option value="1.5">1.5 sec/hour</option><option value="3">3 sec/hour</option><option value="10">10 sec/hour</option></select></label></section>{error && <p className="error" role="alert">{error}</p>}
      <div className="layout"><aside><h2>Priority board</h2>{snapshot?.patients.map((row, index) => <button className={`patient ${selected === row.patient_id ? 'active' : ''}`} key={row.patient_id} onClick={() => { setSelected(row.patient_id); setInspectedHour(null); }}><b>{row.patient_id}</b><span>{(row.score * 100).toFixed(1)}%</span><small>{row.alert ? 'Review flagged' : 'No flag'} · Rank {index + 1}</small></button>)}{!snapshot && <p>Waiting for the authenticated replay snapshot…</p>}</aside>
      <main><div className="title"><div><small>SELECTED SYNTHETIC PATIENT</small><h1>{selected || '—'} <em>Viewing hour {inspectedHour ?? snapshot?.hour ?? '—'}</em></h1></div><span>{snapshot?.prediction.model} · {snapshot?.prediction.version}</span></div>
        <label>Inspect released history · Hour {inspectedHour ?? snapshot?.hour ?? '—'}<input type="range" min={chartHistory[0]?.hour ?? snapshot?.hour ?? 49} max={snapshot?.hour ?? 49} value={inspectedHour ?? snapshot?.hour ?? 49} disabled={!snapshot || snapshot.status === 'running' || chartHistory.length < 2} onChange={event => setInspectedHour(Number(event.target.value))}/></label>{inspectedHour !== null && <button onClick={() => setInspectedHour(null)}>Return to latest</button>}
        <Suspense fallback={<p role="status">Loading risk chart…</p>}><RiskChart hours={chartHistory.map(row => row.hour)} scores={chartHistory.map(row => row.score)} threshold={snapshot?.prediction.threshold}/></Suspense>
        <div className="vitals">{Object.entries(labels).map(([key, label]) => <article key={key}><small>{label}</small><b>{viewedRow?.vitals[key] == null ? 'No reading' : viewedRow.vitals[key]}</b><span>{snapshot?.prediction.units[key] ?? ''}</span><aside>Forecast at H+{snapshot?.prediction.horizon_hours ?? '—'}: {viewedRow?.forecast[key] ?? 'Unavailable'}</aside></article>)}</div>
        <div className="evidence"><h2>What changed</h2><p>{viewedRow?.description ?? 'No released observation is available for this hour.'}</p><b>{viewedRow?.alert ? 'Review flagged' : 'No flag'} · Fixed rule: {viewedRow?.rule_alert ? 'Flagged' : 'No flag'}</b><small>Score change: {((viewedRow?.score_change ?? 0) * 100) >= 0 ? '+' : ''}{((viewedRow?.score_change ?? 0) * 100).toFixed(1)} percentage points · Model target: first positive dataset flag within the next {snapshot?.prediction.horizon_hours ?? '—'} hours.</small></div>
        <details><summary>Accessible released values</summary><table><thead><tr><th>Hour</th><th>Score</th><th>Flag</th>{Object.entries(labels).map(([key, label]) => <th key={key}>{label}</th>)}</tr></thead><tbody>{chartHistory.map(row => <tr key={row.hour}><td>H{row.hour}</td><td>{(row.score * 100).toFixed(2)}%</td><td>{row.alert ? 'Review flagged' : 'No flag'}</td>{Object.keys(labels).map(key => <td key={key}>{row.vitals[key] ?? 'No reading'}</td>)}</tr>)}</tbody></table></details>
      </main></div></> : <main className="documents"><h1>Document evidence workspace</h1><p>Independent from synthetic replay. Enter an explicitly authorized document patient ID; replay identity is never copied into this field.</p><input placeholder="Authorized document patient ID" value={documentPatient} onChange={event => { setDocumentPatient(event.target.value); setDocuments([]); setEvidence(null); setAnswer(null); }} aria-label="Authorized document patient ID"/><button disabled={docBusy} onClick={() => void loadDocuments()}>Load documents</button><label className="upload">Upload PDF, PNG, JPEG, TXT or DOCX<input id="document-file" type="file" accept=".pdf,.png,.jpg,.jpeg,.txt,.docx" onChange={() => void documentAction('upload')}/></label>{error && <p className="error" role="alert">{error}</p>}
      <section><h2>Documents · {documents.length}</h2>{docBusy && <p role="status">Working with the authorized document workspace…</p>}{documents.length === 0 ? <p>No documents loaded. Load the authorized patient’s document list to see processing states.</p> : documents.map(doc => <article className="doc" key={doc.id}><b>{doc.source_name}</b><span className={`doc-status ${doc.status}`}>{doc.status}</span><small>{doc.status === 'processing' ? 'Text extraction and local indexing are in progress.' : doc.status === 'uploaded' ? 'Upload complete; processing is queued. This list refreshes automatically for a short period.' : doc.status === 'failed' ? 'Processing failed. Check local service logs before retrying.' : doc.status === 'quarantined' ? 'This file was quarantined and is unavailable for retrieval.' : 'Processing complete.'}</small><small>{(doc.size_bytes / 1024).toFixed(1)} KB · Updated {new Date(doc.updated_at).toLocaleString()}</small>{(doc.status === 'failed' || doc.status === 'uploaded') && <button disabled={docBusy} onClick={() => void documentAction('reprocess', doc.id)}>Reprocess</button>}<button disabled={docBusy} onClick={() => void documentAction('delete', doc.id)}>Delete</button></article>)}</section>
      <section><h2>Evidence retrieval and verified question answering</h2><textarea value={question} onChange={event => setQuestion(event.target.value)} placeholder="Ask a question about the authorized documents"/><button disabled={docBusy} onClick={() => void queryDocuments('retrieve')}>Retrieve evidence</button><button disabled={docBusy} onClick={() => void queryDocuments('query')}>Ask verified question</button>{docBusy && <p role="status">Retrieving authorized evidence or checking the verified-answer workflow…</p>}{!docBusy && !evidence && !answer && <p>Results will show source document and page provenance. If reasoning is unavailable or evidence is insufficient, the API returns an explicit abstention.</p>}{evidence && <EvidenceResult value={evidence} mode="retrieval" documents={documents}/ >}{answer && <EvidenceResult value={answer} mode="answer" documents={documents}/>}</section>
    </main>}</>;
}

function EvidenceResult({ value, mode, documents }: { value: any; mode: 'retrieval' | 'answer'; documents: DocumentSummary[] }) {
  if (mode === 'retrieval') {
    const documentNames = new Map(documents.map(document => [document.id, document.source_name]));
    return <section className="result"><h3>Evidence retrieval: {value.retrieval_status ?? 'unavailable'}</h3><p>Query: {value.query}</p>{value.retrieval_status === 'no_evidence' && <p className="notice">No matching evidence was retrieved. {value.missing_information?.join(' ')}</p>}
      {(value.sources ?? []).map((source: any) => <article key={`${source.document_id}:${source.page_number}`}><b>{documentNames.get(source.document_id) ?? `Document ${source.document_id}`} · Page {source.page_number}</b><p>Source included in retrieval ({source.method}; {source.quality} source quality).</p><small>Document ID {source.document_id} · {source.method} · relevance {(source.score * 100).toFixed(1)}%</small></article>)}
      {(value.observations ?? []).map((observation: any) => <article key={observation.evidence_id}><b>Evidence excerpt · {observation.status}</b><p>{observation.raw_name}: {observation.value_lexeme ?? 'value not extracted'}{observation.unit_lexeme ? ` ${observation.unit_lexeme}` : ''}</p><small>{documentNames.get(observation.source.document_id) ?? `Document ${observation.source.document_id}`} · Page {observation.source.page_number} · {observation.source.method} · {observation.source.quality}</small></article>)}
      {(value.findings ?? []).map((finding: any) => <article key={finding.canonical_name}><b>{finding.canonical_name} · {finding.status}</b><p>Supporting evidence references: {finding.evidence_ids.join(', ')}</p></article>)}
      {(value.conflicts ?? []).map((conflict: any) => <article key={conflict.canonical_name}><b>Conflicting evidence · {conflict.canonical_name}</b><p>Values: {conflict.value_lexemes.join(', ')} · Units: {conflict.unit_lexemes.join(', ')}</p></article>)}
      {(value.missing_information ?? []).map((missing: string) => <p key={missing}>Missing information: {missing}</p>)}
      {(value.sources ?? []).length > 0 && (value.observations ?? []).length === 0 && <p>Source documents were retrieved, but this response contains no parsed observation excerpts. Inspect the source document directly; no text has been synthesized.</p>}
      {(value.sources ?? []).length === 0 && value.retrieval_status !== 'no_evidence' && <p>No source provenance was included in the retrieval response.</p>}
    </section>;
  }
  const result = value.result ?? {}; return <section className="result"><h3>Answer outcome: {result.status ?? 'unavailable'}</h3>{result.status === 'external_unavailable' && <p className="notice" role="status">AI reasoning is unavailable in this local-only configuration. No generated answer was produced. Use “Retrieve evidence” to inspect source material, or review the returned abstention details.</p>}{value.verification_summary && <p>Verification: {value.verification_summary}</p>}{result.clinician_review_required && <b>Clinician review required</b>}{result.abstain_reason && <p className="notice">No verified answer: {result.abstain_reason}.</p>}{(result.verified_facts ?? []).map((claim: any, index: number) => <article key={`fact-${index}`}><b>Verified fact · {claim.confidence ?? 'confidence not supplied'}</b><p>{claim.text}</p><small>{(claim.citations ?? []).map((cite: any) => `Document ${cite.document_id}, page ${cite.page_number}`).join(' · ')}</small></article>)}{(result.hypotheses ?? []).map((claim: any, index: number) => <article key={`hypothesis-${index}`}><b>Hypothesis · Not a verified fact</b><p>{claim.text}</p></article>)}{(result.conflicts ?? []).map((conflict: any, index: number) => <article key={`conflict-${index}`}><b>Conflicting evidence</b><p>{JSON.stringify(conflict)}</p></article>)}{[...(result.missing_information ?? []), ...(result.uncertainty ?? []), ...(result.unresolved_disagreements ?? []), ...(result.review_notices ?? [])].map((notice: string, index: number) => <p key={index}>{notice}</p>)}<details><summary>Full evidence and verification record</summary><pre>{JSON.stringify(value.evidence, null, 2)}</pre></details></section>;
}

createRoot(document.getElementById('root')!).render(<App/>);
