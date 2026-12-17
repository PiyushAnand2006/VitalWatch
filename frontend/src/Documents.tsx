import { useCallback, useEffect, useState } from 'react';
type DocumentSummary = {
  id: string;
  source_name: string;
  status: string;
  size_bytes: number;
  created_at: string;
  updated_at: string;
};
type RequestApi = (path: string, options?: RequestInit) => Promise<any>;
export function Documents({ request }: { request: RequestApi }) {
  const [external, setExternal] = useState<boolean | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    request('/providers', { signal: controller.signal })
      .then((info) => setExternal(Boolean(info.external_llm_enabled && !info.local_only)))
      .catch(() => setExternal(null));
    return () => controller.abort();
  }, [request]);
  const [documentPatient, setDocumentPatient] = useState('');
  const [denied, setDenied] = useState(false);
  const deny = useCallback(() => setDenied(true), []);
  return (
    <main className="documents">
      <h1>Patient documents</h1>
      <p>
        Enter an authorized document patient ID. In the local demo, use <strong>demo-a</strong> for
        the sample PDFs. S01 through S06 are replay IDs.
      </p>
      <p>
        {external === true
          ? 'External AI is enabled. Ask verified question can send a screened question and selected evidence to model providers. Use synthetic data only.'
          : external === false
            ? 'Local mode. External AI is off.'
            : 'External AI status unknown. Verified questions may use external providers.'}{' '}
        Retrieve evidence stays local.
      </p>
      <input
        placeholder="Authorized document patient ID"
        value={documentPatient}
        onChange={(event) => {
          setDocumentPatient(event.target.value);
          setDenied(false);
        }}
        aria-label="Authorized document patient ID"
      />
      {denied ? (
        <p className="error" role="alert">
          Access denied. This account cannot open documents for that ID.{' '}
          {documentPatient.trim() !== 'demo-a' && (
            <button
              type="button"
              onClick={() => {
                setDocumentPatient('demo-a');
                setDenied(false);
              }}
            >
              Use demo-a
            </button>
          )}
        </p>
      ) : (
        <Workspace
          key={documentPatient}
          documentPatient={documentPatient.trim()}
          request={request}
          deny={deny}
        />
      )}
    </main>
  );
}
function Workspace({
  documentPatient,
  request,
  deny,
}: {
  documentPatient: string;
  request: RequestApi;
  deny: () => void;
}) {
  const [controller] = useState(() => new AbortController());
  useEffect(() => () => controller.abort(), [controller]);
  const api = useCallback(
    async (path: string, options?: RequestInit) => {
      const { signal } = controller;
      signal.throwIfAborted();
      try {
        return await request(path, { ...options, signal });
      } catch (err) {
        if (!signal.aborted && err instanceof DOMException && err.name === 'NotAllowedError')
          deny();
        throw err;
      }
    },
    [controller, request, deny],
  );
  const [error, setError] = useState(''),
    [conversation, setConversation] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]),
    [question, setQuestion] = useState(''),
    [evidence, setEvidence] = useState<any>(null),
    [answer, setAnswer] = useState<any>(null),
    [docBusy, setDocBusy] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [uploadStatus, setUploadStatus] = useState('');
  const hasPendingDocuments = documents.some(
    (doc) => doc.status === 'uploaded' || doc.status === 'processing',
  );

  useEffect(() => {
    if (docBusy || !documentPatient || !hasPendingDocuments) return;
    let active = true;
    let attempts = 0;
    const timer = window.setInterval(async () => {
      attempts += 1;
      try {
        const page = await api(
          `/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`,
        );
        if (!active) return;
        setDocuments(page.items);
        if (
          !page.items.some(
            (doc: DocumentSummary) => doc.status === 'uploaded' || doc.status === 'processing',
          ) ||
          attempts >= 90
        )
          window.clearInterval(timer);
      } catch (cause) {
        setError(cause instanceof Error ? cause.message : String(cause));
        window.clearInterval(timer);
      }
    }, 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [docBusy, documentPatient, hasPendingDocuments, api]);
  function newConversation() {
    setConversation(null);
    setQuestion('');
    setEvidence(null);
    setAnswer(null);
    setError('');
  }
  async function deleteConversation() {
    if (!conversation || !window.confirm('Delete this conversation from the server?')) return;
    setDocBusy(true);
    try {
      await api(
        '/patients/' +
          encodeURIComponent(documentPatient) +
          '/conversations/' +
          encodeURIComponent(conversation),
        { method: 'DELETE' },
      );
      newConversation();
    } catch (err) {
      setError(String(err));
    } finally {
      setDocBusy(false);
    }
  }
  async function loadDocuments() {
    if (!documentPatient.trim()) {
      setError('Enter an authorized document patient ID first.');
      return;
    }
    setDocBusy(true);
    setError('');
    try {
      try {
        const page = await api(
          `/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`,
        );
        setDocuments(page.items);
      } catch {
        // A document-list refresh is only needed for friendly source names;
        // it must not prevent the question request from running.
      }
      setLoaded(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
      setDocuments([]);
      setLoaded(false);
    } finally {
      setDocBusy(false);
    }
  }
  async function upload(files: File[]) {
    if (!documentPatient || docBusy || files.length === 0) return;
    setDocBusy(true);
    setError('');
    setUploadStatus('');
    const failures: string[] = [];
    let count = 0;
    try {
      for (const file of files) {
        if (controller.signal.aborted) return;
        setUploadStatus(
          'Uploading ' +
            file.name +
            ' (' +
            (count + failures.length + 1) +
            ' of ' +
            files.length +
            ')',
        );
        const form = new FormData();
        form.append('file', file);
        try {
          await api('/patients/' + encodeURIComponent(documentPatient) + '/documents', {
            method: 'POST',
            body: form,
          });
          count++;
        } catch (err) {
          if (controller.signal.aborted) return;
          failures.push(file.name + ' - ' + (err instanceof Error ? err.message : String(err)));
        }
      }
      if (count) await loadDocuments();
      setUploadStatus(
        count
          ? count + ' of ' + files.length + ' uploaded. Check the status of each report below.'
          : '',
      );
      if (failures.length) setError(failures.join(' '));
    } finally {
      setDocBusy(false);
    }
  }
  async function documentAction(action: string, documentId?: string) {
    if (!documentPatient.trim()) {
      setError('Enter an authorized document patient ID first.');
      return;
    }
    setUploadStatus('');
    setDocBusy(true);
    setError('');
    try {
      if (action === 'delete' && documentId) {
        if (!window.confirm('Delete this document and its indexed content?')) return;
        await api(
          `/patients/${encodeURIComponent(documentPatient.trim())}/documents/${documentId}`,
          { method: 'DELETE' },
        );
      } else if (action === 'reprocess' && documentId)
        await api(
          `/patients/${encodeURIComponent(documentPatient.trim())}/documents/${documentId}/reprocess`,
          { method: 'POST' },
        );
      await loadDocuments();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setDocBusy(false);
    }
  }
  async function queryDocuments(mode: 'retrieve' | 'query') {
    if (!documentPatient.trim() || !question.trim()) {
      setError('Enter an authorized document patient ID and a question.');
      return;
    }
    setError('');
    setDocBusy(true);
    setEvidence(null);
    setAnswer(null);
    try {
      try {
        const page = await api(
          `/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`,
        );
        setDocuments(page.items);
      } catch {
        // Keep answering available if this optional source-name refresh fails.
      }
      const result = await api(`/patients/${encodeURIComponent(documentPatient.trim())}/${mode}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: question.trim(),
          conversation_id: mode === 'query' ? conversation : undefined,
        }),
      });
      if (mode === 'retrieve') setEvidence(result);
      else {
        setConversation(result.conversation_id ?? null);
        setAnswer(result);
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setDocBusy(false);
    }
  }
  return (
    <>
      <button
        disabled={docBusy || !documentPatient}
        onClick={() => {
          setUploadStatus('');
          void loadDocuments();
        }}
      >
        Load documents
      </button>
      <p>
        {!documentPatient
          ? 'Enter the ID above, then select Load documents to see existing reports.'
          : 'Choose files or drop them below to upload immediately. Use Load documents to check earlier uploads.'}
      </p>
      <label
        className="upload"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          void upload(Array.from(e.dataTransfer.files));
        }}
      >
        Upload PDF, PNG, JPEG, TXT or DOCX
        <input
          disabled={docBusy || !documentPatient}
          id="document-file"
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.txt,.docx"
          multiple
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = '';
            void upload(files);
          }}
        />
      </label>
      {uploadStatus && <p role="status">{uploadStatus}</p>}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <section>
        <h2>Documents · {documents.length}</h2>
        {docBusy && <p role="status">Working with the authorized document workspace…</p>}
        {documents.length === 0 ? (
          <p>
            {loaded
              ? 'No documents yet. Upload your first report above.'
              : 'Select the file itself in the file picker. For sample reports, open tests/fixtures/rag in the project folder.'}
          </p>
        ) : (
          documents.map((doc) => (
            <article className="doc" key={doc.id}>
              <b>{doc.source_name}</b>
              <span className={`doc-status ${doc.status}`}>{doc.status}</span>
              <small>
                {doc.status === 'processing'
                  ? 'Text extraction and local indexing are in progress.'
                  : doc.status === 'uploaded'
                    ? 'Upload complete; processing is queued. This list refreshes automatically for a short period.'
                    : doc.status === 'failed'
                      ? 'Processing failed. Check local service logs before retrying.'
                      : doc.status === 'quarantined'
                        ? 'This file was quarantined and is unavailable for retrieval.'
                        : 'Processing complete.'}
              </small>
              <small>
                {(doc.size_bytes / 1024).toFixed(1)} KB · Updated{' '}
                {new Date(doc.updated_at).toLocaleString()}
              </small>
              {(doc.status === 'failed' || doc.status === 'uploaded') && (
                <button disabled={docBusy} onClick={() => void documentAction('reprocess', doc.id)}>
                  Reprocess
                </button>
              )}
              <button disabled={docBusy} onClick={() => void documentAction('delete', doc.id)}>
                Delete
              </button>
            </article>
          ))
        )}
      </section>
      <section>
        <h2>Ask about these documents</h2>
        <button disabled={docBusy} onClick={newConversation}>
          New conversation
        </button>
        <button disabled={docBusy || !conversation} onClick={deleteConversation}>
          Delete conversation
        </button>
        <p>
          {conversation
            ? 'Follow-up questions use this conversation. Starting a new one leaves the previous conversation on the server.'
            : 'Ask a verified question to start a conversation.'}
        </p>
        <textarea
          maxLength={2000}
          aria-label="Document question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask a question about the authorized documents"
        />
        <button disabled={docBusy} onClick={() => void queryDocuments('retrieve')}>
          Retrieve evidence
        </button>
        <button disabled={docBusy} onClick={() => void queryDocuments('query')}>
          Ask verified question
        </button>
        {docBusy && (
          <p role="status">
            Retrieving authorized evidence or checking the verified-answer workflow…
          </p>
        )}
        {!docBusy && !evidence && !answer && (
          <p>
            Results will show source document and page provenance. If reasoning is unavailable or
            evidence is insufficient, the API returns an explicit abstention.
          </p>
        )}
        {evidence && <EvidenceResult value={evidence} mode="retrieval" documents={documents} />}
        {answer && <EvidenceResult value={answer} mode="answer" documents={documents} />}
      </section>
    </>
  );
}
function EvidenceResult({
  value,
  mode,
  documents,
}: {
  value: any;
  mode: 'retrieval' | 'answer';
  documents: DocumentSummary[];
}) {
  const result = mode === 'answer' ? (value.result ?? {}) : null;
  const packageData = mode === 'retrieval' ? value : (value.evidence ?? {});
  const documentNames = new Map(documents.map((document) => [document.id, document.source_name]));
  const requestedLabs: string[] = packageData.requested_labs ?? [];
  const requested = new Set(requestedLabs.map((lab: string) => lab.toLowerCase()));
  const observations: any[] = [...(packageData.observations ?? [])].sort((a, b) => {
    const aRank = requested.has((a.canonical_name ?? '').toLowerCase()) ? 0 : 1;
    const bRank = requested.has((b.canonical_name ?? '').toLowerCase()) ? 0 : 1;
    return aRank - bRank || (a.canonical_name ?? '').localeCompare(b.canonical_name ?? '');
  });
  const sourceName = (id: string) => documentNames.get(id) ?? 'Source document';
  const statusLabel: Record<string, string> = {
    verified: 'Verified answer',
    verification_failed: 'Could not verify this answer',
    external_unavailable: 'Reasoning service unavailable',
    insufficient_evidence: 'Not enough evidence',
    privacy_blocked: 'Request blocked by privacy checks',
    safety_escalation: 'Needs urgent clinical review',
  };
  if (mode === 'retrieval') {
    return (
      <section className="result">
        <h3>Evidence for your question</h3>
        <p>Question: {value.query}</p>
        {value.retrieval_status === 'no_evidence' && (
          <p className="notice">No matching evidence was found. {value.missing_information?.join(' ')}</p>
        )}
        {requestedLabs.length > 0 && <p>Prioritized findings: {requestedLabs.join(', ')}</p>}
        {observations.length > 0 ? (
          <table>
            <thead><tr><th>Finding</th><th>Result</th><th>Reference range</th><th>Source</th></tr></thead>
            <tbody>{observations.map((observation) => (
              <tr key={observation.evidence_id}>
                <th scope="row">{observation.canonical_name ?? observation.raw_name}</th>
                <td>{observation.value_lexeme ?? 'Not extracted'}{observation.unit_lexeme ? ` ${observation.unit_lexeme}` : ''}</td>
                <td>{observation.reference_range_lexeme ?? 'Not listed'}</td>
                <td>{sourceName(observation.source?.document_id)} · page {observation.source?.page_number ?? '—'}</td>
              </tr>
            ))}</tbody>
          </table>
        ) : <p>No structured lab values were found in the retrieved pages.</p>}
        {(value.conflicts ?? []).map((conflict: any) => (
          <p className="notice" key={conflict.canonical_name}>Conflicting results for {conflict.canonical_name}: {conflict.value_lexemes.join(', ')} {conflict.unit_lexemes.join(', ')}</p>
        ))}
        <details><summary>Technical details</summary><pre>{JSON.stringify(value, null, 2)}</pre></details>
      </section>
    );
  }
  return (
    <section className="result">
      <h3>{statusLabel[result.status] ?? 'Answer status unavailable'}</h3>
      {result.status === 'verification_failed' && (
        <p className="notice" role="status">The available evidence could not be verified to the required standard, so no answer is shown. Review the source values below or try a narrower question.</p>
      )}
      {result.status === 'external_unavailable' && (
        <p className="notice" role="status">
          The reasoning service is unavailable. No generated answer was produced. Use “Retrieve
          evidence” to inspect source material, or review the returned abstention details.
        </p>
      )}
      {value.verification_summary && <p>Verification: {value.verification_summary.replaceAll('_', ' ')}</p>}
      {result.clinician_review_required && <b>Clinician review required</b>}
      {result.abstain_reason && result.status !== 'verification_failed' && (
        <p className="notice">No verified answer: {String(result.abstain_reason).replaceAll('_', ' ')}.</p>
      )}
      {(result.verified_facts ?? []).map((claim: any, index: number) => (
        <article key={`fact-${index}`}>
          <b>Verified fact · {claim.confidence ?? 'confidence not supplied'}</b>
          <p>{claim.text}</p>
          <small>
            {(claim.citations ?? []).map((cite: any) => `${sourceName(cite.document_id)}, page ${cite.page_number}`).join(' · ')}
          </small>
        </article>
      ))}
      {(result.hypotheses ?? []).map((claim: any, index: number) => (
        <article key={`hypothesis-${index}`}>
          <b>Hypothesis · Not a verified fact</b>
          <p>{claim.text}</p>
        </article>
      ))}
      {(result.conflicts ?? []).map((conflict: any, index: number) => (
        <article key={`conflict-${index}`}>
          <b>Conflicting evidence</b>
          <p>{JSON.stringify(conflict)}</p>
        </article>
      ))}
      {[
        ...(result.missing_information ?? []),
        ...(result.uncertainty ?? []),
        ...(result.unresolved_disagreements ?? []),
      ].map((notice: string, index: number) => (
        <p key={index}>{notice}</p>
      ))}
      {observations.length > 0 && <>
        <h4>Relevant lab results</h4>
        {requestedLabs.length > 0 && <p>Findings related to your question appear first.</p>}
        <table><thead><tr><th>Finding</th><th>Result</th><th>Reference range</th><th>Source</th></tr></thead>
          <tbody>{observations.map((observation) => <tr key={observation.evidence_id}>
            <th scope="row">{observation.canonical_name ?? observation.raw_name}</th>
            <td>{observation.value_lexeme ?? 'Not extracted'}{observation.unit_lexeme ? ` ${observation.unit_lexeme}` : ''}</td>
            <td>{observation.reference_range_lexeme ?? 'Not listed'}</td>
            <td>{sourceName(observation.source?.document_id)} · page {observation.source?.page_number ?? '—'}</td>
          </tr>)}</tbody>
        </table>
      </>}
      <details><summary>Technical details</summary><pre>{JSON.stringify({result, evidence: value.evidence}, null, 2)}</pre></details>
    </section>
  );
}
