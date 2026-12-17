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
  const [documentPatient, setDocumentPatient] = useState('');
  const [denied, setDenied] = useState(false);
  const deny = useCallback(() => setDenied(true), []);
  return (
    <main className="documents">
      <h1>Document evidence workspace</h1>
      <p>
        Independent from synthetic replay. Enter an explicitly authorized document patient ID;
        replay identity is never copied into this field.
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
          Access denied. This account has no grant for that patient.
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
          attempts >= 15
        )
          window.clearInterval(timer);
      } catch (cause) {
        setError(String(cause));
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
      const page = await api(
        `/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`,
      );
      setDocuments(page.items);
    } catch (cause) {
      setError(String(cause));
      setDocuments([]);
    } finally {
      setDocBusy(false);
    }
  }
  async function documentAction(action: string, documentId?: string) {
    if (!documentPatient.trim()) {
      setError('Enter an authorized document patient ID first.');
      return;
    }
    setDocBusy(true);
    setError('');
    try {
      if (action === 'upload') {
        const input = document.getElementById('document-file') as HTMLInputElement;
        const file = input.files?.[0];
        if (!file) throw new Error('Choose a document to upload.');
        const form = new FormData();
        form.append('file', file);
        await api(`/patients/${encodeURIComponent(documentPatient.trim())}/documents`, {
          method: 'POST',
          body: form,
        });
        input.value = '';
      } else if (action === 'delete' && documentId) {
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
      setError(String(cause));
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
      if (mode === 'retrieve') {
        const page = await api(
          `/patients/${encodeURIComponent(documentPatient.trim())}/documents?page=1&page_size=100`,
        );
        setDocuments(page.items);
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
      setError(String(cause));
    } finally {
      setDocBusy(false);
    }
  }
  return (
    <>
      <button disabled={docBusy} onClick={() => void loadDocuments()}>
        Load documents
      </button>
      <label className="upload">
        Upload PDF, PNG, JPEG, TXT or DOCX
        <input
          disabled={docBusy || !documentPatient}
          id="document-file"
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.txt,.docx"
          onChange={() => void documentAction('upload')}
        />
      </label>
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
            No documents loaded. Load the authorized patient’s document list to see processing
            states.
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
        <h2>Evidence retrieval and verified question answering</h2>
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
  if (mode === 'retrieval') {
    const documentNames = new Map(documents.map((document) => [document.id, document.source_name]));
    return (
      <section className="result">
        <h3>Evidence retrieval: {value.retrieval_status ?? 'unavailable'}</h3>
        <p>Query: {value.query}</p>
        {value.retrieval_status === 'no_evidence' && (
          <p className="notice">
            No matching evidence was retrieved. {value.missing_information?.join(' ')}
          </p>
        )}
        {(value.sources ?? []).map((source: any) => (
          <article key={`${source.document_id}:${source.page_number}`}>
            <b>
              {documentNames.get(source.document_id) ?? `Document ${source.document_id}`} · Page{' '}
              {source.page_number}
            </b>
            <p>
              Source included in retrieval ({source.method}; {source.quality} source quality).
            </p>
            <small>
              Document ID {source.document_id} · {source.method} · relevance{' '}
              {(source.score * 100).toFixed(1)}%
            </small>
          </article>
        ))}
        {(value.observations ?? []).map((observation: any) => (
          <article key={observation.evidence_id}>
            <b>Evidence excerpt · {observation.status}</b>
            <p>
              {observation.raw_name}: {observation.value_lexeme ?? 'value not extracted'}
              {observation.unit_lexeme ? ` ${observation.unit_lexeme}` : ''}
            </p>
            <small>
              {documentNames.get(observation.source.document_id) ??
                `Document ${observation.source.document_id}`}{' '}
              · Page {observation.source.page_number} · {observation.source.method} ·{' '}
              {observation.source.quality}
            </small>
          </article>
        ))}
        {(value.findings ?? []).map((finding: any) => (
          <article key={finding.canonical_name}>
            <b>
              {finding.canonical_name} · {finding.status}
            </b>
            <p>Supporting evidence references: {finding.evidence_ids.join(', ')}</p>
          </article>
        ))}
        {(value.conflicts ?? []).map((conflict: any) => (
          <article key={conflict.canonical_name}>
            <b>Conflicting evidence · {conflict.canonical_name}</b>
            <p>
              Values: {conflict.value_lexemes.join(', ')} · Units:{' '}
              {conflict.unit_lexemes.join(', ')}
            </p>
          </article>
        ))}
        {(value.missing_information ?? []).map((missing: string) => (
          <p key={missing}>Missing information: {missing}</p>
        ))}
        {(value.sources ?? []).length > 0 && (value.observations ?? []).length === 0 && (
          <p>
            Source documents were retrieved, but this response contains no parsed observation
            excerpts. Inspect the source document directly; no text has been synthesized.
          </p>
        )}
        {(value.sources ?? []).length === 0 && value.retrieval_status !== 'no_evidence' && (
          <p>No source provenance was included in the retrieval response.</p>
        )}
      </section>
    );
  }
  const result = value.result ?? {};
  return (
    <section className="result">
      <h3>Answer outcome: {result.status ?? 'unavailable'}</h3>
      {result.status === 'external_unavailable' && (
        <p className="notice" role="status">
          AI reasoning is unavailable in this local-only configuration. No generated answer was
          produced. Use “Retrieve evidence” to inspect source material, or review the returned
          abstention details.
        </p>
      )}
      {value.verification_summary && <p>Verification: {value.verification_summary}</p>}
      {result.clinician_review_required && <b>Clinician review required</b>}
      {result.abstain_reason && (
        <p className="notice">No verified answer: {result.abstain_reason}.</p>
      )}
      {(result.verified_facts ?? []).map((claim: any, index: number) => (
        <article key={`fact-${index}`}>
          <b>Verified fact · {claim.confidence ?? 'confidence not supplied'}</b>
          <p>{claim.text}</p>
          <small>
            {(claim.citations ?? [])
              .map((cite: any) => `Document ${cite.document_id}, page ${cite.page_number}`)
              .join(' · ')}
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
        ...(result.review_notices ?? []),
      ].map((notice: string, index: number) => (
        <p key={index}>{notice}</p>
      ))}
      <details>
        <summary>Full evidence and verification record</summary>
        <pre>{JSON.stringify(value.evidence, null, 2)}</pre>
      </details>
    </section>
  );
}
