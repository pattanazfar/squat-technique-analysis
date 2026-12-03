import { FormEvent, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

const API = import.meta.env.VITE_API_URL ?? 'http://localhost:8000';

type User = { id: number; email: string };
type Finding = {
  repetition: number;
  criterion: string;
  title: string;
  source_pages: number[];
  status: string;
  timestamp_seconds: number;
  measurement: Record<string, number | string> | null;
  confidence: number;
  explanation: string;
  feedback: string;
};
type CriteriaSummary = {
  criterion: string;
  title: string;
  source_pages: number[];
  conclusion: string;
  status_counts: Record<string, number>;
};
type Summary = {
  repetitions_detected: number;
  notice: string;
  analysis_mode?: string;
  criteria_summary?: CriteriaSummary[];
};
type Video = {
  id: string;
  original_name: string;
  status: string;
  progress: number;
  error?: string;
  report?: { summary: Summary; findings: Finding[] };
};
type ChatCitation = {
  repetition?: number;
  timestamp_seconds?: number;
  source_pages: number[];
};
type ChatMessage = {
  id: number;
  role: 'assistant' | 'user';
  content: string;
  citations?: ChatCitation[];
};
type ChatResponse = {
  answer: string;
  citations: ChatCitation[];
};

async function request(path: string, options: RequestInit = {}) {
  const response = await fetch(API + path, { credentials: 'include', ...options });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({ detail: 'Request failed' }));
    throw new Error(detail.detail);
  }
  return response.status === 204 ? null : response.json();
}

function uploadVideo(file: File, onProgress: (progress: number) => void): Promise<Video> {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    const form = new FormData();
    form.append('file', file);
    request.open('POST', `${API}/videos`);
    request.withCredentials = true;
    request.upload.onprogress = event => {
      if (event.lengthComputable) onProgress(Math.round((event.loaded / event.total) * 100));
    };
    request.onerror = () => reject(new Error('Upload failed. Check that the API is running.'));
    request.onload = () => {
      let body: Record<string, unknown> = {};
      try { body = request.responseText ? JSON.parse(request.responseText) : {}; }
      catch { body = { detail: 'Upload failed with an invalid API response.' }; }
      if (request.status >= 200 && request.status < 300) resolve(body as Video);
      else reject(new Error(typeof body.detail === 'string' ? body.detail : 'Upload failed'));
    };
    request.send(form);
  });
}

function Auth({ onUser }: { onUser: (user: User) => void }) {
  const [mode, setMode] = useState<'login' | 'register'>('register');
  const [error, setError] = useState('');

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    const form = new FormData(event.currentTarget);
    try {
      onUser(await request(`/auth/${mode}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: form.get('email'), password: form.get('password') }),
      }));
    } catch (reason) {
      setError((reason as Error).message);
    }
  }

  return <main className="auth">
    <section>
      <p className="eyebrow">EVIDENCE-FIRST TECHNIQUE REVIEW</p>
      <h1>Squat<br />Evidence.</h1>
      <p className="lede">Upload a stable side-view squat. The app limits feedback to evidence that the video can support.</p>
      <div className="notice">Technique observation only. It is not medical advice or a safety clearance.</div>
    </section>
    <form className="card" onSubmit={submit}>
      <h2>{mode === 'register' ? 'Create your workspace' : 'Welcome back'}</h2>
      <label>Email<input name="email" type="email" required placeholder="you@example.com" /></label>
      <label>Password<input name="password" type="password" minLength={8} required placeholder="At least 8 characters" /></label>
      {error && <p className="error">{error}</p>}
      <button>{mode === 'register' ? 'Create account' : 'Sign in'}</button>
      <p className="switch">
        {mode === 'register' ? 'Already registered?' : 'New here?'}{' '}
        <button type="button" className="link" onClick={() => setMode(mode === 'register' ? 'login' : 'register')}>
          {mode === 'register' ? 'Sign in' : 'Create an account'}
        </button>
      </p>
    </form>
  </main>;
}

function Status({ video }: { video: Video }) {
  const label = video.status === 'complete'
    ? 'Analysis complete'
    : video.status === 'failed'
      ? 'Analysis stopped'
      : `Processing ${video.progress}%`;
  return <div className="status">
    <span className={'dot ' + video.status} />
    <strong>{label}</strong>
    {['queued', 'processing'].includes(video.status) && <div className="progress"><i style={{ width: `${video.progress}%` }} /></div>}
    {video.error && <p className="error">{video.error}</p>}
  </div>;
}

function statusLabel(status: string) {
  if (status === 'cannot_assess') return 'cannot assess';
  if (status === 'insufficient_evidence') return 'insufficient video evidence';
  if (status === 'mixed_evidence') return 'mixed evidence';
  if (status === 'observed') return 'observation';
  return status.replaceAll('_', ' ');
}

function backAngleLabel(finding: Finding) {
  if (finding.criterion !== 'back_angle') return null;
  const angle = finding.measurement?.shoulder_hip_ankle_angle_degrees;
  return typeof angle === 'number' && Number.isFinite(angle)
    ? `Observed back angle: ${angle.toFixed(1)}° at the bottom.`
    : 'Back-angle measurement was unavailable for this bottom position.';
}

function DepthReview({ video, finding, onSaved, onClose }: { video: Video; finding: Finding; onSaved: () => Promise<void>; onClose: () => void }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [points, setPoints] = useState<{ x: number; y: number }[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const [frameReady, setFrameReady] = useState(false);

  function drawFrame() {
    const source = videoRef.current;
    const canvas = canvasRef.current;
    if (!source || !canvas || !source.videoWidth || !source.videoHeight) return;
    canvas.width = source.videoWidth;
    canvas.height = source.videoHeight;
    const context = canvas.getContext('2d');
    if (!context) return;
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
    points.forEach((point, index) => {
      const x = point.x * canvas.width;
      const y = point.y * canvas.height;
      context.fillStyle = index === 0 ? '#c8f05a' : '#64d8ff';
      context.beginPath();
      context.arc(x, y, 8, 0, Math.PI * 2);
      context.fill();
      context.fillStyle = '#111713';
      context.font = 'bold 13px sans-serif';
      context.fillText(String(index + 1), x - 4, y + 5);
    });
  }

  useEffect(() => { drawFrame(); }, [points]);

  function pickPoint(event: React.MouseEvent<HTMLCanvasElement>) {
    const canvas = canvasRef.current;
    if (!canvas || !frameReady) return;
    const bounds = canvas.getBoundingClientRect();
    const point = {
      x: Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width)),
      y: Math.min(1, Math.max(0, (event.clientY - bounds.top) / bounds.height)),
    };
    setPoints(current => current.length >= 2 ? [point] : [...current, point]);
  }

  async function save() {
    if (points.length !== 2) return;
    setSaving(true);
    setError('');
    try {
      await request(`/videos/${video.id}/depth-review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repetition: finding.repetition, hip_crease_y: points[0].y, patella_top_y: points[1].y }),
      });
      await onSaved();
      onClose();
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setSaving(false);
    }
  }

  return <section className="depth-review">
    <div className="review-head"><div><p className="eyebrow">DEPTH REVIEW - REPETITION {finding.repetition}</p><h3>Confirm the reference landmarks</h3></div><button type="button" className="quiet" onClick={onClose}>Close</button></div>
    <p>On the detected bottom frame, click <b>1. hip-crease apex</b>, then <b>2. top of patella</b>. Depth meets standard when the selected hip crease is below the top of the patella. A level or higher hip crease does not meet standard.</p>
    <video ref={videoRef} className="review-source" muted playsInline crossOrigin="use-credentials" preload="auto" src={`${API}/videos/${video.id}/media/original`} onLoadedMetadata={event => { setFrameReady(false); event.currentTarget.currentTime = finding.timestamp_seconds; }} onSeeked={() => { drawFrame(); setFrameReady(true); }} onError={() => setError('Could not load the original video frame for review.')} />
    <canvas ref={canvasRef} className="review-canvas" onClick={pickPoint} aria-label="Depth landmark review frame" />
    <div className="review-actions"><span>{!frameReady ? 'Loading the detected bottom frame…' : points.length === 0 ? 'Click the hip-crease apex.' : points.length === 1 ? 'Now click the top of the patella.' : 'Both points selected.'}</span>{points.length === 2 && <button type="button" disabled={saving} onClick={save}>{saving ? 'Saving...' : 'Save depth verdict'}</button>}</div>
    {error && <p className="error">{error}</p>}
  </section>;
}

function Findings({ video, onUpdated }: { video: Video; onUpdated: () => Promise<void> }) {
  const findings = video.report?.findings || [];
  const summary = video.report?.summary;
  const repetitions = Array.from(new Set(findings.map(finding => finding.repetition)));
  const [selected, setSelected] = useState<number | null>(repetitions[0] ?? null);
  const [reviewFinding, setReviewFinding] = useState<Finding | null>(null);
  const active = selected && repetitions.includes(selected) ? selected : repetitions[0];
  const selectedFindings = findings.filter(finding => finding.repetition === active);

  return <section className="findings">
    <div>
      <p className="eyebrow">RESULTS</p>
      <h2>{summary?.repetitions_detected} repetitions detected</h2>
      <p className="muted">{summary?.notice}</p>
    </div>
    {repetitions.length > 0 && <>
      <div className="rep-tabs" role="tablist" aria-label="Select repetition">
        {repetitions.map(rep => <button className={rep === active ? 'rep-tab active' : 'rep-tab'} key={rep} onClick={() => setSelected(rep)}>Repetition {rep}</button>)}
      </div>
      <article>
        <h3>Repetition {active} details</h3>
        {selectedFindings.map(finding => <div className="finding" key={finding.criterion}>
          <span className={'badge ' + finding.status}>{statusLabel(finding.status)}</span>
          <div>
            <b>{finding.title}</b>
            <small>Timestamp: {finding.timestamp_seconds}s - confidence {Math.round(finding.confidence * 100)}%</small>
            {backAngleLabel(finding) && <p className="measurement">{backAngleLabel(finding)}</p>}
            <p>{finding.explanation}</p>
            <p className="feedback">{finding.feedback}</p>
            {finding.criterion === 'depth' && <button type="button" className="secondary depth-button" onClick={() => setReviewFinding(finding)}>Verify depth landmarks</button>}
          </div>
        </div>)}
      </article>
    </>}
    {reviewFinding && <DepthReview video={video} finding={reviewFinding} onSaved={onUpdated} onClose={() => setReviewFinding(null)} />}
  </section>;
}

function CoachChat({ videos }: { videos: Video[] }) {
  const completedVideos = videos.filter(video => video.status === 'complete' && video.report);
  const [open, setOpen] = useState(false);
  const [videoId, setVideoId] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const transcript = useRef<HTMLDivElement>(null);
  const activeVideo = completedVideos.find(video => video.id === videoId);

  useEffect(() => {
    setVideoId(current => completedVideos.some(video => video.id === current) ? current : completedVideos[0]?.id ?? '');
  }, [videos]);

  useEffect(() => {
    if (!activeVideo) {
      setMessages([]);
      return;
    }
    setMessages([{
      id: Date.now(),
      role: 'assistant',
      content: `I have ${activeVideo.original_name} in context. Ask about a repetition, depth, hip drive, or bar position.`,
    }]);
    setError('');
  }, [activeVideo?.id]);

  useEffect(() => {
    if (open) transcript.current?.scrollTo({ top: transcript.current.scrollHeight });
  }, [messages, open]);

  async function ask(question: string) {
    if (!activeVideo || !question.trim() || sending) return;
    const message = question.trim();
    setDraft('');
    setError('');
    setMessages(current => [...current, { id: Date.now(), role: 'user', content: message }]);
    setSending(true);
    try {
      const response = await request(`/videos/${activeVideo.id}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message }),
      }) as ChatResponse;
      setMessages(current => [...current, {
        id: Date.now() + 1,
        role: 'assistant',
        content: response.answer,
        citations: response.citations,
      }]);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setSending(false);
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void ask(draft);
  }

  return <aside className="coach-widget" aria-label="Squat coach">
    {open && <section className="coach-drawer" role="dialog" aria-label="Ask squat coach">
      <header className="coach-head">
        <div className="coach-title"><span className="coach-avatar" aria-hidden="true">✦</span><div><b>Squat Coach</b><small>Report-grounded answers</small></div></div>
        <button type="button" className="coach-close" onClick={() => setOpen(false)} aria-label="Close squat coach">×</button>
      </header>
      <div className="coach-context">
        <label htmlFor="coach-video">Video in context</label>
        <select id="coach-video" value={videoId} onChange={event => setVideoId(event.target.value)} disabled={!completedVideos.length}>
          {!completedVideos.length && <option>No completed videos</option>}
          {completedVideos.map(video => <option value={video.id} key={video.id}>{video.original_name}</option>)}
        </select>
      </div>
      {activeVideo ? <>
        <div className="coach-prompts" aria-label="Suggested questions">
          {['How was my depth?', 'What should I improve?', 'Explain hip drive'].map(prompt => <button type="button" key={prompt} disabled={sending} onClick={() => void ask(prompt)}>{prompt}</button>)}
        </div>
        <div className="coach-transcript" ref={transcript} aria-live="polite">
          {messages.map(message => <div className={'coach-message ' + message.role} key={message.id}>
            <p>{message.content}</p>
            {message.citations && message.citations.length > 0 && <small className="coach-citations">
              {message.citations.map((citation, index) => <span key={`${citation.repetition}-${citation.timestamp_seconds}-${index}`}>Rep {citation.repetition} · {citation.timestamp_seconds}s</span>)}
            </small>}
          </div>)}
          {sending && <div className="coach-message assistant"><p>Reviewing the recorded findings...</p></div>}
        </div>
        <form className="coach-composer" onSubmit={submit}>
          <input value={draft} onChange={event => setDraft(event.target.value)} maxLength={1000} placeholder="Ask about this video" aria-label="Ask squat coach" disabled={sending} />
          <button type="submit" disabled={sending || !draft.trim()} aria-label="Send question">↑</button>
        </form>
      </> : <div className="coach-empty"><span className="coach-avatar" aria-hidden="true">✦</span><p>Finish an analysis to ask about your squat report.</p></div>}
      {error && <p className="coach-error">{error}</p>}
    </section>}
    <button type="button" className="coach-launcher" onClick={() => setOpen(current => !current)} aria-label={open ? 'Close squat coach' : 'Open squat coach'} aria-expanded={open}>
      <span aria-hidden="true">✦</span><i />
    </button>
  </aside>;
}

function Dashboard({ user, onLogout }: { user: User; onLogout: () => void }) {
  const [videos, setVideos] = useState<Video[]>([]);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const input = useRef<HTMLInputElement>(null);

  async function refresh() {
    try {
      setVideos(await request('/videos'));
    } catch (reason) {
      setMessage((reason as Error).message);
    }
  }

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => { void refresh(); }, 3000);
    return () => clearInterval(timer);
  }, []);

  async function upload(event: FormEvent) {
    event.preventDefault();
    const file = input.current?.files?.[0];
    if (!file) return;
    setBusy(true);
    setMessage('');
    setUploadProgress(0);
    try {
      const video = await uploadVideo(file, setUploadProgress);
      await request(`/videos/${video.id}/analysis`, { method: 'POST' });
      await refresh();
    } catch (reason) {
      setMessage((reason as Error).message);
    } finally {
      setBusy(false);
      setUploadProgress(null);
    }
  }

  async function analyze(id: string) {
    setBusy(true);
    setMessage('');
    try {
      await request(`/videos/${id}/analysis`, { method: 'POST' });
      await refresh();
    } catch (reason) {
      setMessage((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function remove(id: string) {
    if (!confirm('Delete this video, annotated copy, and report?')) return;
    try {
      setMessage('');
      await request(`/videos/${id}`, { method: 'DELETE' });
      await refresh();
    } catch (reason) {
      setMessage((reason as Error).message);
    }
  }

  async function logout() {
    try {
      await request('/auth/logout', { method: 'POST' });
      onLogout();
    } catch (reason) {
      setMessage((reason as Error).message);
    }
  }

  return <>
    <header><a className="brand">SQUAT EVIDENCE</a><span>{user.email}</span><button className="quiet" onClick={logout}>Sign out</button></header>
    <main className="app">
      <section className="hero">
        <p className="eyebrow">UPLOAD - ANALYZE - REVIEW</p>
        <h1>Make every observation traceable.</h1>
        <p>MP4 or MOV, maximum 60 seconds / 1080p. Upload a stable side view with the full body, feet, and bar visible.</p>
        <form className="upload" onSubmit={upload}>
          <input ref={input} type="file" accept="video/mp4,video/quicktime,.mp4,.mov" required />
          <button disabled={busy}>{uploadProgress === null ? 'Upload and analyze' : uploadProgress < 100 ? `Uploading ${uploadProgress}%` : 'Starting analysis...'}</button>
        </form>
        {uploadProgress !== null && <div className="upload-progress" aria-label={`Upload ${uploadProgress}% complete`}><i style={{ width: `${uploadProgress}%` }} /></div>}
        {message && <p className="error">{message}</p>}
      </section>
      <section>
        <div className="section-title"><h2>Your analyses</h2><span>{videos.length} total</span></div>
        {videos.length === 0
          ? <div className="empty">No videos yet. Your media stays private to this account until you delete it.</div>
          : videos.map(video => <article className="video" key={video.id}>
            <div className="video-head">
              <div><h2>{video.original_name}</h2><Status video={video} /></div>
              <div className="video-actions">
                {!['queued', 'processing'].includes(video.status) && <button className="secondary" disabled={busy} onClick={() => analyze(video.id)}>{video.status === 'complete' ? 'Re-analyze' : 'Analyze'}</button>}
                <button className="danger" disabled={busy} onClick={() => remove(video.id)}>Delete</button>
              </div>
            </div>
            {video.status === 'complete' && <>
              <div className="players">
                <figure><figcaption>Annotated movement</figcaption><video controls preload="metadata" src={`${API}/videos/${video.id}/media/annotated`} /></figure>
                <figure><figcaption>Original upload</figcaption><video controls preload="metadata" src={`${API}/videos/${video.id}/media/original`} /></figure>
              </div>
              <Findings video={video} onUpdated={refresh} />
            </>}
          </article>)}
      </section>
    </main>
    <CoachChat videos={videos} />
  </>;
}

function App() {
  const [user, setUser] = useState<User | null>(null);
  useEffect(() => { void request('/auth/me').then(setUser).catch(() => {}); }, []);
  return user ? <Dashboard user={user} onLogout={() => setUser(null)} /> : <Auth onUser={setUser} />;
}

createRoot(document.getElementById('root')!).render(<App />);
