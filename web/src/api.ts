export interface AskRequest {
  question: string;
  retriever?: string | null;
  direct_top_k?: number;
  broad_top_k?: number;
  show_context?: boolean;
}

export interface Chunk {
  chunk_id: number;
  doc_id: number;
  title: string;
  source: string;
  url: string;
  text: string;
}

export interface AskResponse {
  answer: string;
  retriever: string;
  elapsed_ms: number;
  context?: string | null;
  chunks?: Chunk[] | null;
}

export interface HealthResponse {
  status: string;
  profile: string | null;
  default_retriever: string;
  backend: string | null;
}

export async function askQuestion(req: AskRequest): Promise<AskResponse> {
  const res = await fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    let detail = await res.text();
    try {
      const parsed = JSON.parse(detail);
      detail = parsed.detail ?? detail;
    } catch {
      // keep raw
    }
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return res.json();
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}