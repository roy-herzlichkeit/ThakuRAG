export interface ChatRequest {
  query: string;
  top_k?: number;
  temperature?: number;
}

export interface SourceReference {
  book: string;
  section: string;
}

export interface Usage {
  total_tokens?: number;
  prompt_tokens?: number;
  completion_tokens?: number;
}

export interface ChatResponse {
  answer: string;
  sources: SourceReference[];
  model?: string;
  usage?: Usage;
}

export interface HealthResponse {
  status: string;
}
