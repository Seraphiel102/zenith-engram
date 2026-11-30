CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS engram_library (
  id text PRIMARY KEY,
  problem text NOT NULL,
  solution text NOT NULL,
  reasoning text DEFAULT '',
  language text DEFAULT 'text',
  source text NOT NULL,
  category text DEFAULT 'general',
  tags jsonb NOT NULL DEFAULT '[]'::jsonb,
  imports jsonb NOT NULL DEFAULT '[]'::jsonb,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  content_hash text UNIQUE NOT NULL,
  embedding vector(768),
  search_tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(problem, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(source, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(reasoning, '')), 'B') ||
    setweight(to_tsvector('english', left(coalesce(solution, ''), 4000)), 'C')
  ) STORED,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_engram_tsv ON engram_library USING GIN (search_tsv);
CREATE INDEX IF NOT EXISTS idx_engram_problem_trgm ON engram_library USING GIN (problem gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_engram_source_trgm ON engram_library USING GIN (source gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_engram_lang_cat ON engram_library (lower(language), lower(category));

CREATE OR REPLACE FUNCTION engram_library_search(
  query_text text,
  query_embedding vector(768) DEFAULT NULL,
  lang_filter text DEFAULT NULL,
  cat_filter text DEFAULT NULL,
  match_count int DEFAULT 8
)
RETURNS TABLE (
  id text,
  problem text,
  solution text,
  reasoning text,
  language text,
  source text,
  category text,
  rrf_score double precision,
  trgm_sim real,
  fts_rank real,
  vec_sim double precision
)
LANGUAGE sql STABLE
AS $$
WITH
base AS (
  SELECT l.id, l.problem, l.solution, l.reasoning, l.language, l.source, l.category, l.search_tsv, l.embedding
  FROM engram_library l
  WHERE (lang_filter IS NULL OR lower(l.language) = lower(lang_filter))
    AND (cat_filter IS NULL OR lower(l.category) = lower(cat_filter))
),
trgm AS (
  SELECT b.id,
         GREATEST(similarity(coalesce(b.problem,''), query_text), similarity(coalesce(b.source,''), query_text)) AS sim,
         row_number() OVER (ORDER BY
           (CASE WHEN b.problem ILIKE '%' || query_text || '%' OR b.source ILIKE '%' || query_text || '%' THEN 1 ELSE 0 END) DESC,
           GREATEST(similarity(coalesce(b.problem,''), query_text), similarity(coalesce(b.source,''), query_text)) DESC
         ) AS rn
  FROM base b
  WHERE b.problem % query_text
     OR b.source % query_text
     OR b.problem ILIKE '%' || query_text || '%'
     OR b.source ILIKE '%' || query_text || '%'
  LIMIT 40
),
fts AS (
  SELECT b.id,
         ts_rank_cd(b.search_tsv, websearch_to_tsquery('english', query_text)) AS rank_score,
         row_number() OVER (ORDER BY ts_rank_cd(b.search_tsv, websearch_to_tsquery('english', query_text)) DESC) AS rn
  FROM base b
  WHERE b.search_tsv @@ websearch_to_tsquery('english', query_text)
  LIMIT 40
),
vec AS (
  SELECT b.id,
         (1.0 - (b.embedding <=> query_embedding)) AS sim,
         row_number() OVER (ORDER BY b.embedding <=> query_embedding ASC) AS rn
  FROM base b
  WHERE query_embedding IS NOT NULL AND b.embedding IS NOT NULL
  LIMIT 40
),
fused AS (
  SELECT
    coalesce(t.id, f.id, v.id) AS id,
    (coalesce(1.5 / (60.0 + t.rn), 0.0) +
     coalesce(1.0 / (60.0 + f.rn), 0.0) +
     coalesce(1.2 / (60.0 + v.rn), 0.0)) AS rrf_score,
    coalesce(t.sim, 0.0)::real AS trgm_sim,
    coalesce(f.rank_score, 0.0)::real AS fts_rank,
    coalesce(v.sim, 0.0)::double precision AS vec_sim
  FROM trgm t
  FULL OUTER JOIN fts f ON f.id = t.id
  FULL OUTER JOIN vec v ON v.id = coalesce(t.id, f.id)
)
SELECT
  b.id, b.problem, b.solution, b.reasoning, b.language, b.source, b.category,
  fu.rrf_score, fu.trgm_sim, fu.fts_rank, fu.vec_sim
FROM fused fu
JOIN base b ON b.id = fu.id
ORDER BY fu.rrf_score DESC
LIMIT match_count;
$$;
