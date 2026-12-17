-- 판례 요지(평가 정답·참고용)와 판결문 청크.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS docs (
  doc_id  int PRIMARY KEY,
  split   text NOT NULL,
  summary text NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
  id     bigserial PRIMARY KEY,
  doc_id int NOT NULL REFERENCES docs(doc_id),
  seq    int NOT NULL,
  text   text NOT NULL,
  grams  tsvector NOT NULL,
  emb    vector(384) NOT NULL,
  UNIQUE (doc_id, seq)
);
