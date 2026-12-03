BEGIN;
ALTER TABLE rag.document_versions ADD COLUMN embedding_model text NOT NULL DEFAULT 'text-embedding-3-small';
COMMIT;
