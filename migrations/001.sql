BEGIN;
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;
CREATE SCHEMA IF NOT EXISTS rag;
SET LOCAL search_path = pg_catalog, rag, extensions, public;

CREATE TABLE rag.documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    scope text NOT NULL,
    source_key text NOT NULL,
    title text NOT NULL,
    active_version uuid,
    UNIQUE (scope, source_key)
);

CREATE TABLE rag.document_versions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES rag.documents,
    revision bigint GENERATED ALWAYS AS IDENTITY,
    title text NOT NULL,
    sha text NOT NULL,
    fingerprint text NOT NULL,
    total integer NOT NULL CHECK (total > 0),
    status text NOT NULL CHECK (status IN ('processing','failed','ready','superseded')),
    lease uuid,
    expires_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((status = 'processing') = (lease IS NOT NULL)),
    CHECK ((lease IS NULL) = (expires_at IS NULL)),
    UNIQUE (document_id, sha, fingerprint),
    UNIQUE (document_id, id)
);
CREATE UNIQUE INDEX one_processing_version ON rag.document_versions(document_id) WHERE status = 'processing';
ALTER TABLE rag.documents ADD FOREIGN KEY (id, active_version) REFERENCES rag.document_versions(document_id, id);

CREATE TABLE rag.chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    version_id uuid NOT NULL REFERENCES rag.document_versions,
    ordinal integer NOT NULL CHECK (ordinal >= 0),
    text text NOT NULL CHECK (length(text) > 0),
    page text,
    tokens integer NOT NULL CHECK (tokens > 0),
    destination_id text,
    embedding vector(1536) NOT NULL,
    UNIQUE (version_id, ordinal)
);

CREATE TABLE rag.chat_sessions (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    owner text NOT NULL,
    scope text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE rag.chat_turns (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id uuid NOT NULL REFERENCES rag.chat_sessions,
    seq bigint GENERATED ALWAYS AS IDENTITY,
    request_id text NOT NULL,
    question text NOT NULL,
    result jsonb,
    usage jsonb,
    status text NOT NULL CHECK (status IN ('processing','failed','done')),
    lease uuid,
    expires_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    CHECK ((status = 'processing') = (lease IS NOT NULL)),
    CHECK ((lease IS NULL) = (expires_at IS NULL)),
    CHECK ((status = 'done') = (result IS NOT NULL)),
    UNIQUE (session_id, request_id),
    UNIQUE (session_id, seq)
);
CREATE UNIQUE INDEX one_processing_turn ON rag.chat_turns(session_id) WHERE status = 'processing';
REVOKE ALL ON SCHEMA rag FROM PUBLIC;
COMMIT;
