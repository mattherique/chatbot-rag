# Chatbot RAG educacional

Um processo FastAPI por task do ECS atende ingestão administrativa e chat. O serviço usa PostgreSQL com pgvector, embeddings de 1.536 dimensões e o modelo gemini-3.5-flash-lite. A plataforma cliente fornece identidade, escopo do curso e catálogo de destinos.

## Preparar o ambiente

Use Python 3.13. Na raiz deste projeto, crie um ambiente virtual e instale as dependências.

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

Em um banco novo, aplique uma vez a migração com o usuário de migração. O pacote pgvector deve estar disponível no servidor.

    psql "$MIGRATION_DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/001.sql
    psql "$MIGRATION_DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/002_embedding_model.sql

Em bancos existentes com a primeira migração aplicada, execute apenas a segunda. As revisões antigas continuam identificadas pelo modelo original. Reenvie os arquivos com a mesma chave de fonte para gerar vetores Gemini. A busca usa apenas revisões ativas do modelo configurado. Recalibre RAG_MIN_SCORE após trocar o modelo.

Para testes gratuitos, use uma chave de um projeto no Free Tier e confira a cota no Google AI Studio. A ingestão e o chat usam chamadas síncronas da API Standard. Use material autorizado para o tratamento de dados descrito nas condições da faixa gratuita. [Preços e condições](https://ai.google.dev/gemini-api/docs/pricing)

Crie um papel de aplicação com CONNECT no banco, USAGE nos schemas rag e no schema da extensão, SELECT, INSERT e UPDATE nas tabelas de rag e USAGE nas sequences de rag. Restrinja a criação de objetos aos papéis de migração. Mantenha rag privado fora da Data API pública do Supabase. Use conexão direta ou Supavisor em modo sessão. Nas conexões remotas, configure sslmode=verify-full e o certificado raiz compatível com o endpoint.

| Variável | Uso |
|---|---|
| DATABASE_URL | DSN do papel de aplicação. Cada processo pode abrir quatro conexões. |
| GEMINI_API_KEY | Chave da Gemini Developer API, criada no Google AI Studio. |
| GEMINI_EMBEDDING_MODEL | Opcional. Padrão `gemini-embedding-2`. Também aceita `gemini-embedding-001`. |
| RAG_JWT_SECRET | Segredo compartilhado com o emissor da plataforma, com no mínimo 32 bytes aleatórios. |
| RAG_MIN_SCORE | Limiar de similaridade cosseno entre -1 e 1. Calibrar usando o material autorizado. |

Execute localmente com o ambiente configurado. A primeira extração com Python local pode baixar a tabela do tokenizador. A imagem já a inclui.

    .venv/bin/uvicorn app.main:app --port 8000
    docker build -t chatbot-rag:local .
    docker run --rm --env-file .env -p 127.0.0.1:8000:8000 chatbot-rag:local

Para ECS, construir para a arquitetura da task, configurar porta 8000, um processo por container, secrets no ambiente e health check HTTP em /health. Incluir o pico de tasks simultâneas em rolling deployments no dimensionamento do pool. A rede precisa alcançar o endpoint Supabase e a API do Gemini. O limite de tempo do proxy deve acomodar a ingestão. Encaminhar stdout ao coletor de logs do serviço.

## Contrato da plataforma

Toda rota de domínio exige Authorization Bearer com JWT HS256, emissor learning-platform, audiência rag, expiração, sub do usuário e scope do curso. Upload e estado de versão também exigem o booleano rag_admin. Um token representa um único escopo. A plataforma emite o token após verificar matrícula ou permissão administrativa.

- POST /documents recebe os bytes do arquivo como corpo e key, title e filename como parâmetros de consulta. Um destination_id opcional identifica uma rota cadastrada da plataforma. PDF com texto, TXT e Markdown UTF-8 são aceitos. O limite de entrada é 8 MiB. Reenvie o mesmo arquivo e chave para retomar. Respostas 429 indicam upload em curso no processo. Respostas 409 indicam conflito no documento.
- GET /documents/versions/{version_id} consulta o estado da revisão dentro do escopo.
- POST /sessions cria a sessão do aluno.
- POST /sessions/{session_id}/turns recebe {"question":"Onde vejo minhas aulas?"} e o cabeçalho Idempotency-Key. Cada nova pergunta requer uma chave nova. Uma repetição conserva a chave e o corpo. A resposta inclui turn_id, status, answer e sources.
- O cliente apresenta fonte e página. Para abrir um destino, resolve destination_id no catálogo e verifica a permissão atual. A URL pertence à plataforma.

## Verificar

Instale pytest no ambiente de desenvolvimento e execute a suíte. Para os testes com banco, use exclusivamente um banco descartável migrado. Eles inserem dados isolados por escopo. Os modelos são simulados nos testes automatizados.

    .venv/bin/pip install pytest
    RAG_TEST_DATABASE_URL="$TEST_DSN" .venv/bin/python -m pytest -q

Com a credencial da API configurada, execute `.venv/bin/python -m tools.check_models` para comparar a contagem prévia e os tokens retornados numa geração real.

Para uma avaliação opcional com modelos reais, forneça um arquivo JSONL com question e expected_document_id por linha. Use null nos casos sem cobertura. Reserve pelo menos 20 perguntas respondíveis e dez sem cobertura, distintas das usadas para calibrar o limiar. O token RAG_EVAL_TOKEN e a conexão devem apontar ao mesmo corpus e ambiente. O avaliador chama os provedores reais, grava turnos e informa acerto no Top-8 e taxa de abstenção. Revise manualmente as afirmações e citações.

    .venv/bin/python -m tools.evaluate material-rotulado.jsonl --api http://127.0.0.1:8000

Para medir a convivência dos fluxos em ECS, use RAG_TEST_TOKEN com permissão de upload em um escopo de teste. O comando cria documentos e conversas e consome tokens. Escolha uma pergunta coberta e um arquivo no limite homologado. Confira a memória da task, as conexões no Supabase e o p95 durante um rollout.

    .venv/bin/python -m tools.load http://127.0.0.1:8000 guia.pdf "Onde vejo minhas aulas?"

A suíte local usa PostgreSQL com pgvector e substitui apenas os modelos no teste ponta a ponta. As sondas de modelos, qualidade e carga são opcionais e podem consumir tokens.

## Próximas melhorias

O [plano de evolução](docs/improvement-overview.md) reúne as próximas entregas de qualidade de código e CI, observabilidade e qualidade do RAG, e arquitetura.
