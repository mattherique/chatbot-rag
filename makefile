SHELL := /bin/bash
PYTHON ?= python3.13
VENV := .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
UVICORN := $(VENV)/bin/uvicorn

# Carrega variáveis do .env via shell (preserva caracteres especiais como $ e # em URLs de banco)
LOAD_ENV = set -a; [ -f .env ] && source .env; set +a

.DEFAULT_GOAL := help

.PHONY: help setup setup-dev migrate migrate-002 run docker-build docker-run test check-models evaluate load clean

help: ## Lista os comandos disponíveis
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: ## Cria o ambiente virtual (.venv) e instala as dependências
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

setup-dev: setup ## Instala dependências de produção e pytest para desenvolvimento
	$(PIP) install pytest

migrate: ## Aplica migrations 001 e 002 em um banco novo (requer MIGRATION_DATABASE_URL)
	@$(LOAD_ENV); \
	if [ -z "$$MIGRATION_DATABASE_URL" ]; then \
		echo "Erro: MIGRATION_DATABASE_URL não definida no ambiente ou no .env"; \
		exit 1; \
	fi; \
	psql "$$MIGRATION_DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/001.sql && \
	psql "$$MIGRATION_DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/002_embedding_model.sql

migrate-002: ## Aplica apenas a migration 002 em bancos existentes (requer MIGRATION_DATABASE_URL)
	@$(LOAD_ENV); \
	if [ -z "$$MIGRATION_DATABASE_URL" ]; then \
		echo "Erro: MIGRATION_DATABASE_URL não definida no ambiente ou no .env"; \
		exit 1; \
	fi; \
	psql "$$MIGRATION_DATABASE_URL" -v ON_ERROR_STOP=1 -f migrations/002_embedding_model.sql

run: ## Sobe a API localmente na porta 8000
	@$(LOAD_ENV); \
	$(UVICORN) app.main:app --port 8000

docker-build: ## Constrói a imagem Docker local
	docker build -t chatbot-rag:local .

docker-run: ## Executa o container local usando o arquivo .env
	docker run --rm --env-file .env -p 127.0.0.1:8000:8000 chatbot-rag:local

test: ## Executa a suíte pytest no banco descartável (requer RAG_TEST_DATABASE_URL)
	@$(LOAD_ENV); \
	if [ -z "$$RAG_TEST_DATABASE_URL" ]; then \
		echo "Erro: defina RAG_TEST_DATABASE_URL apontando para um banco descartável migrado"; \
		exit 1; \
	fi; \
	$(PY) -m pytest -q

check-models: ## Compara contagem prévia e tokens reais na API do Gemini
	@$(LOAD_ENV); \
	$(PY) -m tools.check_models

evaluate: ## Roda avaliação com modelos reais (ex: make evaluate FILE=material-rotulado.jsonl)
	@$(LOAD_ENV); \
	$(PY) -m tools.evaluate $${FILE:-material-rotulado.jsonl} --api $${API_URL:-http://127.0.0.1:8000}

load: ## Testa carga/convivência (ex: make load PDF=guia.pdf Q="Onde vejo minhas aulas?")
	@$(LOAD_ENV); \
	$(PY) -m tools.load $${API_URL:-http://127.0.0.1:8000} "$${PDF:-guia.pdf}" "$${Q:-Onde vejo minhas aulas?}"

clean: ## Remove o ambiente virtual local
	rm -rf $(VENV)