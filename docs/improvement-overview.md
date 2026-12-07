# Plano de evolução do chatbot RAG

## 1. Qualidade de código e CI

- [ ] Documentar as convenções do projeto e as instruções para Codex e Antigravity. Configurar lint e formatação para as regras que podem ser verificadas automaticamente.
- [ ] Executar lint, verificação de formatação, testes unitários e testes de integração em cada pull request no GitHub Actions. Usar um PostgreSQL descartável com pgvector e aplicar as migrações antes da suíte de integração.
- [ ] Registrar a cobertura inicial e usar as lacunas para orientar os próximos testes. Adiar a definição de um percentual mínimo até haver dados para justificá-lo.
- [ ] Priorizar testes de retomada de ingestão após interrupção e de replay de turnos com a mesma chave de idempotência. Separar os casos de autorização que verificam o isolamento entre alunos no mesmo curso dos que verificam o isolamento entre cursos para o mesmo aluno.

## 2. Observabilidade e qualidade do RAG

- [ ] Evoluir a medição de latência por rota e o registro de tokens por turno. Acompanhar o p95 por etapa de ingestão e chat, os erros por provedor, o custo estimado a partir do uso por modelo e a proporção de turnos que retornam `no_context`.
- [ ] Registrar ID da requisição, modelo, duração, tokens e status em logs estruturados. Omitir perguntas e respostas brutas dos logs por padrão.
- [ ] Usar exemplos autorizados na avaliação do RAG. Medir se a recuperação encontra os documentos esperados, se as citações sustentam a resposta e se o chatbot se abstém quando o acervo não cobre a pergunta.
- [ ] Se a equipe quiser medir impacto no aluno, definir um evento de produto na plataforma, como a abertura do material indicado pelo chatbot. Acompanhar esse evento separadamente das métricas de uso e custo da IA.

## 3. Evolução da arquitetura

- [ ] Separar autenticação e rotas de `app/main.py`, preservando o contrato HTTP, as permissões e o comportamento das rotas existentes.
- [ ] Manter a arquitetura hexagonal como opção. Extrair interfaces quando uma necessidade concreta justificar a separação, como integrar um segundo provedor ou mover a ingestão para um worker.
