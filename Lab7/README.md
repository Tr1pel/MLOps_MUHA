# Practical Lab: GraphRAG on `yixuantt/MultiHopRAG`

Реализация и сравнительное исследование **GraphRAG**, классического векторного RAG, BM25 и оптимизированного гибридного GraphRAG на датасете `yixuantt/MultiHopRAG` (609 статей, 2 556 вопросов).

## Структура проекта

- [`REPORT.md`](REPORT.md) — полный отчёт с таблицами, графиками Парето-оптимальности, абляцией гибридного поиска и примерами живого прогона.
- [`run_pipeline.py`](run_pipeline.py) — полный воспроизводимый пайплайн: построение Графа Знаний, кэширование эмбеддингов, калибровка раннего выхода на `null_query`, бенчмарк 11 методов на тесте ($N=2\,045$), генерация графиков.
- [`demo.py`](demo.py) — скрипт для живой защиты (обзор графа, прогон `comparison` / `temporal` / `inference` / `null_query`, интерактивный режим `--interactive`).
- `src/`:
  - [`data_loader.py`](src/data_loader.py) — загрузка `yixuantt/MultiHopRAG` и детерминированный stratified dev/test split (20% / 80%).
  - [`kg_builder.py`](src/kg_builder.py) — построение гетерогенного графа знаний (NER, дедупликация сущностей, IDF/co-occurrence прунинг, `TEMPORAL_NEXT` рёбра, Louvain-сообщества и summaries, экспорт в `GraphML`).
  - [`retrievers.py`](src/retrievers.py) — все 11 конфигураций поиска (Dense `BAAI/bge-small-en-v1.5`, разреженный Okapi BM25, Pure GraphRAG, Hybrid Vec+BM25, Hybrid GraphRAG, Hybrid GraphRAG-Opt с сжатием контекста и ранним выходом).
  - [`evaluator.py`](src/evaluator.py) — расчёт `Recall@5`, `Recall@k`, `MRR`, `Hit@5`, `All-Hit@k`, `FactCov`, `NullAcc`, `AvgTok` и фронта Парето.
  - [`plots.py`](src/plots.py) — построение 4 графиков в `artifacts/plots/`.
- `artifacts/`:
  - [`knowledge_graph.graphml`](artifacts/knowledge_graph.graphml) — граф знаний в формате GraphML (12 013 узлов, 59 279 рёбер).
  - [`knowledge_graph_meta.json`](artifacts/knowledge_graph_meta.json) — статистика графа, дедупликации и Louvain-сообщества.
  - [`results.json`](artifacts/results.json) — полные численные результаты всех 11 методов.
  - `plots/` — `pareto_frontier.png`, `query_type_breakdown.png`, `kg_overview.png`, `token_optimization.png`.

## Быстрый старт

```powershell
pip install -r requirements.txt
python demo.py              # Живая демонстрация для защиты (~25 с с кэшем эмбеддингов)
python demo.py --interactive # Интерактивный ввод любых вопросов
python run_pipeline.py      # Полный пересчёт бенчмарка и графиков (~1 мин с кэшем)
```
