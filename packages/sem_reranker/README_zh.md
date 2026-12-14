# SearXNG Semantic Reranker

[English](README.md) | **中文**

[![PyPI](https://img.shields.io/pypi/v/searxng-sem-reranker?color=green)](https://pypi.org/project/searxng-sem-reranker/)
[![TestPyPI](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fsearxng-sem-reranker%2Fjson&query=%24.info.version&label=TestPyPI&color=blue&logo=pypi&logoColor=white)](https://test.pypi.org/project/searxng-sem-reranker/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python](https://img.shields.io/badge/Python-≥3.10-blue.svg)](https://www.python.org/)
[![SearXNG](https://img.shields.io/badge/SearXNG-plugin-orange.svg)](https://github.com/searxng/searxng)
[![Docker](https://img.shields.io/docker/pulls/oaklight/searxng?label=Docker%20pulls)](https://hub.docker.com/r/oaklight/searxng)

> Wire formats via **[llm-rosetta](https://github.com/Oaklight/llm-rosetta)** — 统一的 embeddings / rerank / decisions 适配器。见 [`_rosetta/` 说明](src/searxng_sem_reranker/_rosetta/README.md)。

SearXNG 外部插件。它用远程向量模型、远程交叉编码器，或两者同时，对搜索结果重排序。模型托管与 SearXNG 进程分离：插件只需要 API 地址、密钥和模型名。

- **三个独立阶段** — 向量、重排序与决策（SystemOne / OpenAI Decisions）；默认都关闭。
- **三类模型家族（via llm-rosetta）** — 向量（`openai`/`cohere`/`jina`/`voyage`）、重排序（`jina`/`cohere`/`voyage`）与决策（`systemone`/`openai_decisions`）。所有 payload 形状均移植自 [llm-rosetta](https://github.com/Oaklight/llm-rosetta)，收录于 `src/searxng_sem_reranker/_rosetta/`，同步说明见其 [README](src/searxng_sem_reranker/_rosetta/README.md)。
- **无运行时依赖** — HTTP、缓存、重试、余弦相似度和 RRF 来自复制到本地的 [zerodep](https://github.com/Oaklight/zerodep) 模块；wire 格式来自 [llm-rosetta](https://github.com/Oaklight/llm-rosetta)。
- **安全回退** — 非法或空的 stage 配置会被跳过；提供方报错时保留原来的排序。
- **可单独使用，也可与 `bm25_reranker` 协同** — 由一个协调者融合引擎顺序、BM25 和向量分数。

## 安装

```bash
pip install searxng-sem-reranker
```

注册插件，并至少启用一个阶段：

```yaml
plugins:
  searxng_sem_reranker.SXNGPlugin:
    active: true

sem_reranker:
  rerank:
    enabled: true
    format: jina
    url: http://localhost:8000/v1/rerank
    model: BAAI/bge-reranker-v2-m3
    api_key_env: ""                # 本地服务使用 --api-key 时再设置
    top_k: 10
    timeout_ms: 3000
```

`plugins:` 只接受 `active`。其他选项写在顶层 `sem_reranker:` 块中。用户写出的 `plugins:` 块会替换 SearXNG 的默认插件列表，因此必须列出所有需要的插件。

## 配置

三个阶段——向量、重排序与决策——均为可选，默认都关闭。可按需启用任意组合。

```yaml
sem_reranker:
  embedding:
    enabled: false                 # 可选；设为 true 启用此阶段
    format: openai                 # openai | cohere | jina | voyage
    url: http://localhost:8000/v1/embeddings
    model: BAAI/bge-m3             # 或 Qwen/Qwen3-Embedding-0.6B（32k）
    api_key_env: ""                # 本地服务使用 --api-key 时再设置
    api_key: ""
    weight: 1.0
    max_chars: 4000
    max_tokens: 0                  # 0 表示不限制；建议 512
    query_prefix: ""               # 例如 "query: "
    document_prefix: ""            # 例如 "passage: "
    timeout_ms: 3000

  rerank:
    enabled: false                 # 可选；设为 true 启用此阶段
    format: jina                   # jina | cohere | voyage
    url: http://localhost:8000/v1/rerank
    model: BAAI/bge-reranker-v2-m3 # 或 Qwen/Qwen3-Reranker-0.6B（32k）
    api_key_env: ""                # 本地服务使用 --api-key 时再设置
    api_key: ""
    top_k: 10
    weight: 1.0
    max_chars: 4000
    timeout_ms: 3000

  decisions:
    enabled: false
    format: systemone              # systemone | openai_decisions
    url: https://api.typesafe.ai/v1/systemone  # or https://api.openai.com/v1/decisions (via Rosetta: https://rosetta.service.oaklight.top/v1/...)
    model: drex-v2.0  # jev-preview (SystemOne) / gpt-6-luna (OpenAI Decisions)
    api_key_env: ""
    api_key: ""
    mode: per_result               # per_result | multi_choice
    top_k: 10
    score_question: relevance
    questions:
      relevance:
        type: assertion
        instructions: "Is this document relevant to the query?"
        criteria:
          - label: false
            description: "not relevant"
          - label: true
            description: "relevant"
    weight: 1.0
    max_chars: 4000
    timeout_ms: 5000

  fusion:
    rrf_k: 20
    engine_weight: 1.0
    bm25_weight: 1.0
    neural_weight: 1.0

  cache:
    ttl: 300
    max_entries: 512
```

`query_prefix` 和 `document_prefix` 只作用于 embedding 阶段。模型需要指令前缀时设置它们。`max_tokens` 用按字符脚本估算的预算限制 embedding 输入；`0` 表示不限制，只使用 `max_chars`。

密钥先从 `api_key_env` 读取，再回退到 `api_key`。密钥不会写入日志。也可以直接设置密钥：把 `api_key_env` 留空，把密钥写进 `api_key`：

```yaml
  rerank:
    api_key_env: ""
    api_key: "your-key"
```

如果 `settings.yml` 会被多人读取，优先使用环境变量，因为任何能读文件的人都能读到明文密钥。

没有提供方预设：每个阶段字段都必须显式写出。

### 失败兜底

以下情况跳过 stage：`enabled` 为 false；`format`、`url` 或 `model` 缺失或非法；`api_key_env` 指向未设置的变量。返回 400、401、403、404、405、422，或返回体格式错误时，该 stage 停用 5 分钟。修改 URL、模型或密钥会重置停用状态。超时、429 和 5xx 视为临时故障，下一次请求会重试。没有可用 stage 时，`score_neural` 只返回 `None`，协调者保留 BM25 或引擎顺序。

示例使用 `localhost:8000` 上的 vLLM 服务。llama.cpp 的服务在 `localhost:8080` 提供相同路径；embedding 用 `--embeddings` 启动，rerank 用 `--reranking` 启动。

`embedding` 与 `rerank` 相互独立。两者可以使用不同的 `format`、`url`、`model`、`api_key_env` 和 `api_key`。`url` 是完整端点。

例如，embedding 与 rerank 可以来自不同主机，并使用不同密钥：

```yaml
sem_reranker:
  embedding:
    enabled: true
    format: openai
    url: https://embed-gateway.example/v1/embeddings
    model: BAAI/bge-m3
    api_key_env: EMBED_API_KEY

  rerank:
    enabled: true
    format: jina
    url: https://rerank-gateway.example/v1/rerank
    model: BAAI/bge-reranker-v2-m3
    api_key_env: RERANK_API_KEY
```

### 示例模型

下列模型可由 vLLM、llama.cpp 或托管服务提供。配置的端点支持的任何模型都可以使用。

| 阶段 | 模型 | 上下文 |
| --- | --- | --- |
| embedding | `BAAI/bge-m3` | 8k |
| embedding | `Qwen/Qwen3-Embedding-0.6B` | 32k |
| rerank | `BAAI/bge-reranker-v2-m3` | 8k |
| rerank | `Qwen/Qwen3-Reranker-0.6B` | 32k |
| decisions | drex-v2.0 (SystemOne, TypeSafe) | Jev family |
| decisions | jev-preview (SystemOne) | Jev |
| decisions | gpt-6-luna (OpenAI Decisions) | api.openai.com/v1/decisions |

插件不假设向量维度，也不假设模型专用分词器。`max_chars` 在请求前截断过长的查询或文档；正常的 SearXNG 摘要远低于 8k 限制。

### 提供方格式

| 格式 | 阶段 | 请求 | 响应 |
| --- | --- | --- | --- |
| openai | embed | `model`、`input`、`encoding_format` | `data[].embedding` |
| cohere | embed | `model`、`texts`、`input_type`、`embedding_types` | `embeddings.float[]` |
| jina | embed | `model`、`input`、`task` | `data[].embedding` |
| voyage | embed | `model`、`input`、`input_type` | `data[].embedding` |
| google_generate | embed | `model`、`content.parts[].text` | `embeddings[].values` |
| minimax | embed | `model`、`texts`、`type` | `vectors[]` |
| jina | rerank | `model`、`query`、`documents`、`top_n` | `results[].{index,relevance_score}` |
| cohere | rerank | `model`、`query`、`documents`、`top_n` | `results[].{index,relevance_score}` |
| voyage | rerank | `model`、`query`、`documents`、`top_k` | `data[].{index,relevance_score}` |
| systemone | decisions | `model`、`state`、`questions` | `answers[].{noul,probabilities}` |
| openai_decisions | decisions | `model`、`input`、`questions` | `answers[].{predicate,choices}` |

同一个 `format` 可用于使用相同格式的自建网关——包括 [llm-rosetta 网关](https://github.com/Oaklight/llm-rosetta)本身。把 `url` 指向网关端点。

真实上游端点：

| 格式 | 上游 | 示例模型 | 端点 |
| --- | --- | --- | --- |
| `systemone` | Typesafe / Nace.ai | `drex-v2.0` / `jev-preview` | `POST https://api.typesafe.ai/v1/systemone` |
| `openai_decisions` | OpenAI | `gpt-6-luna` | `POST https://api.openai.com/v1/decisions` |
经由 Rosetta 网关：`https://rosetta.service.oaklight.top/v1/systemone` 或 `/v1/decisions`，模型相同。

直接上游端点：`https://api.typesafe.ai/v1/systemone`（SystemOne：`drex-v2.0`、`jev-preview`）与 `https://api.openai.com/v1/decisions`（OpenAI Decisions：`gpt-6-luna`）。经由 Rosetta 网关：`https://rosetta.service.oaklight.top/v1/systemone` 或 `/v1/decisions`。

All 9 formats are ported from llm-rosetta (embeddings: openai/cohere/jina/voyage, rerank: jina/cohere/voyage, decisions: systemone/openai_decisions) — see _rosetta/README.md.

### Wire-format 来源（`_rosetta`）

所有 wire 格式收录于 `src/searxng_sem_reranker/_rosetta/`，每个文件头部注明其在 [llm-rosetta](https://github.com/Oaklight/llm-rosetta) 中的上游来源：

| 文件 | 上游 | 家族 |
| --- | --- | --- |
| `embeddings.py` | `llm_rosetta/adapters/embeddings.py` | embeddings |
| `rerank.py` | `llm_rosetta/adapters/rerank.py` | rerank |
| `decisions.py` | `llm_rosetta/adapters/decisions.py` | decisions |

每个文件头部记录上游 commit 与同步日期。更新时，从 llm-rosetta 重新移植对应 adapter，并更新 [`_rosetta/README.md`](src/searxng_sem_reranker/_rosetta/README.md) 中的来源说明。

## 与 `bm25_reranker` 协同

SearXNG 插件顺序不稳定，所以只能有一个插件改写 `positions`。显式设置协调者：

```yaml
rerankers:
  coordinator: sem_reranker
```

协调者计算所有已启用的信号，并只改写一次位置。另一个插件直接返回。如果指定的协调者未启用，当前运行的插件接管。如果另一个包未安装，协调者只使用自己的信号。

当 BM25 作为协调者时，`rerankers.escalate` 决定是否调用本插件。指标见 BM25 的 README：覆盖率、分差和有分数结果数。

## 延迟

在本机对 SiliconFlow 实测，连接已预热：

| 调用 | 文档数 | 时间 |
| --- | --- | --- |
| rerank | 10 | 约 0.83–1.09 秒 |
| rerank | 30 | 约 1.1 秒 |
| embedding | 10 | 约 2.07–2.20 秒 |
| embedding | 30 | 约 2.6 秒 |

建议默认只开 rerank。embedding 阶段按需开启。

## 开发

```bash
make install-dev
make test
make stress
```

在仓库根目录运行 `pytest`，共享的 `conftest.py` 才能加载。设置 `SILICONFLOW_API_KEY` 后可运行实时测试；未设置时自动跳过。大输入和失败路径测试用 `make stress` 运行。

## 许可证

[AGPL-3.0](LICENSE)。
