# SearXNG Rerankers

[English](README.md) | **中文**

[![PyPI bm25](https://img.shields.io/pypi/v/searxng-bm25-reranker?color=green&label=PyPI%20bm25)](https://pypi.org/project/searxng-bm25-reranker/)</br>
[![TestPyPI bm25](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fsearxng-bm25-reranker%2Fjson&query=%24.info.version&label=TestPyPI%20bm25&color=blue&logo=pypi&logoColor=white)](https://test.pypi.org/project/searxng-bm25-reranker/)</br>
[![PyPI sem](https://img.shields.io/pypi/v/searxng-sem-reranker?color=green&label=PyPI%20sem)](https://pypi.org/project/searxng-sem-reranker/)</br>
[![TestPyPI sem](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fsearxng-sem-reranker%2Fjson&query=%24.info.version&label=TestPyPI%20sem&color=blue&logo=pypi&logoColor=white)](https://test.pypi.org/project/searxng-sem-reranker/)</br>
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](https://www.gnu.org/licenses/agpl-3.0)</br>
[![Python](https://img.shields.io/badge/Python-≥3.10-blue.svg)](https://www.python.org/)</br>
[![Docker](https://img.shields.io/docker/pulls/oaklight/searxng?label=Docker%20pulls)](https://hub.docker.com/r/oaklight/searxng)

两个独立的 SearXNG 重排序插件，放在同一个仓库里。两者可单独安装；同时启用时可协同工作。

| 包 | 发行名 | 插件 id | 信号 |
| --- | --- | --- | --- |
| [`packages/bm25_reranker`](packages/bm25_reranker) | `searxng-bm25-reranker` | `bm25_reranker` | BM25F 文本相关性 |
| [`packages/sem_reranker`](packages/sem_reranker) | `searxng-sem-reranker` | `sem_reranker` | 向量、交叉编码器与决策（SystemOne / OpenAI Decisions） |

sem_reranker 有三个可选阶段：向量（embedding）、重排序（rerank）和决策（SystemOne / OpenAI Decisions）。默认都关闭。

两个包运行时只用标准库。第三方代码经 [zerodep](https://github.com/Oaklight/zerodep) CLI 复制到 `_vendor/`。wire 格式移植自 [llm-rosetta](https://github.com/Oaklight/llm-rosetta)，集中在 `packages/sem_reranker/src/searxng_sem_reranker/_rosetta/`，同步说明见该目录下的 README。

## 安装

```bash
pip install searxng-bm25-reranker
pip install searxng-sem-reranker
```

本地开发：

```bash
make install-dev
```

## 注册插件

在 `plugins:` 下注册插件类，在顶层块中写插件选项。顶层块的键是插件 id：

```yaml
plugins:
  searxng_bm25_reranker.SXNGPlugin:
    active: true
  searxng_sem_reranker.SXNGPlugin:
    active: true

bm25_reranker:
  rrf_k: 20
  url_weight: 0.5

sem_reranker:
  embedding:
    enabled: false            # 可选；启用后加入向量相似度
    format: openai
    url: http://localhost:8000/v1/embeddings
    model: BAAI/bge-m3
    api_key_env: ""           # 本地服务使用 --api-key 时再设置

  rerank:
    enabled: true             # 可选；启用后加入交叉编码器重排序
    format: jina
    url: http://localhost:8000/v1/rerank
    model: BAAI/bge-reranker-v2-m3
    api_key_env: ""           # 本地服务使用 --api-key 时再设置
    top_k: 10
    timeout_ms: 3000

  decisions:
    enabled: false            # 可选；启用后加入决策重排序
    format: systemone
    url: https://console.nace.ai/v1/systemone  # drex-v2.0（Nace.ai）
    model: drex-v2.0
    api_key_env: ""           # 上游使用 API key 时再设置（NACE_API_KEY / TYPESAFE_API_KEY / OPENAI_API_KEY，或 ROSETTA_PROD_KEY）
    mode: per_result
    top_k: 10
    timeout_ms: 5000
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

rerankers:
  coordinator: sem_reranker
```

三个阶段均可选。示例只启用 rerank；设置 `embedding.enabled: true` 或
`decisions.enabled: true` 可启用另外两个阶段。embedding 支持 `query_prefix`、
`document_prefix` 和 `max_tokens`；decisions 支持 `mode`（per_result/multi_choice）
与 `questions`（assertion/choice/score）。每个阶段都有自己的 `format`、`url`、
`api_key_env` 和 `api_key`，可使用不同主机和密钥。完整配置见
[sem_reranker README](packages/sem_reranker/README_zh.md)。

SearXNG 有两条配置规则：

- 每个 `plugins:` 条目只接受 `active`。其他键会传给 `PluginCfg(**settings)` 并触发 `TypeError`。插件选项必须写在顶层块中。
- 用户写出的 `plugins:` 块会替换 SearXNG 的默认插件列表。必须列出所有需要的插件，包括内置插件；或者保留默认列表，只合并需要的内容。

## 协同

SearXNG 用集合保存插件，因此 `post_search` 的顺序不稳定。两个插件都会改写 `positions`，所以只能有一个插件执行重排序。

把 `rerankers.coordinator` 设为 `bm25_reranker` 或 `sem_reranker`。被指定的插件先算自己的信号，另一个包已安装且启用时再导入它的评分函数，然后用 RRF 融合引擎顺序、BM25、向量与决策分数，只改写一次 `positions`。另一个插件直接返回，不发起网络请求，也不改写位置。

若指定的协调者未启用，当前运行的插件接管协调并记录警告。两个插件都启用但没有配置协调者时，由 `sem_reranker` 协调。另一个包未安装时，协调者只用自己的信号。

当 BM25 作为协调者时，可以给 sem 调用加门控：

```yaml
rerankers:
  coordinator: bm25_reranker
  escalate:
    enabled: true
    min_coverage: 0.5
    min_margin: 0.1
    min_scored: 2
    top_k: 10
```

先跑 BM25。词面覆盖率低、前两名分差小，或有分数的结果太少时，门控打开。只有这时才调用 `sem_reranker`。`enabled: false`（默认值）时，sem 只要启用就在每次请求中调用。

## 开发

```bash
make test
make stress
make lint
make build
make vendor
```

在仓库根目录运行 `pytest`，两个包才会加载共享的 `conftest.py` stub。`make stress` 运行大输入和失败路径测试；默认运行会跳过这些测试。

## 许可证

[AGPL-3.0](LICENSE)。
