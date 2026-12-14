# SearXNG BM25 Reranker

[English](README.md) | **中文**

[![PyPI](https://img.shields.io/pypi/v/searxng-bm25-reranker?color=green)](https://pypi.org/project/searxng-bm25-reranker/)
[![TestPyPI](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fsearxng-bm25-reranker%2Fjson&query=%24.info.version&label=TestPyPI&color=blue&logo=pypi&logoColor=white)](https://test.pypi.org/project/searxng-bm25-reranker/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python](https://img.shields.io/badge/Python-≥3.10-blue.svg)](https://www.python.org/)
[![SearXNG](https://img.shields.io/badge/SearXNG-plugin-orange.svg)](https://github.com/searxng/searxng)
[![Docker](https://img.shields.io/docker/pulls/oaklight/searxng?label=Docker%20pulls)](https://hub.docker.com/r/oaklight/searxng)

一个 SearXNG 外部插件，使用 BM25 文本相关性评分对搜索结果进行重排序，提升搜索质量。

本包属于 [searxng_rerankers](https://github.com/Oaklight/searxng-bm25-reranker) 仓库。它可以单独安装运行；当 [`sem_reranker`](https://github.com/Oaklight/searxng-bm25-reranker/tree/main/packages/sem_reranker) 也启用时，两个插件可以协同。

## 特性

- **BM25F 多字段加权** — 标题权重 2.0，正文权重 1.0，优先匹配标题命中的结果
- **RRF 融合排序** — 将 BM25 得分与引擎原始排名通过 Reciprocal Rank Fusion 融合，而非完全替代
- **CJK 分词支持** — 内置零依赖的 CJK 分词器（unigram + bigram），覆盖中日文汉字与日文假名，无需 jieba
- **HTML 感知打分** — 打分前先剥离标签并还原实体，`div`、`href`、`www` 等标记噪声不会稀释相关性
- **零外部依赖** — 核心 BM25 引擎来自 [zerodep/sparse_search](https://github.com/Oaklight/zerodep)，纯标准库实现
- **即插即用** — 标准 SearXNG 外部插件，Docker 镜像或 pip install 均可

## 工作原理

```
搜索请求 → 各引擎返回结果 → [post_search hook]
                                    ↓
                         构建临时 BM25F 索引（title + content）
                                    ↓
                         用原始查询做 BM25 检索，得到相关性得分
                                    ↓
                         RRF 融合（引擎排名 + BM25 排名，k=20）
                                    ↓
                         改写 positions 影响最终评分 → 重排后的结果
```

插件在 `post_search` 阶段介入，此时所有引擎结果已收集但尚未计算最终分数。通过改写每条结果的 `positions` 列表，影响 SearXNG 内置的 `calculate_score()` 公式（`weight / position`），实现非侵入式重排。

## 安装

### 方式一：预构建 Docker 镜像（推荐）

使用 Docker Hub 上的预构建镜像，跟踪 `searxng/searxng:latest` 并预装插件：

```yaml
services:
  searxng:
    image: oaklight/searxng:latest
    restart: always
    ports:
      - "127.0.0.1:8080:8080"
    volumes:
      - ./searxng:/etc/searxng:rw
    environment:
      - SEARXNG_BASE_URL=https://search.example.com
```

### 方式二：Docker Compose 内联构建

在 compose 阶段从官方 SearXNG 镜像构建并安装插件：

```yaml
services:
  searxng:
    build:
      dockerfile_inline: |
        FROM searxng/searxng:latest
        RUN /usr/local/searxng/.venv/bin/python3 -m ensurepip && \
            /usr/local/searxng/.venv/bin/python3 -m pip install --no-cache-dir searxng-bm25-reranker && \
            /usr/local/searxng/.venv/bin/python3 -m pip uninstall -y pip
    restart: always
    ports:
      - "127.0.0.1:8080:8080"
    volumes:
      - ./searxng:/etc/searxng:rw
    environment:
      - SEARXNG_BASE_URL=https://search.example.com
```

### 注册插件

以上两种方式均需在 `settings.yml` 中注册插件：

```yaml
plugins:
  searxng_bm25_reranker.SXNGPlugin:
    active: true
```

然后启动或重启容器：

```bash
docker compose up -d
```

## 配置

插件开箱即用，无需额外配置。以下参数均可在 `settings.yml` 中以插件 id 为键的顶层配置块按实例覆盖。权重须为不小于 0 的数字；`rrf_k` 须为不小于 1 的整数。

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `title_weight` | `2.0` | 标题字段 BM25F 权重 |
| `content_weight` | `1.0` | 正文字段 BM25F 权重 |
| `url_weight` | `0.5` | 主机名与路径字段的 BM25F 权重 |
| `rrf_k` | `20` | RRF 融合常数 |
| `engine_weight` | `1.0` | 引擎原始排名在融合中的权重 |
| `bm25_weight` | `1.0` | BM25 排名在融合中的权重 |

固定且不暴露：Okapi BM25，`k1=1.5`、`b=0.75`、`delta=0`。

`url` 字段只索引主机名和路径。scheme、查询字符串和 fragment 会被去掉，百分号转义会被解码。这样 `/python/asyncio` 这类 slug 可以命中，又不会引入跟踪参数噪声。把 `url_weight` 设为 `0` 可忽略 URL。

`rrf_k` 默认为 20 而非 Cormack 等人的 60，因为 60 是在候选量达数千条的检索任务上调优的，
而 SearXNG 单页结果只有约 30 条。在 k=60 时第 1 名与第 30 名的差距被压缩到 1.48 倍，
相关性信号被削弱。取值远高于 20 会进一步压平排名差异，最终退化为引擎原始顺序。

```yaml
bm25_reranker:
  rrf_k: 10
  bm25_weight: 2.0
```

该配置块位于顶层、以插件 id 为键，这是 SearXNG 对插件私有选项的约定（内置的 hostnames 插件即如此）。
`PluginCfg` 只接受 `active`，把这些键放在 `plugins:` 下会让 SearXNG 启动失败，而不是回退到默认值。

调高 `bm25_weight` 可让文本相关性更强地压过引擎原始排序；调高 `engine_weight` 则相反。

### URL 优先级

`url_priority` 会对 URL 匹配正则的结果乘上一个系数，用来在不改排序代码的前提下
提升或压低某个站点。系数小于 `1.0` 是降权，大于 `1.0` 是加权，`0.0` 直接压到底部。
多条规则同时命中时会连乘。

该配置块放在 `settings.yml` 的**顶层**，以插件 id 作为键名。它不能放在 `plugins:`
下面，那一层只接受 `active`：

```yaml
bm25_reranker:
  url_priority:
    '(.*\.)?arxiv\.org$': 1.5
    '(.*\.)?github\.com$': 1.2
    '(.*\.)?pinterest\.com$': 0.1
    '(.*\.)?facebook\.com$': 0.0

plugins:
  searxng_bm25_reranker.SXNGPlugin:
    active: true
```

正则非法、系数不是数字或为负数时，该条目会被跳过并在日志里给出 warning。
YAML 的布尔值同样算"不是数字"，写 `false` 并不能关掉一条规则，只会被跳过。
写错配置只会退化成"没有这条系数"，不会让搜索失败。

正则使用 `re.search` 匹配，未锚定的规则会命中 URL 的任意位置，包括 query string。
想表达"整个域名"，请像上面的例子那样用 `$` 锚定。该配置在插件加载时读取，
修改后需要重启。

## 与 `sem_reranker` 协同

SearXNG 用集合保存插件，因此 `post_search` 的顺序不稳定。两个插件都会改写 `positions`，所以只能有一个插件执行重排序。显式设置协调者：

```yaml
rerankers:
  coordinator: bm25_reranker
```

协调者计算 BM25；如果 `sem_reranker` 已启用，还计算它的向量分数；然后用 RRF 融合两者，并只改写一次位置。另一个插件直接返回。如果指定的协调者未启用，当前运行的插件接管协调。如果 `sem_reranker` 未安装，BM25 单独运行。


## 语义升级门控

本插件作为协调者时，可以让 BM25 保持基线，只在廉价指标说明 BM25 质量不足时才调用 `sem_reranker`：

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

门控不使用网络，也不加载额外模型：

- `min_coverage`：查询 token 在 BM25 前 `top_k` 条结果中的最佳覆盖率。低于该值，门控打开。
- `min_margin`：BM25 分数的 `(top1 - top2) / top1`。低于该值，门控打开。
- `min_scored`：有 BM25 分数的结果少于该值，门控打开。
- `top_k`：检查覆盖率时使用多少条 BM25 结果。

任意一个指标都可以打开门控。`enabled: false`（默认值）时门控总是打开，因此 sem 只要启用就在每次请求中调用。即使门控打开，`sem_reranker.rerank.top_k` 与 `rerank.max_chars` 也会限制请求大小，缓存会复用重复的查询-文档对。门控只在 `rerankers.coordinator: bm25_reranker` 时生效。

## 项目结构

本包位于 `searxng_rerankers` 仓库：

```
packages/bm25_reranker/
├── pyproject.toml
├── src/searxng_bm25_reranker/
│   ├── __init__.py          # 评分核心、惰性 SXNGPlugin 导出、公开辅助函数
│   ├── _plugin.py           # SXNGPlugin、post_search、重排流水线
│   ├── _settings.py         # 设置读取与调优默认值（SearXNG 非必需）
│   ├── _positions.py        # 位置重写辅助函数
│   ├── _gate.py             # 神经混合升级闸门
│   ├── _tokenizer.py        # CJK-aware 分词器（unigram + bigram）
│   └── _vendor/
│       └── sparse_search.py # 来自 zerodep 的 BM25 引擎（vendored）
└── tests/
    ├── test_rerank.py
    ├── test_gate.py
    ├── test_stress_bm25.py
    ├── test_tokenizer.py
    └── test_url_priority.py
```

在仓库根目录运行 `pytest`。共享的 `conftest.py` 会安装 SearXNG API stub，因为 SearXNG 不是依赖。大输入和失败路径测试用 `make stress` 运行。

## 致谢

- [SearXNG](https://github.com/searxng/searxng) — 隐私友好的元搜索引擎
- [zerodep/sparse_search](https://github.com/Oaklight/zerodep) — 零依赖 BM25 全文搜索引擎

## 许可证

[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0)
