---
title: 9_代码实现_文档管理
date: 2026-11-21
tags:
  - 项目
categories:
  - 项目
comment: true
toc: true
published: true
permalink: llm/2_RAG/project
hexo-path:
---
#
<!--more-->

# 1. 模块设计

## 1.1 模块定位

- 已解决：第 2 模块可以把文件解析成三级 Chunk，再分别写入父块库和 Milvus；第 8 模块可以识别登录用户和管理员。
- 当前：让管理员通过 HTTP **上传、替换、查询、删除文档**，并能追踪耗时任务的处理进度。

主线流程：
```
管理员
  │  Authorization: Bearer <token>
  ▼
FastAPI 文档路由 → require_admin()
  ├── 文档列表 GET /documents                  → 查询 Milvus
  ├── 上传 POST /documents/upload/async        → 保存文件 → BackgroundTasks
  ├── 删除 DELETE /documents/delete/async/...  → BackgroundTasks
  └── 任务查询 GET /documents/.../jobs/...      → JobManager
                                            │
后台上传/删除函数 ─────────── 更新进度 ───────────┘
  ├── DocumentLoader（文档解析、三级分块）
  ├── ParentChunkStore（L1/L2 → PostgreSQL、Redis 缓存）
  └── MilvusWriter / MilvusStore（L3 → Dense / BM25 → Milvus）
```
## 1.2 模块流程设计

### 1.2.1 文档上传与同名替换

```text
POST /documents/upload/async
  ↓ require_admin() + 校验文件名后缀
创建上传 Job（pending）
  ↓ save_upload_file()：分块保存到 data/documents/<filename>
标记 upload 完成
  ↓ background_tasks.add_task(_process_upload_job, ...)
返回 job_id（HTTP 本次请求结束）
  ↓ 由 BackgroundTasks 执行
cleanup：按 filename 删除旧 Milvus L3、PostgreSQL L1/L2 与 Redis 父块缓存
  ↓
parse：DocumentLoader 解析 + 三级分块 → 父块 L1/L2、叶子 L3
  ↓
parent_store：保存 L1/L2 → PostgreSQL（Redis 用于缓存）
  ↓
vector_store：MilvusWriter 逐批生成 Dense Embedding 并写入 L3
       └── 每批回调 _on_vector_progress()，更新 processed/total
  ↓
complete_job() / fail_job()
  ↑
前端 GET /documents/upload/jobs/{job_id} 轮询状态
```

### 1.2.2 文档删除

```text
DELETE /documents/delete/async/{filename}
  ↓ 创建删除 Job 并返回 job_id
BackgroundTasks → _process_delete_job()
  ↓
prepare：初始化 Milvus 集合
  ↓
bm25：记录服务端 BM25 自动维护的展示步骤（不是单独重建索引）
  ↓
milvus：按 filename 删除 L3 记录
  ↓
parent_store：删除 PostgreSQL 中 L1/L2 与对应 Redis 缓存
  ↓
complete_job() / fail_job()
```

删除的是**知识库索引数据**；原文件 `data/documents/<filename>` **保留在磁盘上**。

### 1.2.3 文档列表与任务查询

- `GET /documents`：查询 Milvus 记录，以 `filename` 分组，计算各文件对应的 **L3 叶子数量**；不是文档实际页数，也不是 L1+L2+L3 总数。
- `GET /documents/upload/jobs/{job_id}` / `GET /documents/delete/jobs/{job_id}`：读取上传或删除任务的状态快照。
- `GET /documents/upload/jobs`：查看当前进程记录的所有上传任务，按创建时间倒序。

## 1.3 文件结构设计

```text
backend/
├── api/
│   ├── resources.py             # 上传目录、组件实例和清理辅助函数
│   ├── router.py                # 在第 8 篇基础上挂接 documents_router
│   └── routes/documents.py      # 文档接口和后台处理函数
├── jobs/
│   ├── upload_jobs.py           # 上传 / 删除进度容器
│   └── __init__.py              # 导出管理器实例与 DELETE_STEPS
└── schemas/
    ├── documents.py             # 文档 / 任务的输出契约
    └── __init__.py              # 增加本章 Schema 导出
```

## 1.4 上传与删除任务的状态机

本小节定义**文档上传与删除任务的状态管理机制**，包括任务的数据结构、状态流转规则及各阶段的执行步骤，为后续任务进度更新和查询提供统一依据。

### 任务结构

|字段|意义|
|---|---|
|`job_id`、`filename`|任务标识、目标文件名|
|`status`|任务总状态：`pending / running / completed / failed`|
|`current_step`、`message`、`error`|当前执行阶段、提示与失败信息|
|`steps`|各步骤包含 `key / label / percent / status / message`|
|`total_chunks`、`processed_chunks`|上传时的 L3 总数与已写入数；删除通常为 0|
|`created_at`、`updated_at`|UTC ISO 时间戳|
|`completion_step`|仅内部使用，指定任务完成时停在哪一步（响应 Schema 不返回）|

```
                  create_job()
                     ↓
                  pending
                     ↓ update_step()
                  running
                 ↙       ↘
          complete_job()  fail_job()
               ↓             ↓
           completed        failed
```

`complete_step()` 只完成一个步骤；只有 `complete_job()` 才把整体任务置为 `completed`。不要把某个阶段 100% 等同于整份文档处理结束。

### 固定步骤

|任务|顺序（key）|说明|
|---|---|---|
|上传|`upload → cleanup → parse → parent_store → vector_store`|文件保存、旧索引清理、解析、父块、叶子向量|
|删除|`prepare → bm25 → milvus → parent_store`|准备、BM25 状态说明、叶子删除、父块删除|

## 1.5 API 契约

所有接口都要求管理员，不是只有上传和删除需要权限。

| 功能       | 方法与路径                                       | 请求 / 依赖                              | 响应                                | 核心调用                                                   |
| -------- | ------------------------------------------- | ------------------------------------ | --------------------------------- | ------------------------------------------------------ |
| **文档上传** |                                             |                                      |                                   |                                                        |
| 异步上传     | POST `/documents/upload/async`              | UploadFile + 管理员权限 + BackgroundTasks | `DocumentUploadStartResponse`     | `save_upload_file` → `_process_upload_job`             |
| 同步上传     | POST `/documents/upload`                    | UploadFile + 管理员权限                   | `DocumentUploadResponse`          | `DocumentLoader` → `ParentChunkStore` → `MilvusWriter` |
| **文档删除** |                                             |                                      |                                   |                                                        |
| 异步删除     | DELETE `/documents/delete/async/{filename}` | filename + 管理员权限 + BackgroundTasks   | `DocumentDeleteStartResponse`     | `_process_delete_job`                                  |
| 同步删除     | DELETE `/documents/{filename}`              | filename + 管理员权限                     | `DocumentDeleteResponse`          | `delete_document_transactionally`                      |
| **文档查询** |                                             |                                      |                                   |                                                        |
| 查询文档列表   | GET `/documents`                            | 管理员权限                                | `DocumentListResponse`            | `list_documents`                                       |
| 查询单个上传进度 | GET `/documents/upload/jobs/{job_id}`       | job_id + 管理员权限                       | `DocumentUploadJobResponse`       | `upload_job_manager.get_job`                           |
| 查询全部上传进度 | GET `/documents/upload/jobs`                | 管理员权限                                | `list[DocumentUploadJobResponse]` | `upload_job_manager.list_jobs`                         |
| 查询删除进度   | GET `/documents/delete/jobs/{job_id}`       | job_id + 管理员权限                       | `DocumentDeleteJobResponse`       | `delete_job_manager.get_job`                           |





# 2. 模块实现

## 2.1 文档与进度数据结构

文件：`backend/schemas/documents.py`。

| 类                             | 作用                          | 作用时机               |
| ----------------------------- | --------------------------- | ------------------ |
| `DocumentInfo`                | 保存单个文档的名称、类型、L3 Chunk 数量等信息 |                    |
| `DocumentListResponse`        | 返回知识库中的文档列表                 | **查询文档API** 的输出    |
| `DocumentUploadResponse`      | 返回同步上传完成后的入库结果              | **同步上传文档API** 的输出  |
| `DocumentUploadStartResponse` | 返回后台上传任务的 ID 和文件名           | **异步上传文档API**  的输出 |
| `DocumentDeleteResponse`      | 返回同步删除完成后的删除数量              | **同步删除文档API**  的输出 |
| `DocumentDeleteStartResponse` | 返回后台删除任务的 ID 和文件名           | **异步删除文档API**  的输出 |
| `UploadStepInfo`              | 记录上传或删除任务中每个步骤的执行状态和进度      |                    |
| `DocumentUploadJobResponse`   | 返回后台上传任务的状态、进度和错误信息         | **查询上传进度API**  的输出 |
| `DocumentDeleteJobResponse`   | 返回后台删除任务的状态、进度和错误信息         | **查询删除进度API**  的输出 |

这 9 个类都是**响应数据结构**，用于定义接口返回给前端的数据，不是前端请求的输入结构。


```python
from typing import List, Optional
from pydantic import BaseModel


# ==================== 1. 文档查询 ====================
# 单个文档的信息
class DocumentInfo(BaseModel):
    filename: str                    # 文档名称
    file_type: str                   # 文档类型，如 PDF、Word、Excel
    chunk_count: int                 # Milvus 中该文档的 L3 Chunk 数量
    uploaded_at: Optional[str] = None  # 上传时间，允许为空

# 文档列表查询接口的响应结构
class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]    # 文档信息列表


# ==================== 2. 文档上传 ====================
# 同步上传接口的响应结构
class DocumentUploadResponse(BaseModel):
    filename: str                    # 上传的文档名称
    chunks_processed: int            # 成功处理并写入的 L3 Chunk 数量
    message: str                     # 上传结果描述

# 异步上传响应结构
class DocumentUploadStartResponse(BaseModel):
    job_id: str                      # 上传任务唯一 ID，用于后续查询进度
    filename: str                    # 上传的文档名称
    message: str                     # 任务提交结果描述


# ==================== 3. 文档删除 ====================
# 异步删除响应结构
class DocumentDeleteStartResponse(BaseModel):
    job_id: str                      # 删除任务唯一 ID，用于后续查询进度
    filename: str                    # 待删除文档名称
    message: str                     # 任务提交结果描述

# 同步删除接口的响应结构
class DocumentDeleteResponse(BaseModel):
    filename: str                    # 删除的文档名称
    chunks_deleted: int              # 从 Milvus 中删除的 L3 Chunk 数量
    message: str                     # 删除结果描述


# ==================== 4. 后台任务进度查询 ====================
# 后台任务中单个处理步骤的进度信息
# 上传和删除任务共用该结构
class UploadStepInfo(BaseModel):
    key: str                         # 步骤标识，如 upload、parse、vector_store
    label: str                       # 步骤显示名称
    percent: int                     # 当前步骤完成百分比，通常为 0～100
    status: str                      # 步骤状态：pending/running/completed/failed
    message: str = ""                # 当前步骤的进度说明，默认空字符串

# 后台上传任务的完整进度响应
class DocumentUploadJobResponse(BaseModel):
    job_id: str                      # 任务唯一 ID
    filename: str                    # 当前任务关联的文档名称
    status: str                      # 整体任务状态：pending/running/completed/failed
    current_step: str                # 当前正在执行或最后更新的步骤 key
    message: str                     # 整体任务进度描述

    total_chunks: int = 0            # 本次需要写入的 L3 Chunk 总数
    processed_chunks: int = 0        # 当前已处理的 L3 Chunk 数量

    error: Optional[str] = None      # 失败时的错误信息，正常情况下为 None
    created_at: str                  # 任务创建时间，UTC ISO 格式
    updated_at: str                  # 最近一次更新任务状态的时间

    steps: List[UploadStepInfo]      # 所有处理步骤的进度信息

# 后台删除任务的完整进度响应
class DocumentDeleteJobResponse(DocumentUploadJobResponse):
    # 删除任务复用上传任务的进度字段结构
    # 但使用不同的 steps，如 prepare、bm25、milvus、parent_store
    # total_chunks 和 processed_chunks 在当前删除流程中通常保持默认值 0
    pass
```



## 2.2 任务进度管理器

文件：`backend/jobs/upload_jobs.py`。
作用：记录、更新和查询文档上传/删除任务的执行状态。


| 函数                                 | 主要职责      |
| ---------------------------------- | --------- |
| **创建**                             |           |
| `_now_iso()`                       | 生成进度时间戳   |
| `UploadJobManager.__init__()`      | 初始化任务容器   |
| `UploadJobManager.create_job()`    | 新建任务和步骤   |
| **读取**                             |           |
| `UploadJobManager.get_job()`       | 读取一个任务    |
| `UploadJobManager.list_jobs()`     | 读取全部任务    |
| **更新**                             |           |
| `UploadJobManager._find_step()`    | 按 key 找步骤 |
| `UploadJobManager.update_step()`   | 更新步骤与整体任务 |
| **完成**                             |           |
| `UploadJobManager.complete_step()` | 完成单个步骤    |
| `UploadJobManager.complete_job()`  | 完成整项任务    |
| **失败**                             |           |
| `UploadJobManager.fail_job()`      | 记录任务失败    |

**`_now_iso()`：生成进度时间戳**

1. 生成 UTC ISO 时间字符串。

**`UploadJobManager.__init__()`：初始化任务容器**

1. 准备任务字典和线程锁。

**`UploadJobManager.create_job()`：新建任务和步骤**

1. 生成 job_id，初始化任务、步骤和完成节点。
2. 加锁保存任务并提供副本。

**`UploadJobManager.get_job()`：读取一个任务快照**

1. 加锁查 job_id，提供深拷贝，避免外部修改内部状态。

**`UploadJobManager.list_jobs()`：读取全部任务快照**

1. 加锁复制各项任务，避免暴露内部字典。

**`UploadJobManager._find_step()`：按 key 找步骤**

1. 遍历当前任务的 steps，匹配 step_key。

**`UploadJobManager.update_step()`：更新步骤与整体任务**

1. 把进度约束在 0–100，定位任务及步骤。
2. 更新步骤状态、当前步骤、时间及可选片段计数。
3. 同步整体 running / failed 状态，提供副本。

**`UploadJobManager.complete_step()`：完成单个步骤**

1. 委托 update_step() 将步骤设为 100% / completed。

**`UploadJobManager.complete_job()`：完成整项任务**

1. 把未失败步骤标成完成。
2. 写整体 completed、完成节点和时间，并清空 error。

**`UploadJobManager.fail_job()`：记录任务失败**

1. 标记失败步骤，写入整体 failed、错误和时间。

```python
"""上传任务进度管理。

轻量版先使用进程内存保存任务状态，适合当前单进程开发部署。
如果后续要支持多进程或服务重启恢复，可以把同样的数据结构迁移到 Redis/PostgreSQL。
"""
from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from threading import Lock
from typing import Literal
from uuid import uuid4


StepStatus = Literal["pending", "running", "completed", "failed"]
JobStatus = Literal["pending", "running", "completed", "failed"]


DEFAULT_STEPS = [
    ("upload", "文档上传"),
    ("cleanup", "清理旧版本"),
    ("parse", "解析与分块"),
    ("parent_store", "父级分块入库"),
    ("vector_store", "向量化入库"),
]

DELETE_STEPS = [
    ("prepare", "准备删除"),
    ("bm25", "同步 BM25 统计"),
    ("milvus", "删除向量数据"),
    ("parent_store", "删除父级分块"),
]

# 生成时间戳
def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class UploadJobManager:
    """线程安全的上传任务状态容器。"""

    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = Lock()

    # 1. 创建新任务
    def create_job(
        self,
        filename: str, # 该任务处理的文件名
        *, # 后面的参数必须使用关键字传入
        steps: list[tuple[str, str]] | None = None,  # 任务步骤列表
        current_step: str = "upload", # 当前处理步骤
        message: str = "等待上传", # 当前任务提示信息
        completion_step: str = "vector_store",  # 最后一步是什么
    ) -> dict:
        # 1. 确定任务步骤，未指定时使用默认上传步骤
        steps = steps or DEFAULT_STEPS

        # 2. 生成唯一任务 ID 和创建时间
        job_id = uuid4().hex
        now = _now_iso()

        # 3. 初始化任务信息
        job = {
            "job_id": job_id,                 # 唯一任务 ID，用于后续查询进度
            "filename": filename,             # 当前任务处理的文件名
            "status": "pending",              # 整体任务状态，pending 表示尚未开始
            "current_step": current_step,     # 当前处理步骤
            "message": message,               # 当前任务提示信息
            "completion_step": completion_step,  # 最后一步：上传为 vector_store，删除为 parent_store
            "total_chunks": 0,                # 需要处理的 L3 Chunk 总数
            "processed_chunks": 0,            # 已处理的 L3 Chunk 数量
            "error": None,                    # 任务失败时的错误信息
            "created_at": now,                # 任务创建时间
            "updated_at": now,                # 任务最近更新时间

            # 4. 初始化每个处理步骤的进度
            "steps": [
                {
                    "key": key,               # 步骤标识，如 upload、parse、vector_store
                    "label": label,           # 步骤名称，用于前端展示
                    "percent": 0,             # 当前步骤完成百分比，初始为 0
                    "status": "pending",      # 步骤状态，初始为 pending
                    "message": "",            # 当前步骤的提示信息
                }
                for key, label in steps       # 遍历步骤配置，为每一步生成进度字典
            ],
        }

        # 5. 加锁保存任务，防止多个线程同时修改任务字典
        with self._lock:
            self._jobs[job_id] = job          # 将任务保存到内存，以 job_id 为键
            return deepcopy(job)             # 返回深拷贝，避免外部直接修改内部任务状态

    # 2. 获取任务状态
    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return deepcopy(job) if job else None

    # 3. 列出所有任务
    def list_jobs(self) -> list[dict]:
        with self._lock:
            return [deepcopy(job) for job in self._jobs.values()]

    # 4. 按key查找任务步骤
    @staticmethod
    def _find_step(job: dict, step_key: str) -> dict | None:
        for step in job["steps"]:
            if step["key"] == step_key:
                return step
        return None

    # 5. 更新任务某个步骤的进度
    def update_step(
        self,
        job_id: str,
        step_key: str,
        percent: int,
        status: StepStatus = "running",
        message: str = "",
        *,
        total_chunks: int | None = None,
        processed_chunks: int | None = None,
    ) -> dict | None:
        percent = max(0, min(100, int(percent)))
        with self._lock:
            # 1. 获取任务
            job = self._jobs.get(job_id)
            if not job:
                return None

            # 2. 获取这个任务的指定步骤
            step = self._find_step(job, step_key)
            if not step:
                return None

            # 3. 更新步骤的进度信息
            step["percent"] = percent
            step["status"] = status
            step["message"] = message
            job["status"] = "failed" if status == "failed" else "running"
            job["current_step"] = step_key
            job["message"] = message
            job["updated_at"] = _now_iso()

            if total_chunks is not None:
                job["total_chunks"] = int(total_chunks)
            if processed_chunks is not None:
                job["processed_chunks"] = int(processed_chunks)

            return deepcopy(job)

    # 6. 完成某个步骤，将其状态设置为 completed，百分比为 100
    def complete_step(self, job_id: str, step_key: str, message: str = "") -> dict | None:
        return self.update_step(job_id, step_key, 100, "completed", message)

    # 7. 完成整个任务，将所有步骤状态设置为 completed，百分比为 100
    def complete_job(self, job_id: str, message: str = "文档入库完成") -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            for step in job["steps"]:
                if step["status"] != "failed":
                    step["percent"] = 100
                    step["status"] = "completed"
            job["status"] = "completed"
            job["current_step"] = job.get("completion_step") or job["current_step"]
            job["message"] = message
            job["error"] = None
            job["updated_at"] = _now_iso()
            return deepcopy(job)

    # 8. 失败任务，将指定步骤状态设置为 failed，并记录错误信息
    def fail_job(self, job_id: str, step_key: str, error: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            step = self._find_step(job, step_key)
            if step:
                step["status"] = "failed"
                step["message"] = error
            job["status"] = "failed"
            job["current_step"] = step_key
            job["message"] = error
            job["error"] = error
            job["updated_at"] = _now_iso()
            return deepcopy(job)


upload_job_manager = UploadJobManager()
delete_job_manager = UploadJobManager()

```

这里没有数据库任务表，没有 TTL 清理，没有断点续跑。查询不存在时的提示写“已过期”，也不能据此推断代码实现了过期回收。任务状态只在当前进程内，重启会丢失，多进程 worker 也不共享。


## 2.3 资源复用与文档清理

文件：`backend/api/resources.py`。

### 2.3.1 原文保存与组件复用

模块顶层确定 `UPLOAD_DIR=data/documents`，再创建 Loader、ParentChunkStore、Milvus Store 和 Writer。Loader / Writer 的内部算法已经在第 2 篇实现，本章只负责安排调用。

| 函数                                  | 主要职责      |
| ----------------------------------- | --------- |
| `ensure_upload_dir()`               | 确保原文目录存在  |
| `is_supported_document()`           | 校验文档扩展名   |
| `save_upload_file()`                | 分段保存上传原文  |
| `delete_document_transactionally()` | 顺序清理向量与父块 |

**`ensure_upload_dir()`：确保原文目录存在**

1. 创建 data/documents，已存在则复用。

**`is_supported_document()`：校验文档扩展名**

1. 按小写扩展名放行 PDF / Word / Excel / HTML。

**`save_upload_file()`：分段保存上传原文**

1. 循环读取 1 MB 数据块并写入本地文件，直到读完。

**`delete_document_transactionally()`：顺序清理向量与父块**

1. 初始化 Milvus；可选地更新删除任务准备和 BM25 展示步骤。
2. 按 filename 删除 Milvus 记录。
3. 删除 PostgreSQL 父块及 Redis 缓存；可选更新任务进度。

```python
import os
from pathlib import Path
import aiofiles

from backend.indexing import (
    DocumentLoader,
    MilvusWriter,
    ParentChunkStore,
    embedding_service,
)
from backend.indexing.milvus_client import get_milvus_store

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

loader = DocumentLoader()
parent_chunk_store = ParentChunkStore()
milvus_manager = get_milvus_store()
milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)

# 1. 确保上传目录存在
def ensure_upload_dir() -> None:
    os.makedirs(UPLOAD_DIR, exist_ok=True)

# 2. 检查文件是否为支持的文档类型
def is_supported_document(filename: str) -> bool:
    file_lower = filename.lower()
    return (
        file_lower.endswith(".pdf")
        or file_lower.endswith((".docx", ".doc"))
        or file_lower.endswith((".xlsx", ".xls"))
        or file_lower.endswith((".html", ".htm"))
    )

# 3. 异步分段保存上传的文件到指定路径
async def save_upload_file(file, file_path: Path) -> None:
    async with aiofiles.open(file_path, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            await f.write(chunk)

# 4. 跨存储一致性删除文档及其关联数据
def delete_document_transactionally(filename: str, job_manager=None, job_id=None) -> int:
    """
    一致性且事务性地删除文档的所有关联数据（Milvus 2.5+ 新版由服务端自动维护 BM25 索引统计）。
    包含以下步骤：
    1. 初始化 Milvus 集合。
    2. 删除 Milvus 向量数据。
    3. 删除 PostgreSQL 中的 L1/L2 父级分块以及对应的 Redis 缓存。
    """
    # 如果传入任务管理器和任务 ID，则更新后台删除任务的进度
    # 同步删除接口没有传这两个参数，因此不会执行进度更新
    if job_manager and job_id:
        job_manager.update_step(job_id, "prepare", 50, "running", "正在初始化 Milvus 集合")

    # 初始化 Milvus 集合，确保后续可以执行删除操作
    milvus_manager.init_collection()

    # 构造 Milvus 删除过滤条件：删除 filename 对应的全部 L3 Chunk
    delete_expr = f'filename == "{filename}"'

    if job_manager and job_id:
        # 标记准备阶段完成
        job_manager.complete_step(job_id, "prepare", "准备完成")
        # 兼容已有前端删除步骤
        # BM25 由 Milvus 服务端自动维护，不需要单独执行删除操作
        job_manager.update_step(job_id, "bm25", 100, "completed", "BM25 全文检索统计已自动同步（Milvus 服务端自动维护）")

    # 删除 Milvus 向量
    if job_manager and job_id:
        job_manager.update_step(job_id, "milvus", 20, "running", "正在物理删除 Milvus 中的向量分块")

    # 记录本次删除的 L3 Chunk 数量
    chunks_deleted = 0
    try:
        # 根据 filename 删除 Milvus 中对应的所有叶子 Chunk
        result = milvus_manager.delete(delete_expr)

        # 从删除结果中获取删除记录数
        chunks_deleted = result.get("delete_count", 0) if isinstance(result, dict) else 0
    except Exception as e:
        # Milvus 删除失败时抛出异常，后续 PostgreSQL/Redis 删除不会执行
        raise RuntimeError(f"删除 Milvus 向量失败: {str(e)}") from e

    if job_manager and job_id:
        # Milvus 删除成功后，将该步骤标记为完成
        job_manager.complete_step(job_id, "milvus", f"向量数据清理完成，共删除 {chunks_deleted} 条记录")

    # 删除 Postgres 中的 ParentChunk 和 Redis 缓存
    if job_manager and job_id:
        job_manager.update_step(job_id, "parent_store", 20, "running", "正在清理 PostgreSQL 数据库和 Redis 中的父级分块")

    try:
        # 按 filename 删除 PostgreSQL 中的 L1/L2 Chunk
        # 同时清理对应的 Redis 父块缓存
        parent_chunk_store.delete_by_filename(filename)
    except Exception as e:
        # 此时 Milvus 删除已经执行成功，不会自动回滚
        raise RuntimeError(f"清理 PostgreSQL 父级分块及缓存失败: {str(e)}") from e

    if job_manager and job_id:
        # 父块及缓存清理完成，标记最后一个删除步骤完成
        job_manager.complete_step(job_id, "parent_store", "父级分块及 Redis 缓存已清空")

    # 返回 Milvus 中删除的 L3 Chunk 数量，不包含 PostgreSQL 父块数量
    return chunks_deleted
```

**函数名中有 transactionally，但源码没有 Milvus / PostgreSQL / Redis 的跨库事务。** 前一步成功、后一步失败时不会整体回滚；原版保证的是按顺序尝试清理和报告失败，不是原子删除，这部分有待优化???

## 2.4 后台业务与API实现

文件：`backend/api/routes/documents.py`。
作用：实现文档上传、删除、查询的 API 接口，并负责后台任务调度、执行及进度更新。

### 2.4.1 后台业务执行函数（异步）

| 函数                      | 主要职责       |
| ----------------------- | ---------- |
| `_process_upload_job()` | 执行后台文档上传入库 |
| `_process_delete_job()` | 执行后台删除     |

**`_process_upload_job()`：执行后台文档上传入库**

1. 清理同名旧索引，解析并生成三级 Chunk。
2. 分出 L1/L2 父块和 L3 叶子，校验可检索内容。
3. 写 PostgreSQL / Redis 父块。
4. 调用 Writer 批量编码并写 Milvus，通过回调更新进度。
5. 标记任务完成；异常标记当前 failed_step。

**`_process_delete_job()`：执行后台删除**

1. 调用跨存储清理函数，同时写入删除步骤进度。
2. 成功完成任务；异常按当前步骤记失败。

```python
import os

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from backend.api.resources import (
    UPLOAD_DIR,
    ensure_upload_dir,
    is_supported_document,
    loader,
    milvus_manager,
    milvus_writer,
    parent_chunk_store,
    delete_document_transactionally,
    save_upload_file,
)
from backend.db.models import User
from backend.infra.auth import require_admin
from backend.jobs import DELETE_STEPS, delete_job_manager, upload_job_manager
from backend.schemas import (
    DocumentDeleteJobResponse,
    DocumentDeleteResponse,
    DocumentDeleteStartResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadJobResponse,
    DocumentUploadResponse,
    DocumentUploadStartResponse,
)

router = APIRouter(tags=["documents"])


def _process_upload_job(job_id: str, file_path: str, filename: str) -> None:
    """
    执行后台文档上传任务。
    job_id:    当前上传任务的唯一 ID，用于更新任务进度
    file_path: 已保存到服务器的原始文件路径
    filename:  原始文件名，用于识别和清理同名旧文档
    注意：文件已经由上传接口保存到服务器，
    本函数只负责后续的文档处理和知识库入库。
    """

    # 记录当前执行的阶段，用于异常时定位失败步骤
    failed_step = "cleanup"

    try:
        # ==================== 1. 确认文件上传完成 ====================
        upload_job_manager.complete_step(# 原始文件已由 API 保存到本地，这里只更新任务状态
            job_id, "upload", "文件已保存到服务器"
        )

        # ==================== 2. 清理同名旧文档 ====================
        failed_step = "cleanup"
        upload_job_manager.update_step(# 将 cleanup 步骤设置为运行中，初始进度为 10%
            job_id, "cleanup", 10, "running", "正在清理同名旧文档"
        )
        delete_document_transactionally(filename) # 删除知识库中同名文档, 不删原始文件
        upload_job_manager.complete_step(# 旧索引清理完成，更新进度
            job_id, "cleanup", "旧版本清理完成"
        )

        # ==================== 3. 解析文档及三级分块 ====================
        failed_step = "parse"
        upload_job_manager.update_step(# 更新任务进度：开始解析文档
            job_id, "parse", 5, "running", "正在解析文档并执行三级分块"
        )
        # 调用模块2实现的 DocumentLoader，完成解析，清洗，分块，元数据添加等操作
        new_docs = loader.load_document(file_path, filename)
        if not new_docs:
            raise ValueError("文档处理失败，未能提取内容")

        # 将所有 Chunk 按层级分类
        parent_docs = [# L1/L2 为父块，存储在 PostgreSQL（Redis 作为缓存）
            doc for doc in new_docs
            if int(doc.get("chunk_level", 0) or 0) in (1, 2)
        ]
        leaf_docs = [# L3 为叶子块，需要 Embedding 后写入 Milvus
            doc for doc in new_docs
            if int(doc.get("chunk_level", 0) or 0) == 3
        ]

        if not leaf_docs:# 如果没有叶子块，后续无法进行知识库检索
            raise ValueError("文档处理失败，未生成可检索叶子分块")
        upload_job_manager.complete_step(# 更新解析步骤为完成，并记录各层级的 Chunk 数量
            job_id,
            "parse",
            f"解析完成：父级分块 {len(parent_docs)} 个，叶子分块 {len(leaf_docs)} 个",
        )

        # ==================== 4. 父级 Chunk 入库 ====================
        failed_step = "parent_store"
        upload_job_manager.update_step(# 更新父块存储阶段的进度
            job_id, "parent_store", 20, "running", "正在写入父级分块"
        )

        # 调用 ParentChunkStore：
        parent_chunk_store.upsert_documents(parent_docs)

        upload_job_manager.complete_step(# 父级 Chunk 成功写入后，更新进度状态
            job_id,
            "parent_store",
            f"父级分块已入库：{len(parent_docs)} 个"
        )

        # ==================== 5. L3 向量化及 Milvus 入库 ====================
        failed_step = "vector_store"
        # 统计需要向量化入库的 L3 Chunk 总数
        total_leaf = len(leaf_docs)
        # 初始化向量入库步骤：总数为 total_leaf，已处理数量为 0
        upload_job_manager.update_step(
            job_id,
            "vector_store",
            0,
            "running",
            f"正在向量化入库：0 / {total_leaf}",
            total_chunks=total_leaf,
            processed_chunks=0,
        )

        # 定义进度回调函数
        # MilvusWriter 每完成一批 L3 Chunk 写入，就调用一次该函数
        def _on_vector_progress(processed: int, total: int) -> None:
            """
            processed: 当前已处理的 L3 Chunk 数量
            total:     本次需要处理的 L3 Chunk 总数
            """

            percent = round(processed * 100 / total) if total else 100
            upload_job_manager.update_step(
                job_id,
                "vector_store",
                percent,
                "running",
                f"正在向量化入库：{processed} / {total}",
                total_chunks=total,
                processed_chunks=processed,
            )

        # 调用模块2的 MilvusWriter：写入数据库，并更新进度
        milvus_writer.write_documents(
            leaf_docs,
            progress_callback=_on_vector_progress
        )
        
        upload_job_manager.complete_step(# 所有 L3 Chunk 处理成功，标记向量入库阶段完成
            job_id,
            "vector_store",
            f"向量化入库完成：{total_leaf} 个叶子分块"
        )

        # ==================== 6. 整体任务完成 ====================
        # 前面 complete_step() 只完成单个步骤
        # 这里 complete_job() 才把整个上传任务设置为 completed
        upload_job_manager.complete_job(
            job_id,
            f"成功上传并处理 {filename}"
        )

    except Exception as e:
        upload_job_manager.fail_job(job_id, failed_step, str(e))


def _process_delete_job(job_id: str, filename: str) -> None:
    failed_step = "prepare"
    try:
        chunks_deleted = delete_document_transactionally(filename, delete_job_manager, job_id)
        delete_job_manager.complete_job(job_id, f"已删除 {filename}，向量数据 {chunks_deleted} 条")
    except Exception as e:
        job = delete_job_manager.get_job(job_id)
        current_step = job.get("current_step", "prepare") if job else "prepare"
        delete_job_manager.fail_job(job_id, current_step, str(e))
```


### 2.4.2 文档管理API 实现
#### 1）文档上传接口

**`upload_document()`：同步上传接口**

1. 校验输入并先清理旧索引。
2. 一次性读取并保存原文，解析与拆出父块 / 叶子。
3. 先写父块，再调用 Writer 写叶子，返回叶子数。

**`upload_document_async()`：异步上传接口**

1. 校验文件名和格式，确保上传目录。
2. 创建上传任务，分段保存原文并更新上传步骤。
3. 注册 _process_upload_job()，立即返回 job_id；保存失败则记失败。

```python
# ==================== 1. 文档上传接口 ====================
# 同步上传接口，直接处理文档并入库
@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...), _: User = Depends(require_admin)):
    try:
        # 1. 检查文件名和类型合法性，保存路径合法性
        filename = file.filename or ""
        if not filename:
            raise HTTPException(status_code=400, detail="文件名不能为空")
        if not is_supported_document(filename):
            raise HTTPException(status_code=400, detail="仅支持 PDF、Word 和 Excel 文档")

        ensure_upload_dir()
        
        # 2. Cleanup existing同名文档以保证一致性
        delete_document_transactionally(filename)

        # 3. 保存上传的文件到服务器
        file_path = UPLOAD_DIR / filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 4. 调用 DocumentLoader 解析文档，生成分块
        try:
            new_docs = loader.load_document(str(file_path), filename)
        except Exception as doc_err:
            raise HTTPException(status_code=500, detail=f"文档处理失败: {doc_err}")

        if not new_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未能提取内容")

        # 5. 将分块按层级分类，父级分块存入 PostgreSQL，叶子分块写入 Milvus
        parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
        if not leaf_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未生成可检索叶子分块")

        parent_chunk_store.upsert_documents(parent_docs)
        milvus_writer.write_documents(leaf_docs)

        # 6. 返回上传结果，包括处理的叶子分块数量和父级分块数量
        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=len(leaf_docs),
            message=(
                f"成功上传并处理 {filename}，叶子分块 {len(leaf_docs)} 个，"
                f"父级分块 {len(parent_docs)} 个（存入 PostgreSQL）"
            ),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}")

# 异步上传接口，先保存文件并返回任务 ID，后台处理文档解析和入库
@router.post("/documents/upload/async", response_model=DocumentUploadStartResponse)
async def upload_document_async(
    background_tasks: BackgroundTasks, # Fastapi提供的后台任务处理器，用于在请求返回后继续执行任务。FastAPI 会把它放在线程池执行，避免阻塞事件循环
    file: UploadFile = File(...),
    _: User = Depends(require_admin),
):
    # 1. 检查文件名和类型合法性
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    if not is_supported_document(filename):
        raise HTTPException(status_code=400, detail="仅支持 PDF、Word 和 Excel 文档")
    # 2. 确保上传目录存在
    ensure_upload_dir()
    job = upload_job_manager.create_job(filename)
    file_path = UPLOAD_DIR / filename

    # 3. 保存上传的文件到服务器，并更新任务状态
    try:
        upload_job_manager.update_step(job["job_id"], "upload", 1, "running", "正在保存文件到服务器")
        await save_upload_file(file, file_path)
        upload_job_manager.complete_step(job["job_id"], "upload", "文件已上传，等待后台处理")
    except Exception as e:
        upload_job_manager.fail_job(job["job_id"], "upload", f"文件保存失败: {e}")
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")

    # 4. 将任务提交到后台处理，分块解析和向量化入库
    background_tasks.add_task(_process_upload_job, job["job_id"], str(file_path), filename)
    return DocumentUploadStartResponse(
        job_id=job["job_id"],
        filename=filename,
        message="文件已上传，正在后台解析和向量化入库",
    )

```

#### 2）文档删除接口

**`delete_document()`：同步删除**

1. 调用跨存储清理函数。
2. 返回删除叶子数；本地原文件保留。

**`delete_document_async()`：异步删除**

1. 以 DELETE_STEPS 和 parent_store 完成节点创建任务。
2. 登记准备进度，注册 _process_delete_job()，返回 job_id。


```python
#==================== 2. 文档删除接口 ====================
# 同步删除接口，直接删除文档及其向量数据
@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(filename: str, _: User = Depends(require_admin)):
    try:
        chunks_deleted = delete_document_transactionally(filename)

        return DocumentDeleteResponse(
            filename=filename,
            chunks_deleted=chunks_deleted,
            message=f"成功删除文档 {filename} 的向量数据（本地文件已保留）",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")

# 异步删除接口，先提交删除任务，后台处理删除操作
@router.delete("/documents/delete/async/{filename}", response_model=DocumentDeleteStartResponse)
async def delete_document_async(
    filename: str,
    background_tasks: BackgroundTasks,
    _: User = Depends(require_admin),
):
    job = delete_job_manager.create_job(
        filename,
        steps=DELETE_STEPS,
        current_step="prepare",
        message="等待删除",
        completion_step="parent_store",
    )
    delete_job_manager.update_step(job["job_id"], "prepare", 1, "running", "删除任务已提交")
    background_tasks.add_task(_process_delete_job, job["job_id"], filename)
    return DocumentDeleteStartResponse(
        job_id=job["job_id"],
        filename=filename,
        message=f"正在删除 {filename}",
    )
```

#### 3）文档查询接口


**`list_documents()`：统计 Milvus 中的文档**

1. 初始化集合，最多查询 10000 条 filename / file_type。
2. 按 filename 聚合叶子记录数，构造列表。

**`get_upload_job()`：查询单个上传任务**

1. 从上传管理器取快照；无任务则 404。

**`list_upload_jobs()`：查询全部上传任务**

1. 读上传快照列表，按创建时间倒序返回。

**`get_delete_job()`：查询删除任务**

1. 从删除管理器取快照；无任务则 404。

```python
# =================== 3. 文档列表和任务查询接口 ====================
# 查询文档列表，返回每个文档的文件名、类型和分块数量
@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(_: User = Depends(require_admin)):
    try:
        milvus_manager.init_collection()
        # 1. 查询 Milvus 中的所有向量数据，获取文件名和类型
        results = milvus_manager.query(
            output_fields=["filename", "file_type"],
            limit=10000,
        )

        # 2. 统计每个文档的分块数量
        file_stats = {}
        for item in results:
            filename = item.get("filename", "")
            file_type = item.get("file_type", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_count": 0,
                }
            file_stats[filename]["chunk_count"] += 1

        documents = [DocumentInfo(**stats) for stats in file_stats.values()]
        return DocumentListResponse(documents=documents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")

# 查询单个上传任务的状态和进度
@router.get("/documents/upload/jobs/{job_id}", response_model=DocumentUploadJobResponse)
async def get_upload_job(job_id: str, _: User = Depends(require_admin)):
    job = upload_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="上传任务不存在或已过期")
    return DocumentUploadJobResponse(**job)

# 查询所有上传任务的状态和进度，按创建时间倒序返回
@router.get("/documents/upload/jobs", response_model=list[DocumentUploadJobResponse])
async def list_upload_jobs(_: User = Depends(require_admin)):
    jobs = upload_job_manager.list_jobs()
    jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return [DocumentUploadJobResponse(**job) for job in jobs]

# 查询单个删除任务的状态和进度
@router.get("/documents/delete/jobs/{job_id}", response_model=DocumentDeleteJobResponse)
async def get_delete_job(job_id: str, _: User = Depends(require_admin)):
    job = delete_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="删除任务不存在或已过期")
    return DocumentDeleteJobResponse(**job)
```


## 2.5 注册路由导出Schema

在 `backend/schemas/__init__.py` 导出本章结构
```python
from backend.schemas.auth import (
    AuthResponse,
    CurrentUserResponse,
    LoginRequest,
    RegisterRequest,
)
from backend.schemas.chat import (
    ChatRequest,
    ChatResponse,
    HitlResumeState,
    MessageInfo,
    PendingHitlState,
    RagTrace,
    RagSubTrace,
    RetrievedChunk,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
)
from backend.schemas.documents import (
    DocumentDeleteJobResponse,
    DocumentDeleteResponse,
    DocumentDeleteStartResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadJobResponse,
    DocumentUploadResponse,
    DocumentUploadStartResponse,
    UploadStepInfo,
)

__all__ = [
    "RegisterRequest",
    "LoginRequest",
    "AuthResponse",
    "CurrentUserResponse",
    "ChatRequest",
    "RetrievedChunk",
    "RagTrace",
    "RagSubTrace",
    "HitlResumeState",
    "PendingHitlState",
    "ChatResponse",
    "MessageInfo",
    "SessionMessagesResponse",
    "SessionInfo",
    "SessionListResponse",
    "SessionDeleteResponse",
    "DocumentInfo",
    "DocumentListResponse",
    "DocumentUploadResponse",
    "DocumentUploadStartResponse",
    "UploadStepInfo",
    "DocumentUploadJobResponse",
    "DocumentDeleteStartResponse",
    "DocumentDeleteJobResponse",
    "DocumentDeleteResponse",
]

```

`backend/api/router.py` 把 `documents_router` 接入第 8 模块（[[8_代码实现_API接口_会话层]]）已完成的 FastAPI 路由汇总
```python
from fastapi import APIRouter

from backend.api.routes.auth import router as auth_router
from backend.api.routes.chat import router as chat_router
from backend.api.routes.documents import router as documents_router
from backend.api.routes.sessions import router as sessions_router

router = APIRouter()
router.include_router(auth_router)
router.include_router(sessions_router)
router.include_router(chat_router)
router.include_router(documents_router)

```
# 3. 模块测试