---
title: 8_代码实现_API接口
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

- 已解决：存储、文档索引、检索、RAG Pipeline、工具、Agent 状态管理和对话编排。
- 当前：实现 API 接入，把已经能独立调用的业务函数变成 HTTP 接口。当前登录用户由后端识别，再传给会话与 Chat Service；前端不能自行指定别人的 user_id。这里的“接入层”沿用 [[1_项目设计]] 的五层划分。它负责请求、身份和响应。


## 1.3 模块流程设计

```text
HTTP 请求
    ↓
FastAPI → api/router.py → 具体路由
    ↓
请求结构校验 + Depends(get_current_user)
    ├── 从 Bearer 中取 JWT → 校验签名 / 过期 → 用 sub 查 User
    └── 文档操作额外 require_admin() → 查数据库中的实际角色
    ↓
auth：账号校验 / 创建账号 / 签发 Token
sessions：当前 username → ConversationStorage
chat：当前 username + session_id → 第 7 模块 Chat Service
documents：管理员 → 第 9 模块文档管理
    ↓
响应 Schema → JSON
或 StreamingResponse → SSE
```
这是依赖关系示意，不表示 FastAPI 的依赖校验与请求体校验严格按图中先后逐行执行。

## 1.4 文件结构设计

```text
backend/
├── app.py                    # 加载配置、装配应用、中间件和静态站点
├── api/
│   ├── router.py             # 最终汇总 auth / sessions / chat / documents
│   └── routes/
│       ├── auth.py           # 注册、登录、当前用户
│       ├── sessions.py       # 本人会话列表、消息和删除
│       └── chat.py           # 同步 JSON 和流式 SSE
├── infra/
│   └── auth.py               # 数据库依赖、密码、JWT、角色判断
└── schemas/
    ├── auth.py               # 本章新增认证结构
    ├── chat.py               # 复用第 6 模块，不重新定义
    └── __init__.py           # 增加本章结构的统一导出
```


## 1.5 API 契约

| 功能          | 方法与路径                           | 请求 / 依赖              | 响应                      | 核心调用                             |
| ----------- | ------------------------------- | -------------------- | ----------------------- | -------------------------------- |
| **认证类接口**   |                                 |                      |                         |                                  |
| 注册          | POST `/auth/register`           | RegisterRequest，无需登录 | AuthResponse            | resolve_role → 密码摘要 → User → JWT |
| 登录          | POST `/auth/login`              | LoginRequest，无需登录    | AuthResponse            | authenticate_user → JWT          |
| 获取当前用户信息    | GET `/auth/me`                  | 当前用户                 | CurrentUserResponse     | get_current_user                 |
| **会话管理类接口** |                                 |                      |                         |                                  |
| 获取用户会话列表    | GET `/sessions`                 | 当前用户                 | SessionListResponse     | list_session_infos               |
| 获取某个会话信息    | GET `/sessions/{session_id}`    | 当前用户                 | SessionMessagesResponse | get_session_messages             |
| 删除会话        | DELETE `/sessions/{session_id}` | 当前用户                 | SessionDeleteResponse   | delete_session                   |
| **对话类接口**   |                                 |                      |                         |                                  |
| 普通ai对话      | POST `/chat`                    | ChatRequest + 当前用户   | ChatResponse            | chat_with_agent                  |
| 流式ai对话      | POST `/chat/stream`             | ChatRequest + 当前用户   | text/event-stream       | chat_with_agent_stream           |

ChatRequest 只有 `message` 和可选 `session_id`；未传会话 ID 时回落到 `default_session`。原版没有 `message` 最小长度规则，不要把“字符串类型校验”写成“已经拒绝所有空白输入”。

> 表格中的「请求 / 依赖」可以理解为：**这个 API 正常执行需要哪些输入数据和前置条件，并不意味着这些内容全部由前端直接传递。** 「响应」表示后端返回给前端的数据。

# 2. 模块实现

实现顺序是：**请求结构 → 身份依赖 → 三组业务接口 → 应用装配**。接口需要先知道用户和数据形状，应用入口最后把这些已经可调用的模块连接起来。

## 2.1 定义前后端交互数据结构
### 2.1.1 认证数据结构

文件：`backend/schemas/auth.py`。
作用：负责用户注册、登录和身份信息交互。

| 类                     | 作用 / 字段                                                 |
| --------------------- | ------------------------------------------------------- |
| `RegisterRequest`     | 注册需要输入：username / password，及可选 role / admin_code。       |
| `LoginRequest`        | 登录输入：接收 username / password。                            |
| `AuthResponse`        | 注册和登录输出：返回 access_token / token_type / username / role。 |
| `CurrentUserResponse` | 规定后端返回当前登录用户的身份信息：返回数据库 username / role。                |

```python
from typing import Optional

from pydantic import BaseModel


# 1. 前端请求注册时的输入
class RegisterRequest(BaseModel):
    username: str
    password: str
    role: Optional[str] = "user"  #用户类型，普通用户/管理员
    admin_code: Optional[str] = None #邀请码

# 2. 前端请求登录时的输入
class LoginRequest(BaseModel):
    username: str
    password: str

# 3. 注册或登录后 后端返回给前端的响应数据
class AuthResponse(BaseModel):
    access_token: str #JWT 身份令牌，前端后续请求需要携带
    token_type: str = "bearer" # Token 类型，默认 Bearer
    username: str
    role: str

# 4. 当前用户响应数据结构：定义后端查询当前登录用户时返回给前端的数据
class CurrentUserResponse(BaseModel):
    username: str
    role: str
```

> 这些结构继承普通 BaseModel；它们本身没有新增密码强度、用户名长度等约束。注册函数另外负责去空白、空值和重名检查。后续可以优化???

### 2.1.2 聊天与会话数据结构
文件：`backend/schemas/chat.py`
作用：负责 AI 对话和历史会话的数据交互。
> 在 [[6_代码实现_Agent 状态管理]] 中定义过。


## 2.2 身份与权限依赖

文件：`backend/infra/auth.py`。
作用：实现 API 接口共用的基础能力，包括数据库会话管理、密码加密、JWT 身份认证和用户权限判断。这些函数不是独立的前端 API，而是为后续接口提供底层支持。

### 2.2.1 数据库会话与密码管理

每次接口依赖拿一个数据库 Session，结束后关闭。User 中保存密码摘要而不是明文，摘要包含算法、轮数、盐和结果，校验时才能重复计算。

| 函数 | 主要职责 |
| --- | --- |
| `get_db()` | 提供单次依赖数据库会话 |
| `get_password_hash()` | 生成 PBKDF2 密码摘要 |
| `verify_password()` | 校验当前与旧格式密码 |

**`get_db()`：提供单次依赖数据库会话**

1. 创建 SessionLocal 并交给接口；请求结束时关闭。

**`get_password_hash()`：生成 PBKDF2 密码摘要**

1. 生成随机盐，按配置轮数计算 PBKDF2-SHA256。
2. 编码轮数、盐和摘要，组成可存入 User 的字符串。

**`verify_password()`：校验当前与旧格式密码**

1. 识别 PBKDF2 格式，取盐和轮数重新计算并恒定时间比较。
2. 旧 bcrypt 格式尝试 passlib 兼容校验；格式错误则失败。

```python
import os
import base64
import hashlib
import hmac
from datetime import datetime, timedelta, timezone

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session

from backend.infra.database import SessionLocal
from backend.db.models import User

SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change-this-secret")
ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))
ADMIN_INVITE_CODE = os.getenv("ADMIN_INVITE_CODE", "")
PBKDF2_ROUNDS = int(os.getenv("PASSWORD_PBKDF2_ROUNDS", "310000")) #密码加密迭代次数

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# 为接口提供数据库 Session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# 对用户密码进行 PBKDF2 加密摘要
def get_password_hash(password: str) -> str:
    '''
    注册时使用，把明文密码转换成不可逆的密码摘要，存入数据库。
    PBKDF2 + SHA256 + 随机盐（Salt）。
    '''
    if not password:
        raise ValueError("password is required")

    # 1. 生成随机盐
    # 生成 16 字节的随机数据，这个随机数据就是 Salt（盐），每次注册都会生成新的随机盐。
    salt = os.urandom(16)
    # 2. 使用 PBKDF2 算法对密码进行哈希计算
    digest = hashlib.pbkdf2_hmac(
        "sha256", # 使用 SHA256 作为内部哈希算法
        password.encode("utf-8"), #将明文密码转换为字节
        salt,
        PBKDF2_ROUNDS, #迭代次数，默认 310000
    )
    # 3. base64编码
    # 因为 salt 和 digest 原本都是二进制字节数据，不适合直接拼接到普通字符串中。
    # Base64 将它们转换成可存储的 ASCII 字符串。
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    # 4. 拼接成最终的密码摘要字符串
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt_b64}${digest_b64}"

# 校验用户提交的密码是否正确
def verify_password(plain_password: str, password_hash: str) -> bool:
    '''
    登录时使用，把用户输入的密码重新计算，与数据库中的密码摘要进行比较。
    plain_password: 用户输入的明文密码
    password_hash: 数据库中存储的密码摘要
    '''
    if not plain_password or not password_hash:
        return False

    # New format: pbkdf2_sha256$<rounds>$<salt_b64>$<digest_b64>
    if password_hash.startswith("pbkdf2_sha256$"):
        try:
            _, rounds, salt_b64, digest_b64 = password_hash.split("$", 3)
            #  base64解码
            salt = base64.b64decode(salt_b64.encode("ascii"))
            expected = base64.b64decode(digest_b64.encode("ascii"))
            calculated = hashlib.pbkdf2_hmac(
                "sha256",
                plain_password.encode("utf-8"),
                salt,
                int(rounds),
            )
            return hmac.compare_digest(calculated, expected)
        except Exception:
            return False

    # Backward compatibility for legacy passlib/bcrypt hashes.
    # 兼容旧版本使用 Passlib/Bcrypt 加密的用户密码，避免系统升级密码加密算法后，老用户无法登录。
    if password_hash.startswith("$2") or password_hash.startswith("$bcrypt"):
        try:
            from passlib.context import CryptContext

            legacy_context = CryptContext(schemes=["bcrypt_sha256", "bcrypt"], deprecated="auto")
            return legacy_context.verify(plain_password, password_hash)
        except Exception:
            return False

    return False
```



### 2.2.2 JWT 身份认证

| 函数 | 主要职责 |
| --- | --- |
| `create_access_token()` | 签发登录令牌 |
| `authenticate_user()` | 按用户名和密码查验账号 |
| `get_current_user()` | 验证令牌并加载真实用户 |

**`create_access_token()`：签发登录令牌**

1. 写入用户名 sub、role 和到期时间 exp，按配置算法签名。

**`authenticate_user()`：按用户名和密码查验账号**

1. 查 User，调用 verify_password()；任一失败则认证失败。

**`get_current_user()`：验证令牌并加载真实用户**

1. 解码 JWT 并取 sub；无效、过期或缺少身份则 401。
2. 按 sub 查 User，不存在则 401；后续使用数据库用户。

```python
# 生成 JWT 访问令牌
def create_access_token(username: str, role: str) -> str:
    '''
    用户注册或登录成功后，生成一个 JWT（JSON Web Token）身份令牌，返回给前端。前端以后访问需要登录的 API 时，携带这个 Token，后端就能识别用户身份
    '''
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": username,
        "role": role,
        "exp": expire,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

# 用户认证
def authenticate_user(db: Session, username: str, password: str) -> User | None:
    '''
    根据用户提交的用户名和密码，在数据库中查找用户并验证密码。验证成功返回 User 对象，失败返回 None。是登录流程中的核心身份验证函数。
    '''
    user = db.query(User).filter(User.username == username).first()
    if not user:
        return None
    if not verify_password(password, user.password_hash):
        return None
    return user

# 获取当前登录用户
def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    '''
    从前端请求中提取 JWT Token，验证 Token 是否有效，然后根据 Token 中的用户名查询数据库，获取当前登录用户的完整信息。
    '''
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="无效或过期的认证令牌",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise credentials_exception
    return user
```

依赖链：`OAuth2PasswordBearer` 提取请求头 Token → `get_current_user()` 解码 → 用 `sub` 查 User。JWT 带 role，但后续权限检查读取的是**数据库 User.role**，并非只信令牌中的旧角色。

### 2.2.3 注册角色与管理员检查

| 函数 | 主要职责 |
| --- | --- |
| `resolve_role()` | 决定注册角色 |
| `require_admin()` | 限制管理员操作 |

**`resolve_role()`：决定注册角色**

1. 普通请求统一为 user。
2. 仅配置了邀请码且输入匹配时允许 admin，否则 403。

**`require_admin()`：限制管理员操作**

1. 依赖 get_current_user()取当前用户，检查数据库 role；非 admin 则 403。

```python
# 决定用户注册时的角色
def resolve_role(requested_role: str | None, admin_code: str | None) -> str:
    role = (requested_role or "user").strip().lower()
    if role != "admin":
        return "user"
    if ADMIN_INVITE_CODE and admin_code == ADMIN_INVITE_CODE:
        return "admin"
    raise HTTPException(status_code=403, detail="管理员邀请码错误")

# 检查当前用户是否为管理员
def require_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="管理员权限不足")
    return current_user
```

`resolve_role()` 是注册时决定可授予什么角色；`require_admin()` 是操作接口时检查已经登录的用户。这两个时间点不同。邀请码未配置时，不能通过提交 `role=admin` 自行获得管理员身份。

## 2.3 接口实现
### 2.3.1 认证类接口

文件：`backend/api/routes/auth.py`。
功能：

| 功能       | 方法与路径                 | 请求 / 依赖              | 响应                  | 核心函数         |
| -------- | --------------------- | -------------------- | ------------------- | ------------ |
| 注册       | POST `/auth/register` | RegisterRequest，无需登录 | AuthResponse        | `register()` |
| 登录       | POST `/auth/login`    | LoginRequest，无需登录    | AuthResponse        | `login()`    |
| 获取当前用户信息 | GET `/auth/me`        | 当前用户                 | CurrentUserResponse | `me()`       |



**`register()`：注册账号并签发令牌**

1. 去除用户名和密码两端空白，拒绝空值和重名。
2. resolve_role() 决定角色，哈希密码并提交 User。
3. 签发 JWT，返回 AuthResponse。
> 注册需要向后端提交数据，后端接收数据、验证密码、创建 User 并保存到数据库。本质上是创建资源，因此使用 POST。

**`login()`：登录并签发令牌**

1. 校验账号密码，失败返回 401。
2. 为数据库中的账号和角色签发 JWT。
> 登录虽然不一定修改数据库，但它需要提交账号密码，并触发身份验证和 JWT Token 签发。这里使用 POST 还有一个重要原因：避免把密码放在 URL 查询参数中，降低密码泄露到浏览器历史、服务器访问日志等位置的风险。

**`me()`：读取当前身份**

1. 依赖 get_current_user()，返回用户名和实际角色。
> 不会创建、修改或删除用户数据，因此使用 GET

```python
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.db.models import User
from backend.infra.auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    get_db,
    get_password_hash,
    resolve_role,
)
from backend.schemas import AuthResponse, CurrentUserResponse, LoginRequest, RegisterRequest

router = APIRouter(tags=["auth"])


@router.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db: Session = Depends(get_db)):
    username = (request.username or "").strip()
    password = (request.password or "").strip()
    if not username or not password:
        raise HTTPException(status_code=400, detail="用户名和密码不能为空")

    exists = db.query(User).filter(User.username == username).first()
    if exists:
        raise HTTPException(status_code=409, detail="用户名已存在")

    role = resolve_role(request.role, request.admin_code)
    user = User(username=username, password_hash=get_password_hash(password), role=role)
    db.add(user)
    db.commit()

    token = create_access_token(username=username, role=role)
    return AuthResponse(access_token=token, username=username, role=role)


@router.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = create_access_token(username=user.username, role=user.role)
    return AuthResponse(access_token=token, username=user.username, role=user.role)


@router.get("/auth/me", response_model=CurrentUserResponse)
async def me(current_user: User = Depends(get_current_user)): #Depends(get_current_user) 是 FastAPI 的依赖注入机制，它会在请求到达时自动调用 get_current_user 函数，获取当前登录用户的 User 对象，并将其传递给 me 函数的 current_user 参数。 而get_current_user 里面的参数也是通过 Depends 来获取参数的。  可以理解为一个依赖触发与自动赋值机制
    '''
    获取当前登录用户的信息。前端可以调用这个接口来获取当前用户的用户名和角色。
    '''
    return CurrentUserResponse(username=current_user.username, role=current_user.role)

```

这里注册和登录接收的是 **JSON 请求体**。`OAuth2PasswordBearer(tokenUrl="/auth/login")` 只负责声明和提取 Bearer，不会把 JSON 登录接口变成 OAuth2 表单接口；验收优先使用下面的 curl，避免直接按 Swagger 的密码表单提交而出现 422。

### 2.3.2 会话管理类接口

文件：`backend/api/routes/sessions.py`。
功能：

|功能|方法与路径|请求 / 依赖|响应|核心函数|
|---|---|---|---|---|
|获取用户会话列表|GET `/sessions`|当前用户|SessionListResponse|`list_sessions()`|
|获取某个会话信息|GET `/sessions/{session_id}`|当前用户|SessionMessagesResponse|`get_session_messages()`|
|删除会话|DELETE `/sessions/{session_id}`|当前用户|SessionDeleteResponse|`delete_session()`|

**`get_session_messages()`：读取本人的历史消息**

1. 调用 storage.get_session_messages()。
2. 把消息正文、时间和 rag_trace 组装为响应。

**`list_sessions()`：读取本人的会话列表**

1. 调用 storage.list_session_infos() 并构造 SessionInfo。
2. 按 updated_at 倒序排列后返回。

**`delete_session()`：删除本人的会话**

1. 调用 storage.delete_session()；未找到则 404。
2. 成功返回 session_id 与提示，保留已有 HTTPException。

```python
from fastapi import APIRouter, Depends, HTTPException

from backend.chat.storage import storage
from backend.db.models import User
from backend.infra.auth import get_current_user
from backend.schemas import (
    MessageInfo,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
)

router = APIRouter(tags=["sessions"])

# 读取本人的历史消息
@router.get("/sessions/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(session_id: str, current_user: User = Depends(get_current_user)):
    try:
        messages = [
            MessageInfo(
                type=msg["type"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                rag_trace=msg.get("rag_trace"),
            )
            for msg in storage.get_session_messages(current_user.username, session_id)
        ]
        return SessionMessagesResponse(messages=messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 读取本人的会话列表
@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(current_user: User = Depends(get_current_user)):
    try:
        sessions = [SessionInfo(**item) for item in storage.list_session_infos(current_user.username)]
        sessions.sort(key=lambda x: x.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# 删除本人的某个会话
@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str, current_user: User = Depends(get_current_user)):
    try:
        deleted = storage.delete_session(current_user.username, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="成功删除会话")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

所有 Storage 调用的第一个参数都来自 `current_user.username`。同样的 session_id 在两个用户下是两份不同记录。读取不存在会话时原版可返回空消息列表；删除不存在会话才明确返回 404。

### 2.3.3 聊天接口

文件：`backend/api/routes/chat.py`。
功能：

| 功能       | 方法与路径               | 请求 / 依赖            | 响应                | 核心函数                       |
| -------- | ------------------- | ------------------ | ----------------- | -------------------------- |
| 普通 AI 对话 | POST `/chat`        | ChatRequest + 当前用户 | ChatResponse      | `chat_with_agent()`        |
| 流式 AI 对话 | POST `/chat/stream` | ChatRequest + 当前用户 | text/event-stream | `chat_with_agent_stream()` |

> 为什么使用 POST？因为这里需要提交聊天内容，并触发一次 Agent 对话。
#### 1）同步入口

**`chat_endpoint()`：同步聊天 HTTP 入口**

1. 取 session_id，使用当前用户 username 调用第 7 模块。
2. 将服务结果装入 ChatResponse。
3. 解析上游错误码并转换 HTTPException；其余异常为 500。

```python
import json
import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from backend.chat import chat_with_agent, chat_with_agent_stream
from backend.db.models import User
from backend.infra.auth import get_current_user
from backend.schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])

# 同步聊天接口
@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, current_user: User = Depends(get_current_user)):
    try:
        session_id = request.session_id or "default_session"
        resp = chat_with_agent(request.message, current_user.username, session_id)
        if isinstance(resp, dict):
            return ChatResponse(**resp)
        return ChatResponse(response=resp)
    except Exception as e:
        message = str(e)
        match = re.search(r"Error code:\s*(\d{3})", message)
        if match:
            code = int(match.group(1))
            if code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "上游模型服务触发限流/额度限制（429）。请检查账号额度/模型状态。\n"
                        f"原始错误：{message}"
                    ),
                )
            if code in (401, 403):
                raise HTTPException(status_code=code, detail=message)
            raise HTTPException(status_code=code, detail=message)
        raise HTTPException(status_code=500, detail=message)

```

这里直接调用同步 `chat_with_agent()`，虽然外层路由用了 async，原版也没有显式把整个同步入口放进线程池。这里只解释实际实现，不把它写成已经完成高并发优化。

#### 2）流式入口

| 函数 | 主要职责 |
| --- | --- |
| `chat_stream_endpoint()` | 流式聊天 HTTP 入口 |
| `chat_stream_endpoint.event_generator()` | 转发 SSE 事件 |

**`chat_stream_endpoint()`：流式聊天 HTTP 入口**

1. 建立 event_generator() 转发服务产生的 SSE。
2. 返回 StreamingResponse，设置事件类型和禁止缓存 / 缓冲头。

**`chat_stream_endpoint.event_generator()`：转发 SSE 事件**

1. 用当前用户和会话逐条转发 chat_with_agent_stream()。
2. 流内异常改发 type=error 事件，不再更改已发出的 HTTP 状态。
3. 该函数yield的所有内容就是sse消息

```python
# 流式聊天接口
@router.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest, current_user: User = Depends(get_current_user)):
    async def event_generator():
        try:
            session_id = request.session_id or "default_session"
            async for chunk in chat_with_agent_stream(
                request.message,
                current_user.username,
                session_id,
            ):
                yield chunk
        except Exception as e:
            error_data = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse( # 流式响应，返回一个可迭代的生成器，前端可以逐步接收数据流
        event_generator(), # 该函数调用后yield的所有内容就是 SSE 的数据流
        media_type="text/event-stream", # 指定响应类型为 Server-Sent Events (SSE)，前端可以使用 EventSource 接口接收数据流
        headers={ # http相应头，用于控制流式响应的缓存、连接和数据缓冲行为。
            "Cache-Control": "no-cache, no-store, must-revalidate", # 不希望浏览器或代理缓存旧的对话内容
            "Connection": "keep-alive", #希望保持 HTTP 连接，不要每发送一段数据就关闭连接。
            "X-Accel-Buffering": "no", # 如果 Nginx 开启了响应缓冲，可能会先把这些数据暂存在缓冲区，积累到一定程度再发送给前端。结果就是：后端明明在不断 yield，前端却不能实时看到内容。 因此这里关掉nginx缓冲
        },
    )

```

yield的内容包括：

| data 中的类型 / 标记 | 内容                   | 前端如何使用        |
| -------------- | -------------------- | ------------- |
| rag_step       | step：阶段、说明、时间与可选子题分组 | 更新运行过程        |
| content        | content：文本增量         | 追加回答          |
| trace          | rag_trace：结构化轨迹      | 保存证据和评分       |
| hitl_request   | hitl：追问、选项和状态        | 切到补充交互        |
| session_title  | title / session_id   | 替换临时标题        |
| error          | content：错误说明         | 显示流内错误        |
| `[DONE]`       | 非 JSON 的结束标记         | 不能按普通 JSON 解析 |

响应使用 `text/event-stream`，加 `Cache-Control`、`Connection` 和 `X-Accel-Buffering: no`。流已经开始后的异常只能发 error 事件，不能再把已发送的 HTTP 200 变成 500；这个外层异常分支也没有额外补发 `[DONE]`。

## 2.4 路由装配
文件：`backend/api/router.py`
作用：汇总业务路由，将接口功能汇总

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

## 2.5 应用初始化

文件：`backend/app.py`。
作用：把汇总路由挂到应用，再最后挂静态目录，避免根路径静态服务先截走 API。

**`create_app()`：创建并装配 FastAPI 应用**

1. 创建应用，注册启动时初始化数据库。
2. 安装 CORS 与静态响应禁止缓存中间件。
3. 挂接业务路由；存在 frontend/dist 时最后挂载静态站点。

**`create_app._startup_init_db()`：启动时建表**

1. 应用启动时调用第 1 模块 init_db()。

**`create_app._no_cache()`：控制静态资源缓存**

1. 先执行下游请求。
2. 对根路径或 HTML / JS / CSS 响应补禁止缓存头。

```python
import os
import sys
from pathlib import Path

# 支持 `python backend/app.py` 与 `uvicorn backend.app:app` 两种启动方式
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend.env import PROJECT_ROOT, load_env

load_env()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.router import router
from backend.infra.database import init_db

FRONTEND_DIR = PROJECT_ROOT / "frontend" / "dist"


def create_app() -> FastAPI:
    # 1. 创建 FastAPI 应用实例
    app = FastAPI(title="Cute Cat Bot API")

    # 2. 注册事件处理器, 在应用启动时初始化数据库
    @app.on_event("startup")
    async def _startup_init_db():
        init_db()

    # 3. 注册中间件
    app.add_middleware(
        # CORS 跨域资源共享中间件（CORSMiddleware），作用是允许前端和后端部署在不同域名或端口时，浏览器能够正常进行 HTTP 通信。
        CORSMiddleware,
        allow_origins=["*"], # 允许哪些前端源访问, 也可以指定具体的域名或端口，如 ["http://localhost:3000"]，这里使用 "*" 表示允许所有源访问。
        allow_credentials=True, # 是否允许携带凭证
        allow_methods=["*"], # 允许哪些 HTTP 方法
        allow_headers=["*"], # 允许前端携带哪些请求头
    )

    @app.middleware("http")
    async def _no_cache(request, call_next):
        # HTTP 中间件（Middleware），作用是：禁止浏览器缓存首页及 HTML、JS、CSS 等前端静态资源，确保用户访问时尽可能获取最新版本。
        response = await call_next(request)
        path = request.url.path or ""
        if path == "/" or path.endswith((".html", ".js", ".css")):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    # 4. 注册路由
    app.include_router(router)

    if FRONTEND_DIR.exists(): # 判断前端目录是否存在，如果存在则将其挂载为静态文件目录，允许访问前端资源。
        # 挂载子应用， 将静态文件服务挂载到网站根路径，给这个挂载的静态文件应用命名为 static
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8000)))

```



# 3. 模块测试

## 3.1 启动

下面命令从项目根目录运行，使用第 0 / 1 篇准备的 Python 环境、配置和基础服务。命令示例按 Linux / WSL shell 编写；Windows 用对应终端执行 curl.exe。
```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

访问 `http://127.0.0.1:8000/docs` 应能看到已注册接口。若未做前端构建，根路径没有页面不影响 API 验收；前端构建和最终挂载在第 13 篇完成。

