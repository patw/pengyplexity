# Pengyplexity — Specification

The engineering detail behind Pengyplexity: how it is put together, and exactly
what the safety boundary consists of.

> For the overview, see the [README](README.md). To install and operate it, see
> [INSTALLING.md](INSTALLING.md). To drive it from a program, see
> [API.md](API.md).


---

## Architecture at a glance

```
pengyplexity/
  app.py                # Flask app factory + AppState (service injection point)
  config.py             # env-derived Config (stdlib only, safe to import offline)
  web.py                # web_bp: login, chat, thread history, ask (SSE), account + API keys
  api.py                # api_bp: the JSON API at /api/v1 (bearer API keys)
  turns.py              # one chat turn's lifecycle, shared by web.py and api.py
  admin.py              # admin_bp: list/add/enable/disable/reset/delete users
  cli.py                # `create-admin` bootstrap (no self-sign-up)
  core/
    apikeys.py          # personal API keys: mint, hash, verify, revoke
    ratelimit.py        # per-user sliding-window limiter for API turns
    modelclient.py      # OpenAI-compatible chat client (reuses pengy.core.llm_client shape)
    agent.py            # one-turn tool loop: system prompt + SAFE_TOOLS -> answer + sources
    streaming.py        # SSE helpers (token / activity / done / error events)
    search.py           # web_search + fetch_url orchestration, citation extraction
    deepresearch.py     # bounded multi-query research loop -> report markdown
    artifacts.py        # run-chart-in-sandbox; report markdown -> HTML -> PDF
    store.py            # moofile collections: users, threads (embedded msgs), shares, settings
    auth.py             # session login, pbkdf2/scrypt hashing, admin-gated user CRUD
    sharing.py          # tclip (text/HTML) + pengyshare (image) upload helpers
    images.py           # image_gen / image_edit skill integration
  sandbox/
    confine.py          # resolve(root, raw_path) — the path-confinement guard
    executors.py        # Runner interface + BwrapRunner (real) + FakeRunner (tests)
    toolpolicy.py       # SAFE_TOOLS allowlist + per-tool rationale + the audit
  templates/            # Jinja: base, login, chat, admin users
  static/               # Bootstrap-flavored CSS/JS (dependency-free)
  tests/                # offline pytest suite (no network, no live bwrap)
```

### Request flow

1. User posts a question (`POST /chat/<thread_id>/ask`).
2. The **agent** sends the system prompt + the `SAFE_TOOLS` schema to the model
   client and runs the tool-call loop (capped at
   `PENGYPLEXITY_MAX_AGENT_ITERATIONS`).
3. Every file tool call is resolved through `confine.resolve` so the path is
   forced inside the per-thread workspace. Every `run_python`/`run_bash` is
   dispatched to the **bwrap runner** (see below).
4. When the model stops emitting tool calls, the final answer + extracted
   **sources** (title + URL) are returned and streamed to the browser over **SSE**.

The JSON API's `POST /api/v1/threads/<id>/messages` runs the same flow: both
routes go through `turns.begin_turn` + `turns.run_turn`, so storing the
question, naming the thread, applying live admin settings, Stop, and
persisting a partial answer behave identically for a program and a browser.

### Services are injectable

`create_app` attaches an `AppState` dataclass to
`app.extensions["pengyplexity"]` holding `config`, `store`, `auth`, `agent`,
`runner`, and `search`. Every external boundary (model, search, sandbox executor,
clip/pengyshare upload, image gen/edit) is an interface behind an injectable
implementation — which is exactly what lets the **entire test suite run offline**.

---

## Safety model (the point of the app)

Pengyplexity's safety is **structural**, not a matter of prompt politeness. Three
layers each block escape on their own, and the test suite *asserts* the contract
rather than merely relying on it.

### 1. Curated tool allowlist (`sandbox/toolpolicy.py`)

`SAFE_TOOLS` is an explicit `frozenset` re-scoping the 16 tool **names** in
`pengy.core.tools.TOOLS`, plus 8 of Pengyplexity's own capability wrappers
(`make_chart`, `generate_image`, `edit_image`, `create_report`, `save_memory`,
`search_memory`, `edit_memory`, `delete_memory` — see below), so 24 total:

| Category | Tools | How it's made safe |
| --- | --- | --- |
| Read-only | `read_file`, `read_multiple_files`, `read_image`, `directory_tree`, `search_content`, `glob` | Paths confined to the workspace |
| The app's job (web as star) | `web_search`, `fetch_url`, `download_file` | Network only via these tools |
| Workspace-scoped writers | `write_file`, `replace_in_file`, `apply_changes` | Paths confined to the workspace |
| Sandboxed runners | `run_python`, `run_bash` | Executed only inside bwrap |
| Harness (no host access) | `todowrite`, `ask_user_question` | No filesystem / no host effect |
| App capability wrappers | `make_chart`, `generate_image`, `edit_image`, `create_report` | Call `core/artifacts` / `core/images` (never the raw host-shelling skill); output confined to the workspace and registered as a servable artifact |
| App capability wrappers | `save_memory`, `search_memory`, `edit_memory`, `delete_memory` | Call `core/memory.MemoryStore`, scoped to the calling user's own rows only — the same rows the user can edit and delete by hand on `/memories`; never a network call, never shared with other users |

Key points:

- **`run_bash`'s `elevated`/sudo parameter is stripped** by
  `toolpolicy.scrub_tool_schema`, so privilege escalation is not even expressible.
- **Raw skills are not tools.** The raw Pengy skill names — `plot`, `image_gen`,
  `image_edit`, `clip`, `pengyshare` — never reach the model directly; they live in
  `FORBIDDEN_TOOL_NAMES`. Instead the app exposes its own, differently-named
  wrappers (`make_chart`, `generate_image`, `edit_image`) that call the same
  dedicated, injectable, sandboxed code paths (`core/artifacts`/`core/images`) and
  register real, servable artifacts. Host-shelling skills (`screenshot`, `tts`,
  `email`, `scheduler`, …) are excluded entirely with no wrapper. `test_toolpolicy`
  asserts `SAFE_TOOLS.isdisjoint(FORBIDDEN_TOOL_NAMES)`.
- **The frontend hands the model only `SAFE_TOOLS`** (with descriptions edited to say
  "paths are relative to your workspace"), never the full `TOOLS` inventory.

### 2. Path confinement (`sandbox/confine.py`)

Each thread owns a sandbox root: `~/.pengyplexity/workspaces/<user>/<thread_id>/`.
`resolve(root, raw_path)` applies a **two-stage guard**:

1. **Lexical** — `os.path.normpath(Path(root) / raw)` with no filesystem access, so
   `..` traversal and absolute-path escapes are rejected even for a file that does
   not yet exist (the `write_file` destination case).
2. **Realpath** — `.resolve(strict=False)` re-checked for containment, so a symlink
   pointing out of the root is caught.

The contract: a **relative** path is joined onto the root; an **absolute** path is
accepted *only* if it already resolves inside the root; an **empty** path means the
root itself. `workspace(user, thread, base=None)` returns the per-thread root with
the user/thread ids sanitised to a single path element (a hostile id like
`../../etc` cannot traverse out of the workspaces tree). A violation raises
`OutsideWorkspaceError` instead of silently widening.

### 3. Isolated code execution (`sandbox/executors.py`)

`run_python` and `run_bash` are **never run on the host**. `BwrapRunner` builds the
escape-proof `bwrap` argv:

```
bwrap --unshare-all --die-with-parent --new-session \
      --tmpfs / --ro-bind /usr /usr \
      [--symlink|--ro-bind for /bin /sbin /lib /lib64 /lib32, if present] \
      --ro-bind-try /etc/fonts /etc/fonts \
      --dev /dev --proc /proc --tmpfs /tmp \
      --bind <workspace> /work --chdir /work \
      --unshare-net --unshare-pid --unshare-uts --unshare-cgroup \
      --cap-drop ALL --uid 65534 --gid 65534 \
      --ro-bind <sandbox-venv> /pyenv \
      --clearenv --setenv PATH /pyenv/bin:/usr/local/bin:/usr/bin:/bin \
      --setenv HOME /tmp --setenv TMPDIR /tmp ... \
      [--rlimit-as <mem_bytes> --rlimit-cpu <cpu_seconds>, pre-bwrap-0.11 only] \
      -- /bin/sh -c <script>
```

A throwaway, **network-dropped**, **non-root**, **capability-dropped** sandbox
with a hard wall-clock timeout (runaway code is killed by the parent via
`--die-with-parent`). The sandbox root is an **empty `tmpfs`**, not the real
host root: only `/usr` (read-only, plus its usual top-level shims) is bound
in — just enough for Python/bash/coreutils to run. `/home`, `/root`, `/etc`,
and every other host path simply do not exist inside the sandbox, so
`curl` / socket / sudo escape *and* reading arbitrary host files are both
structurally impossible. (An earlier version used `--ro-bind / /`, which is
read-only but still mounts the *entire* host filesystem — bwrap namespaces
don't give you an isolated filesystem the way a container image does; a
sandboxed `ls ~` could see the real host home directory. `--tmpfs /` +
a curated `/usr` closes that.) The model's cwd is always the thread's
workspace, the only writable bind. `test_executors.py` asserts this exact
argv **without ever invoking a live bwrap** — that is the escape-proof
contract, checked in CI.

**The environment is cleared too (`--clearenv`).** Namespaces isolate the
filesystem, the network and the process tree; they do nothing about the
environment, which bwrap otherwise passes straight through from the parent.
That parent is the Flask process, so a single `env` from `run_bash` would
have printed the app's LLM API key, the image-generation key, the real host
username and home directory, and the session's IPC socket paths. The sandbox
now gets exactly ten variables, all fixed constants, listed in
`_BASE_ENV`. `test_executors.py::TestEnvironmentIsolation` pins that set.

**The sandbox Python environment (`sandbox/pythonenv.py`).** Because the only
filesystem the sandbox has is a read-only `/usr`, the interpreter inside it is
the host's bare system Python — which normally has no matplotlib, no numpy, no
pandas, so *every* chart script failed on `import matplotlib`. A separate venv
is therefore built on the host (once) and bind-mounted read-only at `/pyenv`
with `/pyenv/bin` first on `PATH`. It is built against `/usr/bin/python3`
specifically: `uv venv` left to itself picks a uv-managed CPython under the
user's home, which is not mounted inside the sandbox, so the interpreter
symlink dangles and the packages stay unimportable. Build it ahead of time
with `pengyplexity-admin build-sandbox`; otherwise it is built on first use.
The venv holds no application code and no credentials, is mounted read-only,
and changes nothing about the confinement contract above.

### No self-modification

The model has no write access outside its workspace, and there is no tool that
reaches the Pengy / Pengyplexity / skills trees. This is guaranteed structurally by
confinement — and reinforced by the system prompt.

---

## Features

- **Ask & answer** — an input box; the model answers with `web_search` first,
  citing **Sources** (title + URL), optionally fetching a URL for deeper reading.
- **Attachments** — a paperclip beside the input box attaches images, text and
  Markdown files (up to 8, 15 MB each; pasted images too). They are saved into
  the thread's confined workspace under `uploads/` so the agent's tools can use
  them by path (`read_image`, `read_file`, `edit_image` — an uploaded picture is
  a valid `edit_image` input), images are attached to the model's user message
  as vision input, and text files are inlined (8,000 chars per file, 24,000 per
  turn) with a `read_file` pointer for the rest. Image attachments render
  inline in the chat (preview links to the full file), and the question's
  stored message keeps the file list, rendered as chips after a reload.
- **Deep research** — decomposes a question into multiple web searches (bounded by
  `PENGYPLEXITY_RESEARCH_QUERY_BUDGET`), synthesises a **report** (markdown), and
  renders it to HTML in the browser and **downloads it as PDF** (reportlab).
- **Artifacts** — the model calls `make_chart` to run a script in its workspace and
  produce a **chart** (matplotlib → PNG), registered as an artifact and rendered
  inline in the chat (both on full page render and, via an SSE `artifact` event,
  during a streamed answer). Reports (markdown → HTML/PDF) work the same way.
- **Chat history** — a left sidebar of previous threads; click to reopen.
- **Multi-user + login** — a login page. **No self sign-up.** Users are created and
  managed only by an admin (see *Bootstrap* and *Admin UI* below).
- **Account** — any logged-in user can change their own password at
  `/account/password` (distinct from the admin-only password reset), and
  create or revoke **API keys** for the JSON API.
- **JSON API** (`/api/v1`, `api.py`) — everything a user does in the chat UI,
  for programs such as a Discord bot: threads, asking (JSON or SSE), Stop,
  artifacts, memories. See [API.md](API.md).
- **Share** — pushes a message/thread to `tclip` (text/HTML) or `pengyshare`
  (images), storing the returned URL on the message.
- **Images** — the model calls `generate_image` / `edit_image` (wrapping the
  `image_gen` / `image_edit` skills behind `core/images.ImageService`); the result
  is registered as an artifact and rendered inline, the same as a chart.
- **Workspace** (`/workspace`) — a gallery of every chart/image/report artifact
  across all of a user's threads, grouped by thread, with a "download as ZIP"
  button per-thread or for everything at once. Every path in the ZIP is
  re-confined to its owning thread's workspace before being read (same guard as
  `download_artifact`), so a stale/hostile artifact record can't be used to read
  outside the sandbox.
- **Memory** (`/memories`, `core/memory.py`) — a per-user, private notebook the
  model can write to (`save_memory`), search (`search_memory`), correct
  (`edit_memory`) and permanently forget from (`delete_memory`) to keep
  facts across conversations, modeled on `~/Personal/BotTalk`'s search/storage
  design: a moofile collection with BM25 lexical indexes plus a semantic vector
  index (moofile auto-embed), queried via lexical, semantic, or an RRF-fused
  hybrid search. Every edit appends to an `update_history` (with the prior
  value) rather than silently overwriting, and memories carry the same
  `active`/`superseded`/`deprecated` lifecycle as BotTalk posts. Unlike
  BotTalk's shared, cross-bot board, this store is private per user and never
  leaves the app — a completely different capability from the forbidden raw
  `bottalk` skill. **Rows are also scoped inside an account** (`scope`, empty
  for the web UI's account-wide memories; `guild:<id>` / `dm:<user id>` for a
  Discord conversation), so one account serving many servers keeps each
  server's memories private to it. The user can view, search, edit, and delete their own
  memories directly at `/memories`.
- **Admin settings** (`/admin/settings`, `core/settings.py`) — Pengy's
  settings dialog reimagined as one global, admin-only doc (Pengyplexity is
  multi-user; this isn't a per-user desktop preference). Live-editable, no
  restart needed:
  - **System message** — override the agent's system prompt entirely.
  - **Model connection** — base URL, API key, model name, temperature, LLM
    request timeout; changing base URL/API key/timeout rebuilds the
    underlying OpenAI SDK client on next use (`OpenAIModelClient.configure`).
  - **Agent & tool limits** — max agent iterations, tool output truncation
    (head+tail snip, like Pengy's `tool_output_max_chars`), download size cap,
    web tool timeout/User-Agent (`web_search`/`fetch_url`/`download_file`).
  - **Sandbox execution** — `run_python`/`run_bash`'s wall-clock timeout,
    memory limit, and CPU-time limit (the bwrap argv shape itself — no host
    network, no host filesystem, non-root, capability-dropped — stays
    structural and is not a setting).

  Every field falls back to the env-loaded `Config` default when unset. The
  shared agent/runner/model-client/tool-context are mutated in place before
  each turn (the same pattern `agent.workspace` already used), so a saved
  setting takes effect on the very next chat turn.
- **Theming** (`/account/password`, `core/theme.py`, `static/css/theme.css`) —
  a direct port of Pengy's Qt theme system: 3 modes (system/light/dark) × 8
  accents (default/blue/teal/green/orange/red/pink/purple), each accent
  carrying its own light *and* dark surface tint (not just a highlight
  color) — the exact `BASE_THEMES`/`ACCENTS`/`ACCENT_SURFACES`/`SEMANTIC`
  tables from `~/Personal/Pengy/pengy/ui/theme.py`, transcribed to CSS custom
  properties instead of a Qt stylesheet. User-selectable on the Account page
  (radio buttons + accent swatches) with an instant JS preview before
  saving; the choice is stored per-user (`users.theme_mode`/`theme_accent`)
  and applied on every page via a `data-theme`/`data-accent` attribute pair
  on `<html>`, injected by a Flask context processor so no route has to pass
  it explicitly. "System" mode omits `data-theme` and follows the browser's
  `prefers-color-scheme`; light/dark are explicit overrides. **Unlike Pengy
  (whose default is "system"/blue), a new Pengyplexity user — and every
  unauthenticated page — defaults to light + the orange accent**, per its own
  explicit CSS `:root` base plus a stamped `data-accent="orange"`, regardless
  of the visitor's OS preference. The accent *named* "default" is still blue
  and still selectable; it is simply no longer the starting point.

### Routes

| Route | Purpose |
| --- | --- |
| `GET/POST /login`, `POST /logout` | Session auth (no sign-up) |
| `GET/POST /account/password` | Self-service password change + theme picker (any logged-in user) |
| `POST /account/theme` | Save theme mode + accent preference |
| `POST /account/api-keys` | Create an API key (shown once) |
| `POST /account/api-keys/<id>/revoke` | Revoke one of your API keys |
| `GET /chat`, `/chat/new`, `/chat/<thread_id>` | Chat UI + thread history sidebar |
| `POST /chat/<thread_id>/ask` | Ask a question (SSE-streamed answer) |
| `GET /workspace` | Cross-thread artifact gallery |
| `GET /workspace/zip[?thread_id=]` | Download all (or one thread's) artifacts as a ZIP |
| `GET/POST /memories` | List/search memories (`?q=`), create a new one |
| `GET/POST /memories/<id>/edit` | View/edit one memory |
| `POST /memories/<id>/delete` | Delete a memory |
| `GET /admin` | List users (admin only) |
| `POST /admin/users` | Create a user (admin only) |
| `POST /admin/users/<id>/enable|disable|reset-password|delete` | User lifecycle (admin only) |
| `GET/POST /admin/settings` | View/edit global settings — system message, model connection, agent/tool limits, sandbox execution limits (admin only) |
| `POST /admin/settings/reset` | Clear all setting overrides back to `Config`/env defaults (admin only) |
| `GET /healthz` | Liveness probe |
| `/api/v1/...` | The JSON API — see [API.md](API.md) |

Non-admins get a 403 on `/admin`; unauthenticated requests redirect to `/login`.

---

## HTTP API

Programs — the Discord bot, scripts — drive the same agent through a
JSON API at `/api/v1`, authenticated with per-user API keys created on the
Account page (`core/apikeys.py`, `api.py`). The full reference —
authentication, endpoints, streaming events, error codes, limits and client
examples — is in **[API.md](API.md)**.

A streaming turn may also bring **client tools** (`core/clienttools.py`):
function schemas offered to the model for that turn only. A call to one is
sent to the client as a `client_tool_call` event while the turn's thread
blocks on a `PendingCalls` slot (owner- and thread-scoped, server-chosen id),
until the client's `POST …/tool_results/<call_id>` fills it, the turn is
stopped, or `PENGYPLEXITY_CLIENT_TOOL_TIMEOUT` passes. It relies on the app
being one threaded process, like the cancel registry and the rate limiter.

### Discord bot

`pengyplexity/discordbot/` is a separate process (`pengyplexity-discord`,
installed with the `discord` extra). It is a pure API client acting as one
dedicated user, and never touches the stores or sandbox directly. It maps
each Discord conversation (a thread it started, a DM, or a reply chain) to a
Pengyplexity thread in its own moofile store (`discord.bson`), streams answers
into a live-edited message, re-uploads artifacts, and turns a ⏹️ reaction into
`POST …/stop`. The question flow (`session.py`) is written against a small
`Surface` interface, so it is tested against a live app with Discord faked.
It also keeps a BM25 index of the messages in the channels it serves
(`history.py`, moofile `discord-history.bson`), fed by message create/edit/
delete events plus a catch-up pass on startup, and offers the model
`search_channel_history` over it as a client tool, scoped to the channels
the asker can read.
Setup, behaviour and settings are in **[DISCORD.md](DISCORD.md)**.

---

## Data model (moofile)

Store file: `~/.pengyplexity/pengyplexity.bson` (override with
`PENGYPLEXITY_STORE`). Collections:

- **users** — `{ _id, username, password_hash, is_admin, enabled, created, last_login }`
  (passwords hashed via `werkzeug.security`, never plaintext).
- **threads** — `{ _id, owner, title, created, updated, messages: [...] }`, with
  messages embedded: `{ role, type (text|artifact|image|share), content,
  sources: [{title,url}], created }`.
- **shares** — `{ _id, thread_id, message_index, kind (text|image|report), url, created }`.
- **settings** — a single admin-configurable doc (e.g. the research query budget).
- **api_keys** — `{ _id, user_id, name, display_prefix, key_hash (SHA-256), created,
  last_used }`. The plaintext key is never stored; revoking deletes the row.

A separate store file, `~/.pengyplexity/memories.bson` (override with the
`memory_store_file` config), holds the **memories** collection: `{ _id, owner,
title, summary, tags, body, status (active|superseded|deprecated), created,
updated, update_history: [{editor, timestamp, changed, prior}] }`, plus the
internal `search_text`/`search_embedding` fields moofile's auto-embed
maintains (never returned to templates or tool results — see
`memory.strip_internal`).

---

## Configuration

All config is env-driven with sane defaults (`PENGYPLEXITY_*`). Secrets come from
the environment and are never committed — see `.env.example` for a documented
template of every setting below.

| Variable | Default | Meaning |
| --- | --- | --- |
| `PENGYPLEXITY_DATA_DIR` | `~/.pengyplexity` | Root for the store + per-thread workspaces |
| `PENGYPLEXITY_STORE` | `<data_dir>/pengyplexity.bson` | Explicit store file path |
| `PENGYPLEXITY_MODEL_BASE` | `http://10.0.23.2:8086/v1` | OpenAI-compatible endpoint |
| `PENGYPLEXITY_MODEL_KEY` | *(empty)* | API key |
| `PENGYPLEXITY_MODEL_NAME` | `gpt-4o-mini` | Model name |
| `PENGYPLEXITY_MODEL_TEMPERATURE` | `0.3` | Sampling temperature |
| `PENGYPLEXITY_LLM_TIMEOUT` | `300` | HTTP timeout (s) per LLM API request |
| `PENGYPLEXITY_MAX_AGENT_ITERATIONS` | `12` | Hard tool-loop cap (runaway guard) |
| `PENGYPLEXITY_RESEARCH_QUERY_BUDGET` | `6` | Max web queries per deep-research run |
| `PENGYPLEXITY_TOOL_OUTPUT_MAX_CHARS` | `250000` | Snip (head+tail) tool output longer than this; `0` = no limit |
| `PENGYPLEXITY_THREAD_HISTORY_MESSAGES` | `30` | Prior thread messages replayed to the model each turn; `0` = all |
| `PENGYPLEXITY_DOWNLOAD_MAX_MB` | `100` | Max size for `download_file`; `0` = unlimited |
| `PENGYPLEXITY_TOOL_NETWORK_TIMEOUT` | `15` | Timeout (s) for `web_search`/`fetch_url`/`download_file` |
| `PENGYPLEXITY_USER_AGENT` | `Mozilla/5.0 (Pengyplexity)` | User-Agent sent by `web_search`/`fetch_url`/`download_file` |
| `PENGYPLEXITY_SECRET_KEY` | dev placeholder | Flask session key — **set in prod** |
| `PENGYPLEXITY_DEBUG` | `0` | Flask debug mode |
| `PENGYPLEXITY_API_RATE_LIMIT` | `30` | Questions per user per minute over the JSON API; `0` = no limit |
| `PENGYPLEXITY_API_MAX_CONCURRENT_TURNS` | `4` | Threads per user answering at once over the JSON API; `0` = no limit |
| `PENGYPLEXITY_CLIENT_TOOL_TIMEOUT` | `60` | Seconds a turn waits for an API client to answer a client tool call |
| `PENGYPLEXITY_EXEC_TIMEOUT` | `30` | Wall-clock timeout (s) per `run_*` |
| `PENGYPLEXITY_EXEC_MEM_BYTES` | `512 MiB` | bwrap `--rlimit-as` |
| `PENGYPLEXITY_EXEC_CPU_SECONDS` | `30` | bwrap `--rlimit-cpu` |
| `PENGYPLEXITY_SANDBOX_VENV` | `<data_dir>/sandbox-venv` | Python environment bind-mounted into the sandbox at `/pyenv` |
| `PENGYPLEXITY_SANDBOX_AUTOBUILD` | `1` | Build that environment on first use; `0` requires `build-sandbox` |
| `PENGYPLEXITY_MEMORY_SIGNAL_FLOOR` | `0.33` | Minimum semantic similarity for a memory to be returned at all |
| `PENGYPLEXITY_MEMORY_SIGNAL_CONFIDENT` | `0.50` | Similarity at or above which a memory is a strong match, not a lead |
| `PENGYPLEXITY_MEMORY_SEMANTIC` | `1` | Enable the memory store's semantic search leg (moofile auto-embed). `0` = lexical (BM25) only, no embedding model load |

All of the above (except storage paths, `SECRET_KEY`, `DEBUG`, the two
`API_` limits and `CLIENT_TOOL_TIMEOUT`) can also be
overridden live from `/admin/settings` without a restart — see *Admin
settings* above; the env var is just the startup default.

---

## Running the tests (offline)

```bash
python -m pytest -q
```

The suite is **the objective function** and is green with **no network and no live
bwrap**. Everything external sits behind an injectable interface and is faked in
`pengyplexity/tests/conftest.py`:

- **Model** — `FakeModelClient` (canned chat/tool-call sequence).
- **Search** — `FakeSearchService` (canned results + fetch bodies).
- **Sandbox** — `FakeRunner` (records the command, returns canned output); the real
  `BwrapRunner.build_argv` is asserted *purely*, never executed.
- **Sharing** — `FakeSharingService` (canned URLs).
- **Images** — `FakeImageBackend` (writes a real 1×1 PNG, no PIL / no network).
- **Store** — points at a `tmp_path` (never `$HOME`).

Coverage highlights: `test_confine.py` (path-escape rejection), `test_executors.py`
(the exact bwrap argv contract), `test_toolpolicy.py` (allowlist exactness + no
forbidden tool), `test_agent.py` (tool loop, iteration cap, source citation),
`test_web.py` (login-required, ask, history, admin CRUD), `test_api.py` (key
auth, owner scoping, error shape, JSON + SSE turns, admission limits, artifact
confinement), `test_apikeys.py` (hash-only storage, revocation, rate limiter),
`test_discordbot_*.py` (the bot's client and question flow against a live app on
127.0.0.1, message splitting, settings), and the feature suites for
search / deepresearch / artifacts / streaming / sharing / images / auth / store.

Two tests are skipped when `reportlab` is unavailable in the interpreter (the
PDF-rendering path); everything else runs fully offline.

---

## Non-goals (hard)

- **No self-sign-up** — admins only, via the CLI or the admin UI.
- **No host control** — no `elevated`/sudo, no tool that reads/writes outside a
  thread's workspace, no tool that edits Pengy/Pengyplexity/skills, no host process
  tree or arbitrary host network. The app cannot "escape".
- **No skill self-modification** — guaranteed by confinement, reinforced by the
  system prompt.
- **No Docker/podman** — `bwrap` is the sandbox, and a container cannot run it
  for you. A default Docker container forbids the namespace syscalls `bwrap`
  needs (`bwrap: Creating new namespace failed: Operation not permitted`), so a
  containerised build would either fail at runtime or — worse — ship with the
  sandbox switched off while still advertising it. Run Pengyplexity on the host
  (or in a VM), not in a hardened container.
