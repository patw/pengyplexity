# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Attach files to a question (web composer).** A paperclip to the left of
  the Ask box accepts images, text and Markdown files (up to 8 files, 15 MB
  each). They are saved into the thread's confined workspace under
  `uploads/`, so the agent's own `read_image` / `read_file` / `edit_image`
  can use them by path: upload an image, ask for an edit, and `edit_image`
  can take `uploads/<name>` directly. Images are also encoded and attached
  to the model's user message as vision input; text-ish files are inlined
  (8,000 characters per file, 24,000 per turn) with a pointer to `read_file`
  for the rest. Pasted images attach too. Image attachments render inline in
  the chat (a preview that opens the full file, served from
  `/chat/<thread_id>/uploads/<name>` — ownership plus the thread's own
  attachment list are checked before anything is read). The stored message
  keeps the file list, so the chips survive a reload. Files over 15 MB are
  refused in the composer with an inline warning before any request, and a
  server 413 is shown as a readable line rather than an HTML error page.

- **The Discord bot can search channel history.** The recent messages sent
  with a question only reach back to the bot's last answer, so "what did Sam
  say about the deploy last week?" had nothing to go on. The bot now keeps a
  moofile BM25 index of the messages in the channels it serves
  (`discord-history.bson`), kept current from new, edited and deleted
  messages and caught up on startup (`PENGYPLEXITY_DISCORD_BACKFILL`, 1,000
  per channel). The agent gets a `search_channel_history` tool over it, with
  word, person and date filters, which returns links to the messages it
  finds. A search only covers channels the person asking can read. DMs,
  private threads and the bot's own answers are never indexed.
  `PENGYPLEXITY_DISCORD_SEARCH=0` turns the index and the tool off.

- **Client tools in the API.** A streaming turn can offer the model tools the
  *client* runs (`client_tools` on `POST …/messages`). A call arrives as a
  `client_tool_call` event, and the turn waits for the result at
  `POST …/tool_results/<call_id>`, up to `PENGYPLEXITY_CLIENT_TOOL_TIMEOUT`
  (60s). This is how the Discord bot's history search runs without the
  server ever holding a Discord token.

- **Long Discord answers move into a thread.** A research answer several
  messages long buried whatever the channel was talking about. Now, once an
  answer passes `PENGYPLEXITY_DISCORD_THREAD_OVER` characters (1,000), the
  bot starts a thread from its reply and finishes the answer in there, while
  it is still streaming. The channel keeps the opening paragraph and a
  "🧵 More in the thread" pointer; quick answers stay in the channel as
  before. The thread continues the same conversation and needs no mention.
  It needs *Create Public Threads*; without it the bot answers in the channel
  as before. `0` turns it off.

- **Conversations no longer grow without end.** A thread's whole history is
  replayed to the model on every turn, so a Discord channel — bound to one
  Pengyplexity thread forever — made each question dearer than the last: a
  room chatting for a month was resending tens of thousands of input tokens
  to be asked the time. Two changes, either of which would have helped, both
  of which are cheap:
  - The bot starts a **fresh conversation** for a channel or DM once the room
    has been quiet for `PENGYPLEXITY_DISCORD_IDLE_HOURS` (3h), or after
    `PENGYPLEXITY_DISCORD_MAX_TURNS` questions (20) — whichever comes first.
    Rolling over costs little, because the next question still carries the
    room's recent messages and durable facts should already be memories. A
    reply to one of the bot's answers still continues *that* conversation,
    however old it is.
  - Server-side, only the most recent **`thread_history_messages`** (30) of a
    thread are replayed, for every client rather than just the bot. Trimmed
    history still starts on a question, so the turns stay paired. Admin →
    Settings, or `PENGYPLEXITY_THREAD_HISTORY_MESSAGES`; `0` = no limit.
- **The agent can now correct and forget memories**, not just write and search
  them: `edit_memory` changes an existing memory by the id `search_memory`
  returns (any of title/summary/body/tags/status, the rest left alone), and
  `delete_memory` permanently removes one. Until now a fact that changed left
  the model no option but to save a second, contradictory memory next to the
  stale one, and "forget that" was something only a human could do on the
  `/memories` page. Both are scoped to the calling user's own rows exactly as
  `save_memory`/`search_memory` are — an id belonging to someone else reads as
  "no such memory" — and an edit appends the prior value to the memory's
  `update_history` with `assistant` as the editor, so the agent's corrections
  are distinguishable from the user's own. Deletion is a real delete, the same
  one the `/memories` page performs.
- **Discord bot** (`pengyplexity-discord`, new `discord` extra). It runs as its
  own process and uses the JSON API as a dedicated Pengyplexity user, so setup
  is: create the user, make an API key, and fill in three lines of `.env`.
  @mention the bot and it answers in the channel. The answer streams in live,
  and any charts or images are attached. A channel is one
  rolling conversation, and each question carries the messages posted there
  since the bot last answered, so it can follow what the room is discussing
  without being told. Everyone is named: messages are attributed to their
  author's alias and `@handle`, participants are listed with their permanent
  Discord ids, and the question says who asked — so memories are about a
  named person rather than "the user", and each question tells the agent to
  look up what it already knows about the person asking before answering,
  since a rolling conversation starts over but the memories do not. Pictures
  are handed to the agent as URLs, which it fetches and looks at itself: file
  attachments, bare image links, and links Discord embedded (imgur, Tenor),
  from the room's recent messages as well as the question's own message. The
  mapping from Discord to Pengyplexity threads survives restarts. Progress shows as a random penguin
  status line ("🐧 Dreaming of fish…") rather than the agent's tool activity,
  and there is no stop reaction — stopping a turn part-way stays a web-UI
  affordance. Options: how much channel context to send, a Discord thread per
  question instead of channel replies, per-user rate limit, channel allowlist,
  and DMs (off by default).
  Setup guide in the new **DISCORD.md**.
- **Per-user system messages.** A user can be given their own instructions
  (Admin → User Management → the user's row). They are *appended* to the
  system prompt rather than replacing it, so one deployment can answer in
  more than one voice without the agent losing what the default prompt tells
  it about charts, images, memory and its sandbox. This is how the Discord
  bot is told to keep replies short and conversational while the web UI keeps
  its full research write-ups — the bot also no longer appends a numbered
  **Sources** footer, leaving the model to work a link into a sentence when
  one is worth having.
- **JSON API at `/api/v1`** — the groundwork for a Discord bot. A program can
  do everything a user does in the chat UI: create, list, rename and delete
  threads; ask questions with a plain JSON reply or an SSE stream; stop a
  running turn; download artifacts; and manage memories. Errors are always
  JSON with a stable `code`. Full reference in the new **API.md**, linked
  from the README.
- **Personal API keys** — created and revoked on the Account page. A key is
  shown once and only its SHA-256 hash is stored. A key acts as its user and
  stops working the moment that user is disabled or deleted. Keys can revoke
  keys (including themselves) but cannot create them.
- **API admission limits** — per-user questions per minute
  (`PENGYPLEXITY_API_RATE_LIMIT`, default 30) and threads answering at once
  (`PENGYPLEXITY_API_MAX_CONCURRENT_TURNS`, default 4). Asking in a thread
  that is already answering returns `409` instead of silently cancelling the
  running turn. Every refusal happens before anything is written.

### Security

- **Discord server memories are now isolated.** The bot serves every server
  from one Pengyplexity account, so `owner` alone put all servers in one
  memory pool — a memory saved in one server could surface in another.
  Threads now carry a memory `scope` (`guild:<id>`, or `dm:<user id>` in a
  DM), the memory tools read and write only the thread's scope, and a
  conversation linked to a thread from a different scope is restarted instead
  of reused. The web UI keeps the empty, account-wide scope, which no Discord
  conversation can reach. Rows written before scopes existed stay in the
  account-wide scope and are no longer visible to the bot.

### Changed

- **The last round-trip of a turn is now a real answer, not a spent tool
  call.** `max_agent_iterations` still caps the loop, but the final round
  offers no tools *and says so*, and a tool call that arrives anyway is
  dropped instead of executed. Before this, a saturated turn was guaranteed
  to end with nothing but `[Stopped: reached maximum iterations]`: the model
  was told nothing, fired one more call, the call ran (its result unseen),
  and the loop ended. A backend that leaks its tool calls as text made it
  certain — the leak parser recovered them even with no tools offered — which
  is how a nearly-finished turn came to show the user no answer at all. The
  model now gets a one-line nudge when a single tool call is left ("spend it,
  then write") and a hard one on the last round ("no tools left, answer
  from what you have"). Measured against the configured model: 3 of 3
  otherwise-capped turns answered in prose and named what they could not
  finish.
- **Every turn records how many round-trips it used** (`iterations` on the
  assistant message) and logs one line — `turn thread=… iterations=…
  finish_reason=… capped=…`. A saturated turn used to be recognizable only
  by grepping for the placeholder string, and a turn that used 11 of 12 was
  indistinguishable from one that used 3, so "is the cap right?" had no
  data behind it. Logging is configured in `create_app` (INFO by default,
  `PENGYPLEXITY_LOG_LEVEL` to change it): with no root handler, everything
  below WARNING was being dropped from the journal, including the sandbox
  and empty-turn warnings.
- **Leaked tool calls are recovered in both shapes, and never streamed.**
  A backend whose tool-call chat template is not wired up leaks the call as
  text instead of the structured field — most often one `<parameter>` per
  argument (`name="script" string="true">…`) rather than a single
  `arguments` JSON blob. That shape parsed as nothing and reached the user as
  raw `<| | DSLM | | invoke …>` tag soup, with no tool ever run. Both shapes
  are now parsed (comments, dedenting indented scripts, non-string values
  decoded as JSON/Python literals), and the live token stream holds back a
  block from its first tool-tag to the end of the round-trip — so the raw
  markup never appears in the UI, the persisted answer, or the thread
  history.
- The chat turn lifecycle moved from `web.py` into `turns.py`, and the browser
  and the API now share it, so the two cannot drift apart.
- A streamed turn that fails before producing any text no longer saves an
  empty assistant message. If it fails partway, the partial answer is saved
  with an `_[Error]_` note.
- If no agent is configured, a streamed question is no longer written to the
  thread.

## [0.1.0] - 2026-09-14

Initial public release. Pengyplexity is a Perplexity-style, sandboxed AI Q&A web
app: you ask a question, an LLM answers, and web search is treated as a
first-class tool — all inside a deliberately locked-down sandbox.

### Added

- **App + service layer** — Flask app factory with `AppState` dependency
  injection, so the model client, search, sandbox runner, sharing and image
  backends are all swappable (and fakeable in tests).
- **Safety model (the point of the app):**
  - `SAFE_TOOLS` — a curated, audited allowlist of tools with a per-tool
    rationale (`sandbox/toolpolicy.py`); there is no elevated/sudo tool.
  - Path confinement (`sandbox/confine.py`) — every file path is resolved
    inside the caller's per-thread workspace.
  - Sandboxed execution (`sandbox/executors.py`) — `run_python` / `run_bash`
    run under bubblewrap with an empty tmpfs root, a read-only `/usr`,
    `--unshare-net`, `--cap-drop ALL`, and memory/CPU/wall-clock rlimits.
  - A dedicated sandbox Python environment (matplotlib/numpy/pandas) that is
    built on the host once and bind-mounted read-only at `/pyenv`.
  - No self-modification: the app cannot edit its own skills, its own code, or
    the host.
- **Answers** — SSE streaming (token / activity / done / error events), a
  non-streaming fallback, in-turn cancellation, and source citation extraction.
- **Research** — web search + `fetch_url` tool loop, and a bounded
  deep-research loop that produces a markdown report rendered to HTML and
  downloadable as PDF.
- **Artifacts** — sandboxed chart generation, `generate_image` / `edit_image`
  integration, a per-user workspace gallery, and workspace ZIP download.
- **Sharing** — text/HTML sharing to tclip and image sharing to Pengyshare.
- **Auth** — session login with `werkzeug.security` password hashing,
  admin-gated user CRUD, and **no self-sign-up** (the first admin is created
  with `pengyplexity-admin create-admin`).
- **Memory** — a moofile-backed memory store with semantic + lexical search and
  an active/superseded/deprecated lifecycle.
- **Admin settings** — most tunables are overridable at runtime from
  `/admin/settings` without a restart; env vars are the startup default.
- **Tests** — an offline pytest suite (584 passing, 1 skipped when `reportlab`
  is absent) with fakes for the model, search, sandbox runner, sharing and
  image backends. No network and no live `bwrap` required. Includes
  `test_readme.py`, which asserts the documentation contract (the README stays a
  front door, and the detail lives in `SPEC.md` / `INSTALLING.md`), and
  `test_gitignore.py`, which asserts that no moofile store — including its
  `.cache` / `.lock` / `.meta` sidecars and case variants — is ever committable.
- **Docs & repo hygiene** — three documents with three jobs: a short,
  marketing-oriented **README** (pitch, screenshot, safety at a glance, quick
  start, links out), **SPEC.md** for the engineering detail (architecture, the
  safety model in full, features, routes, data model, every setting,
  non-goals), and **INSTALLING.md** for installing and operating (requirements,
  first run, systemd service, nginx + Let's Encrypt, day-to-day operation,
  troubleshooting). Plus an `.env.example` template, this changelog, and the
  MIT license.

### Security

- The sandbox is the security boundary: no host filesystem, no network, no
  capabilities, no elevated tools, and no way for the model's code to reach the
  host process tree.

### Notes

- Requires Linux with `bubblewrap` installed on the host, plus an
  OpenAI-compatible model endpoint.
- **Docker is a non-goal.** A default container cannot create the namespaces
  `bwrap` needs, so containerising the app would silently disable the sandbox
  rather than contain it.
