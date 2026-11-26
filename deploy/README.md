# Deployment notes

Two systemd **user** units:

| Unit | What |
|:--|:--|
| `pengyplexity.service` | the web app on `:8103` |
| `pengyplexity-discord.service` | the Discord bot (same project, same data dir) |

Install with:

    cp deploy/*.service ~/.config/systemd/user/
    systemctl --user daemon-reload
    systemctl --user enable --now pengyplexity pengyplexity-discord

Config lives outside the checkout: `~/.config/pengyplexity/pengyplexity.env` (web) and
`~/.config/pengyplexity/discord.env` (bot). Data lives in `~/.pengyplexity`.

## Host requirement: bubblewrap

`run_bash` and `run_python` execute inside `bwrap`. The app needs no build tools, but the
**host must provide `bwrap` on PATH**, or every code-execution tool fails with:

    Tool error: [Errno 2] No such file or directory: 'bwrap'

PengyOS Server does not ship bubblewrap. What worked on behoserver (2026-11-26):

1. Build/install it in a container with the same architecture and an equal-or-older glibc:

       podman run --rm -v /tmp/bw:/out docker.io/library/ubuntu:26.04 \
         bash -c "apt-get update -qq && apt-get install -y -qq bubblewrap && \
                  cp /usr/bin/bwrap /out/ && cp /usr/lib/x86_64-linux-gnu/libselinux.so.1 /out/"

2. Copy into the user tree, because the system image is read-only:

       install -D /tmp/bw/bwrap            ~/.local/bin/bwrap.real
       install -D /tmp/bw/libselinux.so.1  ~/.local/lib/libselinux.so.1

3. Wrap it so the library is found (the host image has no libselinux):

       #!/bin/sh
       LD_LIBRARY_PATH="$HOME/.local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
         exec "$HOME/.local/bin/bwrap.real" "$@"

4. Put `~/.local/bin` on the unit PATH. systemd user units default to
   `/usr/local/bin:/usr/bin`, which excludes it. See the `Environment=PATH=` line in the unit.

Unprivileged user namespaces must be available (`unshare -Ur true` succeeds). bwrap does not
need to be setuid when they are.

Verification that means something: run this through the app, not on the shell —

    ask it to run:  echo sandbox-ok && python3 -c "print(6*7)"

A working sandbox answers `sandbox-ok 42`. The `id: cannot find name for user ID 65534`
warning inside the sandbox is normal (uid is mapped to nobody).

## Proxy quirk

The model client sends `Accept-Encoding: identity`. Some upstreams answer a zstd body with no
`Content-Encoding` header; those bytes used to reach `json.loads` raw and surface as a blank
answer with nothing in the journal.
