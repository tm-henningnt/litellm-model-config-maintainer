# litellm-model-config-maintainer

Keeps a litellm proxy's `config.yaml` current. The tool reads a model
discovery feed, applies your policy, checks that the models answer, and
writes the config.

Status: designed, not yet implemented. The design is settled and recorded
in [CONTEXT.md](./CONTEXT.md) and [docs/adr/](./docs/adr/). The code
comes next.

## The problem

A litellm config can list models from many providers at once: OpenRouter,
Groq, Gemini, OpenCode Go, OpenCode Zen, Cline, ClinePass, a Qwen token
plan, plus direct vendor APIs. Each provider uses its own model
identifiers, base URL, and credential convention.

That config decays. Providers add free models and withdraw them. Vendors
deprecate identifiers. Plans exhaust their quota and refill. Some
endpoints return non-standard response shapes. Nobody wants to re-test
80 models by hand.

## Design

Four files. Each has exactly one writer, so no process can overwrite
another's work. See
[ADR 0001](./docs/adr/0001-one-writer-per-file.md).

| File | Writer | Holds |
| --- | --- | --- |
| `policy.yaml` | you | selection rules, names, withheld models, schedule |
| `state/observations.jsonl` | the proxy | failures seen in real traffic |
| `state/health.json` | the maintainer | current health per model |
| `config.yaml` | the generator | the output litellm reads |

A model reaches the config when your policy admits it and its health
permits it.

Read [CONTEXT.md](./CONTEXT.md) for the vocabulary. The terms are
precise, and the code uses them.

### What it does

- **Selects** models per provider. Take a whole subscription pool. Take
  only free models from a large mirror. Name specific models elsewhere.
- **Translates** feed data into litellm parameters, with a verified
  per-provider rule table.
- **Probes** models directly, with a request rate set per provider, so a
  free tier does not report false failures.
- **Excludes** a model that fails, and restores it when it recovers. A
  quota that states its own reset time recovers on the clock, with no
  further calls.
- **Reports** what changed. It notifies you only when the offered models
  change or a decision needs you.
- **Refuses** to write an implausible result. It keeps snapshots.

## Your data stays out of this repository

The repository holds the tool and an example policy. Nothing else.

Your real policy, state, and generated config live in
`$LITELLM_MAINTAINER_HOME`, which defaults to
`~/.config/litellm-maintainer`. No path inside the repository holds your
data, so a careless `git add` cannot publish it.

## Read this first

[docs/gotchas.md](./docs/gotchas.md) lists the provider and litellm traps
we hit. Two of them cost a day each. Read it before you add a provider.

## Repository layout

```
policy.example.yaml      a worked example to copy
providers/               custom litellm provider handlers
scripts/                 direct and proxy model checks
docs/gotchas.md          provider and litellm traps
docs/adr/                architecture decisions
CONTEXT.md               the vocabulary
```
