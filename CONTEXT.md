# litellm Model Config Maintainer

Keeps a litellm proxy's `config.yaml` current: which models the proxy
offers, under which names, sourced from a model discovery feed plus the
operator's own judgment.

## Language

### Sources and artifacts

**Feed**:
The external model discovery service that publishes providers and their
offerings. Authoritative for facts, never for our choices.
_Avoid_: catalog, registry, index

**Offering**:
One provider-specific way to call a model. Every Offering is either
Discovered or Declared.
_Avoid_: model (ambiguous — see Canonical Model)

**Discovered Offering**:
An Offering the Feed publishes, identified as
`<provider>:<provider_model_id>`.

**Declared Offering**:
An Offering the operator writes into Policy, for a provider the Feed
does not cover. Passed through to Generated Config verbatim, so it
cannot be affected by Feed changes.
_Avoid_: manual model, local offering ("local" means locally-hosted in
the Feed's own vocabulary)

**Canonical Model**:
The underlying model an Offering exposes. One Canonical Model can reach
us through several Offerings — `glm-5.2` arrives via OpenCode Go,
ClinePass, and the Qwen Token Plan.

**Passthrough Auth**:
An Offering whose credentials come from the calling client rather than
from the proxy. Two things follow. The Prober cannot test it, because a
probe carries the wrong credentials. And its quota and authentication
failures belong to one caller, not to the Offering, so they are recorded
and reported but never Exclude it. Other failure kinds still do.
_Avoid_: unprobeable (that is a consequence, not the cause)

**Alias**:
The name a client asks the proxy for; litellm's `model_name`. Ours are
prefixed `claude-`. Distinct from the Offering's `provider_model_id`.
_Avoid_: model name, alias name

**Health Key**:
The name under which Health State records an Offering. A Discovered
Offering's Health Key is its Offering id; a Declared Offering's is its
Alias, because it has no Feed id. The proxy knows only the Alias, so an
Observation must be translated to the Health Key before it is folded in.
_Avoid_: offering key, model key, id

### The five files

Each has exactly one writer. That rule is the point.

**Policy**:
The operator's hand-written declaration of which Offerings may be used,
under which Aliases, and which are deliberately withheld and why.
Written only by a human.
_Avoid_: config, settings, rules

**Health State**:
The machine's record of whether each Offering currently answers, and
when to try again if it does not. Written only by the maintainer.
_Avoid_: status, cache, availability (the Feed already uses
`availability` for its own claim)

**Observation Journal**:
An append-only record of failures seen while serving real traffic,
written by the proxy itself. The maintainer reduces it into Health
State, so real usage informs health without a second writer touching
Health State.
_Avoid_: log, events, error log

**Generated Config**:
The litellm `config.yaml`. Derived output — an Offering appears only if
Policy admits it and Health State does not exclude it. Written only by
the Generator.
_Avoid_: config.yaml (when the distinction from Policy matters)

**Previous-run record**:
The maintainer's own small record of what the last run offered and
reported as Candidates, so a notification can tell "added" or "new"
apart from "unchanged". Written only by the code that calls
`notify.write_previous_run_state`, once, at the end of a run.
_Avoid_: cache

### The tools

**Prober**:
Calls Offerings to find out whether they work. The maintainer folds its
results into Health State. Its worklist comes from Policy, not from
Generated Config, so it can still reach an Offering that is currently
Excluded. It skips Withheld Offerings, since only a human clears those.
_Avoid_: tester, checker

**Probe**:
One attempt to call an Offering. It yields exactly one of five
outcomes: Answered, Self-Healing, Needs Operator, Gone, or Inconclusive.
Each names a consequence, not a cause.
_Avoid_: test, check

**Answered**:
The Offering returned a completion a client can read. It clears an
exclusion.
_Avoid_: success, passed, ok

**Self-Healing**:
The Offering is Excluded and retried without asking, because the
condition passes on its own.
_Avoid_: failed, transient, retryable

**Needs Operator**:
The Offering is Excluded and named in the report, because only a human
decision clears the condition.
_Avoid_: failed, fatal, error

**Gone**:
The identifier no longer answers for this account. The Offering is
Excluded and the report advises removal from Policy. Distinct from the
Feed's `deprecated` and `retired`, which describe its catalogue and not
whether a call succeeds.
_Avoid_: failed, deprecated, retired, removed

**Inconclusive**:
A Probe that measured nothing usable, because the failure is
attributable to our own request rate rather than the Offering. It never
changes Health State. Distinguishing this from a genuine failure is
what stops the Prober from evicting healthy Offerings.
_Avoid_: unknown, error, skipped, failed

**Generator**:
Reads Feed, Policy, and Health State; writes Generated Config.

### States an Offering can be in

**Withheld**:
An Offering the operator has chosen not to use, for a reason the Feed
cannot know (billing unclear, subscription ending). Cleared only by a
human.
_Avoid_: disabled, blocked

**Excluded**:
An Offering observed to be unusable, so the Generator leaves it out.
Cleared automatically, by either of two paths: a later Probe succeeds,
or a recorded reset time passes. The second path needs no Probe at all,
which is what lets an Offering recover even when calling it is
expensive, rate-limited, or impossible.
_Avoid_: disabled, broken, failed

**Candidate**:
A Discovered Offering that clears Policy's structural filters but
carries no quality score, so it waits for the operator to admit or
reject it. It is reported, never silently added and never silently
dropped. Declared Offerings are never Candidates — declaring one is
already the decision.
_Avoid_: pending, unapproved, quarantined

**Sunsetting**:
A Discovered Offering the Feed reports as leaving its provider's
catalogue, and which our own Health State records as having Answered.
The Feed's own success record does not count: the Feed observes it with
the Feed owner's credentials, not ours. It stays offered, and the report
names it every run so the operator can migrate before it stops. The Feed
gives the warning; our record decides whether we keep it.
The two disagree legitimately: a withdrawn identifier commonly serves for
a grace period.
_Avoid_: deprecated, retired (those are the Feed's words for its own
catalogue, not statements about whether a call succeeds)
