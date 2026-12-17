# Collivind Benchmarks

Every retrieval number measured here is reproducible from this repository
with the commands below, and names the version, sample size and commit it was
measured on. The QA rows additionally need a model subscription and, for the
summary rows, a file of agent-written summaries that is not committed. Result files hold ids and scores only (LoCoMo is CC BY-NC; no dataset text
is committed).

Retrieval measured on **v0.24.0** (commit `a7ec3b7`), embedded mode, default
config, `BAAI/bge-small-en-v1.5`, 2026-11-27, Apple-silicon laptop; re-checked
on v0.25.0, which returns the same ids for every question. The end-to-end QA
and cost tables were measured on **v0.21.0** (commit `9480b04`, 2026-11-26) and
were not re-run; see "What changed since 0.21.0" below.

### What changed since 0.21.0

- **0.22.0** stopped retiring a memory when a new one is within cosine 0.92 of
  it. On LoCoMo that merging had taken 343 of 5,882 turns out of search; now all
  5,882 stay live and close pairs are returned to the agent as
  `possible_conflicts`. Strict turn hit@5 / hit@10 went from 72.4 / 77.5 to
  76.0 / 81.7. Every collivind retrieval figure in the same-harness tables below is
  from the 0.24.0 re-run; the "What moves" and QA tables say which version
  they used.
- **0.23.0** added an opt-in recall stopping rule, off by default (see the cost
  section). Default recall is unchanged.
- **0.24.0** added the wiki reader and OKF export; no ranking change.
- The QA and cost tables still describe 0.21.0, which merged near-duplicates.
  The closest QA measurement without merging is the "sentence wording, 0.98"
  column below; it moved answers up by 2-3 points, not significantly.

## Summary

- **LoCoMo, find the exact turn** (1,536 questions, no LLM): collivind 0.24.0
  returns an evidence turn in its top 5 for **76.0%** of questions and in its
  top 10 for **81.7%** (0.21.0: 72.4% / 77.5%). On the same harness, MemPalace's
  hybrid mode stored per turn gets 60.5% / 69.5% with its default embedder and
  **67.8% / 76.8% with collivind's embedder**; plain dense search 56.8% / 66.2%,
  BM25 57.9% / 65.4%. With equal embedders collivind's lead is 8.2 points at
  top 5 and 4.9 at top 10, both significant (at 0.21.0 it was 4.6 and 0.7, the
  second not significant).
- **LoCoMo, find the right session**: collivind 93.4% (top 5) / 97.1% (top 10);
  BM25 89.8% / 95.4%; MemPalace hybrid 82.3% / 92.3% stored per session and
  85.5% / 93.2% stored per turn. A random ranking already scores 23.6% / 44.0%.
  Against BM25 the difference is significant at both depths (p = 0.000008 and
  0.012; at 0.21.0 it was not at top 10).
- **LongMemEval-S, find the right session** (500 questions): every system here
  is between 94.8% and 98.2% at top 5. This benchmark is saturated for
  retrieval and should not be used to rank memory tools.
- **LoCoMo end-to-end answers** (measured on 0.21.0; 300 questions, Claude
  Haiku 5.5 as reader and judge, scored twice): the prompt hook's default recall answers 70-72%
  correctly; with summary memories about 79%; the whole conversation in context
  76%; the gold evidence alone 84%. The summaries were written by Claude Sonnet
  5.5. Summaries against the whole conversation is not a significant difference
  (p = 0.22), and with a stronger reader (Sonnet 5.5, earlier runs below) the
  whole conversation scored higher than summaries.
- **How much of the gap is the engine**: not isolated. The systems use
  different embedders (bge-small against MiniLM) and index different text
  (collivind and the baselines include the session date and photo captions;
  MemPalace's script does not). See the notes under the tables.
- **Cost** (measured on 0.21.0): collivind's default recall hands the
  answering model about 1,600 tokens a question against about 41,500 for
  pasting the whole conversation, and scores about 6 points lower (70% against 76%, p = 0.09); with summaries
  it uses about 3,300 tokens and scores 80%. With no memory the model answers
  10%. An opt-in stopping rule (0.23.0) cut recall tokens by 47% on held-out
  questions at 3.4 points lower accuracy, so it ships off. See the cost section.
- **Where collivind is behind or unproven**: open-domain questions (46.7%
  strict hit@5); multi-hop answers (47-63% depending on run and summaries,
  measured on 0.21.0); at session level BM25 is still slightly ahead on
  single-hop and open-domain at top 10; search p95 goes from about 35 ms to
  about 181 ms with the 0.25 reranker (about 310 ms with 0.26's
  12-layer default, see "Reranker model"); QA has not been re-measured since the 0.22.0
  dedup change; docker mode has no accuracy benchmark; Mem0, Zep, Letta and LangMem were not run
  here (see below).

## Comparison policy

Earlier versions of this file published no side-by-side comparison. That
changed in 0.21.0, with one rule: **only systems run through the same harness,
on the same data, with the same scoring code share a table.** Figures other
projects publish about themselves are listed separately, with their own setup,
and are never ranked against rows measured here. Different reader models,
judges, retrieval depths and splits make cross-quoted numbers incomparable, and
that reason has not gone away.

## Measured here, same harness

Scoring is [`compare.py`](compare.py): one definition per metric, applied to
every system's ids-only ranking file. Per-system scores are in
[`results_comparison.json`](results_comparison.json). Collivind's headline
turn-level figures come from its own `limit=10` run
([`results_locomo_summary.json`](results_locomo_summary.json)), which is the
shipped behaviour and slightly lower than its `limit=50` row in that file.

- **turn hit@k**: a gold evidence turn is among the top k units. For collivind
  this is the *strict* variant (the returned memory's text is an evidence
  turn), which is harder than what the other rows get.
- **session hit@k**: a gold evidence session is among the top k sessions,
  sessions ranked by their best unit.
- LoCoMo rows cover categories 1-4 with resolvable evidence (1,536 questions).
  LongMemEval-S rows cover all 500 questions, recall-any.

### LoCoMo, turn level (systems whose stored unit is a turn)

| System | Embedding | turn hit@5 | turn hit@10 |
|---|---|---|---|
| **collivind 0.24.0, default** (hybrid candidates + rerank) | bge-small | **76.0** | **81.7** |
| collivind 0.24.0, `rerank = false` | bge-small | 59.3 | 69.8 |
| *collivind 0.21.0, default (near-duplicate merging at 0.92)* | bge-small | *72.4* | *77.5* |
| *collivind 0.21.0, `rerank = false`* | bge-small | *57.6* | *67.2* |
| MemPalace 3.12.0, hybrid v5, `--granularity dialog`, `--embed-model` bge-small | bge-small (fastembed ONNX) | 67.8 | 76.8 |
| MemPalace 3.12.0, raw, `--granularity dialog`, `--embed-model` bge-small | bge-small (fastembed ONNX) | 62.8 | 72.3 |
| MemPalace 3.12.0, hybrid v5, `--granularity dialog` | all-MiniLM-L6-v2 (its default) | 60.5 | 69.5 |
| MemPalace 3.12.0, raw, `--granularity dialog` | all-MiniLM-L6-v2 (its default) | 49.6 | 58.5 |
| plain dense cosine | bge-small | 56.8 | 66.2 |
| BM25 | none | 57.9 | 65.4 |

Paired exact McNemar tests, collivind 0.24.0 default against each row that
uses a system's own default, give p < 1e-30 at both depths (for example against
MemPalace hybrid with MiniLM at top 5: collivind alone right on 279 questions,
MemPalace alone on 41). Against MemPalace hybrid with the same bge-small
embedder: at top 5 collivind alone is right on 177 questions and MemPalace
alone on 51 (p = 2e-17); at top 10, 130 against 54 (p = 2e-8). These pair
collivind's `limit=10` run with the other system's deepest run, which is the
conservative pairing for collivind. At 0.21.0, before the dedup change, the
same-embedder comparison was 176 against 106 at top 5 (p = 0.00004) and 128
against 116 at top 10 (p = 0.48, no measurable difference).

Collivind's numbers are `MemoryManager.search(limit=10)` through the recall
path ([`results_locomo_summary.json`](results_locomo_summary.json), per
question in [`results_locomo.jsonl`](results_locomo.jsonl); the 0.21.0 run is
kept as [`results_locomo_021_summary.json`](results_locomo_021_summary.json));
the collivind rows in `results_comparison.json` come from the `limit=50` run
used for session ranking, where the rerank pool is larger and turn hit is
76.3 / 82.1 (0.21.0: 72.9 / 78.3). MemPalace's hybrid ranking depends on the requested depth (its rerank
pool is `top_k * 3`); the row above uses a requested depth of 50, the most
favourable to it, and its exact `--top-k 10` run scores 58.6 / 66.1.

### What moves collivind's number without changing the engine

Two things outside the search engine changed the turn-level result by more
than anything else measured. One, near-duplicate merging, is gone since 0.22.0;
the other, wording, is up to whoever writes the memories. Split into the seven
conversations used for exploration (dev) and three held out (conv-48, conv-49,
conv-50).

| Memory wording | Near-duplicate merging | all 1,536 | dev (1,033) | held out (503) |
|---|---|---|---|---|
| transcript: `[date] Speaker: text` | none (0.22.0 and later, shipped) | **76.0 / 81.7** | 76.0 / 81.5 | 76.1 / 82.1 |
| sentence: `On date, Speaker said, "text"` | none (0.22.0 and later) | 77.7 / 83.4 | 77.2 / 82.9 | 78.7 / 84.5 |
| *transcript* | *0.92 (0.21.0 default)* | *72.4 / 77.5* | *72.0 / 77.0* | *73.2 / 78.7* |
| *transcript* | *0.98 (0.21.0)* | *76.0 / 81.7* | *76.0 / 81.5* | *76.1 / 82.1* |
| *sentence* | *0.92 (0.21.0)* | *75.7 / 81.6* | *74.9 / 81.1* | *77.1 / 82.5* |

(strict turn hit@5 / hit@10; italic rows are 0.21.0 history. The 0.24.0
transcript row is [`results_locomo_summary.json`](results_locomo_summary.json)
and has the same scores, overall and by category, as the 0.21.0 run with
merging raised to 0.98
([`results_locomo_dedup098_summary.json`](results_locomo_dedup098_summary.json)). The sentence row on 0.22.0 is from PR #68; on 0.21.0 with
0.98 it was the same 77.7 / 83.4
([`results_locomo_sentence_dedup098_summary.json`](results_locomo_sentence_dedup098_summary.json)).
`LOCOMO_TEMPLATE=sentence` on `locomo_bench.py` selects the wording.)

- **Wording.** The harness stores each turn as transcript text. Wording the
  same information as a sentence lifts first-stage dense recall by about 6
  points (56.8 / 66.2 to 62.3 / 73.3 with bge-small) and the engine's final
  result by 3 to 4. MemPalace's script already uses a sentence form, which is
  part of why its raw mode beat this file's dense baseline with the same
  embedder. For users this means memories written as full sentences that name
  who and when retrieve better than log-style lines.
- **Merging.** Up to 0.21.0, a new memory within cosine 0.92 of a live one
  retired it, which took 343 distinct turns out of search and cost about 4
  points. 0.22.0 keeps both and tells the agent instead; see
  [Write-time dedup](#write-time-dedup-022-stops-retiring-memories-on-similarity).
- With sentence wording, collivind is at 77.7 / 83.4 against MemPalace hybrid with the same
  embedder at 67.8 / 76.8. That comparison is fairer on wording (both
  sentence-style) but the wording was chosen after seeing dev results, so the
  held-out column is the one to read.

End to end (300 questions, Haiku 5.5, one run, on 0.21.0) the two changes
together, sentence wording with merging raised to 0.98, moved answers in the
same direction, but not significantly on this sample:

| Context given to the reader | 0.21.0 default (transcript, 0.92) | sentence wording, 0.98 | paired p |
|---|---|---|---|
| prompt hook, 5 memories | 67.3 | 70.0 | 0.31 |
| prompt hook, shipped default (20 memories) | 70.3 | 73.3 | 0.26 |
| shipped default, with summary memories | 79.7 | 81.7 | 0.46 |

Also measured on the sentence + 0.98 setting: a rerank pool of 100 instead of
50 gives 78.3 / 84.0 (about half a point for roughly twice the rerank time).
Swapping the reranker for `BAAI/bge-reranker-base` scored 67.1 / 77.4, but the
relevance gate and cutoff are calibrated to the current model's score scale, so
that run does not settle whether a stronger reranker would help.

### LoCoMo, session level

| System | Stored unit | session hit@5 | session hit@10 |
|---|---|---|---|
| *random ranking (expected)* | | *23.6* | *44.0* |
| collivind 0.24.0, default | turn | 93.4 | 97.1 |
| MemPalace hybrid v5, per turn, bge-small | turn | 89.8 | 95.0 |
| MemPalace hybrid v5, per session, bge-small | session | 87.4 | 94.8 |
| collivind 0.24.0, `rerank = false` | turn | 87.8 | 94.8 |
| BM25 | turn | 89.8 | 95.4 |
| plain dense cosine, bge-small | turn | 85.5 | 93.9 |
| MemPalace hybrid v5, per turn | turn | 85.5 | 93.2 |
| MemPalace raw, per turn | turn | 78.3 | 89.4 |
| MemPalace hybrid v5, per session | session | 82.3 | 92.3 |
| MemPalace raw, per session | session | 51.9 | 65.8 |
| *collivind 0.21.0, default* | *turn* | *91.9* | *96.2* |
| *collivind 0.21.0, `rerank = false`* | *turn* | *86.1* | *94.0* |

Conversations have 19 to 32 sessions, hence the high chance floor. Every row
is ranked at a requested depth of 50: collivind from `search(limit=50)` (each
returned memory's own session, in order), MemPalace from `--top-k 50`. That is
the most favourable depth for MemPalace's hybrid mode, whose ranking depends on
the requested depth: its `--top-k 10` run scores 82.2 / 91.9 and its `--top-k 5`
run 70.4 at top 5.

Collivind 0.24.0 against BM25 at session level: paired McNemar p = 0.000008
at top 5 (collivind alone right on 105 questions, BM25 alone on 49) and
p = 0.012 at top 10 (59 against 34). By category BM25 is still slightly ahead
at top 10 on single-hop (98.5 against 98.1) and open-domain (84.8 against
83.7). At 0.21.0 the gap was smaller: p = 0.021 at top 5 (106 against 74),
p = 0.33 at top 10, with BM25 ahead on single-hop (98.5 against 97.4) and
open-domain (84.8 against 82.6).

MemPalace's published LoCoMo figures use fractional recall over all five
categories including four empty-evidence questions scored as hits: 60.3% raw
and 88.9% hybrid v5 at R@10. Both were reproduced exactly with its unmodified
scripts before anything here was scored. Its published hybrid R@5 of 83.7% was
not reproduced by any configuration run here, and its published 92.4% (hybrid
with a bge-large embedder, top 10) was not run.

### LongMemEval-S, session level, all 500 questions

| System | session hit@5 | session hit@10 |
|---|---|---|
| MemPalace hybrid v4 | 98.2 | 99.8 |
| collivind raw vector store (bypasses the engine; 2026-07) | 98.0 | n/a |
| plain dense cosine, bge-small, per turn | 97.8 | 99.0 |
| MemPalace raw | 96.4 | 98.2 |
| BM25, per turn | 94.8 | 97.6 |

Through the full engine, collivind was measured on a 90-question stratified
sample only: 97.8% at top 5, rerank on or off; on those same 90 questions
dense scores 97.8, MemPalace hybrid v4 97.8, MemPalace raw 95.6, BM25 91.1.
With 90 questions one question is 1.1 points. MemPalace's own notes say
hybrid v4 was tuned on three named test questions. Its raw figure here is
96.4% against a published 96.6%; the likely cause, not confirmed against its
cleaned dataset file, is that 14 questions in this copy of the dataset carry
one or two extra haystack sessions and one of them flips. Units also differ:
MemPalace's raw mode indexes user turns only, the baselines index every turn.

### What "MemPalace" means in these rows

Version 3.12.0, commit `87ae502`, run in an isolated environment with no LLM
and none of its CLI installers. Its benchmark scripts do not import the
`mempalace` package: raw and hybrid modes call ChromaDB directly with its
default all-MiniLM-L6-v2 embedder, and the hybrid heuristics (keyword,
quoted-phrase, name and temporal boosts) exist only in those scripts. So these
rows measure MemPalace's published benchmark pipeline, not its shipped product
path, which chunks conversations differently.

Not run: the modes that need an LLM (`--llm-rerank`, `diary`, `palace`); and,
although they need no LLM, `rooms` (it routes on the dataset's own LLM-written
session summaries), `aaak`, the older LongMemEval hybrid versions, and
`--embed-model` with bge-large (its published 92.4% configuration; the model
download failed twice).

Two differences besides the engine sit inside the gap, and no row isolates
them:

- **Embedder.** Collivind and the dense baseline use bge-small; MemPalace's
  scripts default to all-MiniLM-L6-v2. The bge-small rows above remove most of
  that difference (not all: MemPalace's run uses fastembed's quantised ONNX
  export, a 512-token window, and no query prefix, where collivind prefixes
  queries). They also show something about collivind: MemPalace's raw mode with
  bge-small (62.8 / 72.3) is well above this file's plain dense baseline with
  the same model (56.8 / 66.2), so the text template or the query prefix that
  collivind uses is costing first-stage recall. On LoCoMo, plain dense search with bge-small
  (56.8 / 66.2) is already about 7 points above MemPalace raw with MiniLM
  (49.6 / 58.5) with no engine at all. In the other direction, with the same
  MiniLM embedder on LongMemEval, MemPalace raw (96.4%) is above collivind's
  own raw store (91.8%).
- **Indexed text.** Collivind and both baselines index
  `[session date] speaker: text [shares a photo: caption]`; MemPalace's
  per-turn documents are `speaker said, "text"` with no date and no caption.
  701 of the 1,536 questions have an evidence turn with a caption. The gap to
  MemPalace hybrid with its default embedder at top 5 is 17.4 points on those
  questions and 13.9 on the rest (0.21.0: 13.6 and 10.4), so it persists
  without captions but is larger with them.

### LoCoMo end-to-end QA, collivind only (measured on 0.21.0)

Measured before 0.22.0 stopped merging near-duplicates, so the store behind
these rows had 343 fewer live turns than a 0.22.0 store; not re-run since.
300 questions (categories 1-4, seed 0), every turn stored through
`add_memory`, one reader call per question, reader and judge **Claude Haiku
5.5** through the Claude CLI, judge prompt Mem0's `ACCURACY_PROMPT`. The
summary memories (one per session, 272, about 330 words each) were written by
**Claude Sonnet 5.5** from the session text without seeing the questions; a
stronger model than the reader prepared them, and that file is not committed.
[`locomo_summary_qa.py`](locomo_summary_qa.py), `--model haiku`. Run 2 repeats
reader and judge with an independent cache on identical contexts, to show
run-to-run variation.

| Context given to the reader | words | run 1 | run 2 | multi-hop (run 1 / run 2) |
|---|---|---|---|---|
| nothing (question only, no memory) | 4 | 10.0 | | 8.8 |
| prompt hook, old setting (5 memories, 800 tokens) | 215 | 67.3 | 68.0 | 42.1 / 43.9 |
| prompt hook, shipped default (20 memories, 2,400 tokens) | 764 | 70.3 | 72.0 | 52.6 / 47.4 |
| `search(limit=30)` | 1,015 | 71.3 | | 47.4 |
| shipped hook default, store has summary memories | 1,558 | 79.7 | 78.7 | 63.2 / 57.9 |
| `search(limit=30)`, store has summary memories | 1,864 | 78.7 | | 61.4 |
| whole conversation (no retrieval) | 19,767 | 76.0 | | 66.7 |
| gold evidence turns only (no retrieval) | 73 | 83.7 | | 68.4 |

- The deeper hook default is 3-4 points above the old setting; that is **not**
  significant in either run (paired McNemar p = 0.28 and 0.11).
- Summary memories add 7-9 points and are significant in both runs
  (p = 0.0009 and 0.014). The summary rows also carry about twice the context
  (1,558 against 764 words), so depth and summaries are not separated here.
  They are written by the agent, one call per session at save time; collivind
  itself runs no model.
- With this reader, collivind with summaries scores above the whole
  conversation in context; the difference is not significant (p = 0.22, one
  run). With Claude Sonnet 5.5 as reader (earlier runs, below) the order was
  the other way: whole conversation 86.0%, summaries 81-84%.
- Earlier QA tables further down used Claude Sonnet 5.5 and are not comparable
  with this one: the reader changes every row.

No other system was run for QA. MemPalace's benchmark scripts are retrieval
only, and the tools that publish QA scores were not run (see below).

## Cost: what the reader model has to read (measured on 0.21.0)

Same 300 LoCoMo questions and Haiku 5.5 run 1 as the QA table above, now with
the size of the context each option hands the answering model, and a "no
memory" row where the model gets the question alone. Tokens are estimated as
words x 2.1, calibrated against the model's own usage accounting on five
contexts (ratios 1.97 to 2.48). Dollar figures are input tokens only at list
price per million (Haiku 5.5 $0.10, Sonnet 5.5 $2, Opus 5.5 $4; prices as of
2026-11), with no prompt caching; the answers are a few tokens each.

| What the model is given | tokens per question | correct | per 1,000 questions: Haiku | Sonnet | Opus | tokens per correct answer |
|---|---|---|---|---|---|---|
| nothing (no memory tool) | 8 | 10.0% | $0.00 | $0.02 | $0.03 | n/a |
| collivind hook, old setting (5 memories) | 450 | 67.3% | $0.05 | $0.90 | $1.81 | 670 |
| collivind hook, shipped default (20 memories) | 1,600 | 70.3% | $0.16 | $3.21 | $6.42 | 2,280 |
| collivind hook default, with summary memories | 3,270 | 79.7% | $0.33 | $6.54 | $13.09 | 4,110 |
| whole conversation pasted in | 41,500 | 76.0% | $4.15 | $83.02 | $166.04 | 54,600 |
| gold evidence only (ideal retrieval) | 150 | 83.7% | $0.02 | $0.31 | $0.61 | 180 |

- **Against no memory**: the model answers 10% of these questions from the
  question alone. Recall costs 450 to 3,300 tokens a question and takes that to
  67-80%.
- **Against pasting the whole history**: collivind's default recall uses about
  4% of the tokens (1,600 against 41,500) and scores 70.3% against 76.0%: about
  6 points lower (paired p = 0.09, short of significance on 300 questions, but
  the whole conversation is ahead). With summaries it uses about 8% of the
  tokens and scores 79.7% against 76.0% (p = 0.22, not significant). So the
  saving is roughly 12x to 26x in reader input, at a cost of a few points
  without summaries and none measurable with them; with a stronger reader
  (Sonnet 5.5, earlier runs) the whole conversation scored 2 to 5 points higher
  than recall with summaries.
- **Depth is not free**: going from 5 to 20 memories costs 3.6x the tokens for
  3 points that are not significant. The cheapest tokens per correct answer are
  at the old 5-memory setting; the default was raised for stores of longer
  memories, where 5 memories covered less.
- **The ceiling is retrieval quality, not context size**: the gold evidence
  alone is 150 tokens and scores highest.
- **Prompt caching narrows the gap but does not close it**: if the same
  conversation is re-read from cache at about a tenth of the input price, the
  whole-conversation row costs about 4,150 token-equivalents a question, still
  above collivind's default, and only while the cache stays warm.
- **Fewer tokens for fewer right answers, opt-in (0.23.0)**: setting
  `[search] recall_window = 12` together with `[hooks] recall_limit = 10`
  keeps only memories within 12 logits of a confident best match, at most 10.
  On the 503 held-out LoCoMo questions (conv-48/49/50, a different sample from
  the 300 above, measured on 0.21 code) it cut recall from about 1,632 to 863
  tokens a question (47% fewer) and accuracy from 73.4% to 70.0% (3.4 points,
  paired p = 0.057). That missed the 1.5-point bar set in advance, so both
  settings ship off and the default recall is unchanged. A separate knob,
  `recall_fallback_min_score = 0.001`, empties about half of unrelated coding
  prompts but made 13% of relevant ones lose every relevant memory. Details in
  [Recall precision](#recall-precision-0230-a-stopping-rule-measured-and-left-off);
  numbers in [`results_recall_precision.json`](results_recall_precision.json).

### Measured cost and reply time (0.25.0)

The table above estimates tokens from word counts. This run reads the model's own
accounting instead: every call goes through `claude -p --output-format json` with
prompt caching off (`DISABLE_PROMPT_CACHING=1`), so each question pays for, and
waits for, its whole prompt. Same 300 LoCoMo questions and reader prompt, Haiku 5.5
as reader and judge (Mem0's judge prompt), 4 calls in parallel, 2026-12-17.
Script: [`locomo_cost_latency.py`](locomo_cost_latency.py); numbers and per-question
verdicts: [`results_locomo_cost_latency.json`](results_locomo_cost_latency.json).

| What the model is given | prompt tokens | correct | cost per 1,000 questions | median reply | p90 reply |
|---|---|---|---|---|---|
| the question alone | 1,205 | 10.7% | $0.18 | 1.34 s | 1.83 s |
| whole conversation pasted in | 42,190 | 80.7% | $4.29 | 1.62 s | 2.71 s |
| collivind hook, shipped default | 2,962 | 76.0% | $0.36 | 1.17 s | 2.07 s |
| collivind hook default, with summary memories | 4,380 | 81.3% | $0.49 | 0.99 s | 2.07 s |

- **With summary memories**: 11% of the cost of pasting the whole conversation
  (89% less), median reply 39% faster, and the same accuracy (81.3% against
  80.7%, paired p = 0.89).
- **Default recall without summaries**: 8% of the cost, median reply 28% faster,
  4.7 points lower (76.0% against 80.7%, p = 0.10, not significant on 300 questions
  but the whole conversation is ahead).
- Prompt tokens include about 1,200 tokens every call carries (prompt template and
  CLI overhead; see the first row), so the ratios are what a bill would show, not
  context alone. Summaries cost extra once, at write time (below).
- Reply time is the API time the CLI reports, measured from Spain over the public
  API; it varies with load, so compare rows, not absolute seconds.
- This is still a chat-log benchmark with no caching: an app that keeps the whole
  history in a warm prompt cache pays far less for it than the second row shows
  (see the caching note above), and real assistant use differs from LoCoMo.

### Cost at write time

| System | Model calls to store a conversation | Measured here |
|---|---|---|
| collivind, turns only | none (local embedding, about 28 turns a second) | yes |
| collivind with summary memories | one agent call per session | yes: 272 calls for 10 conversations |
| MemPalace, raw or hybrid | none (local embedding) | yes |
| Mem0, Zep, Letta, LangMem | LLM extraction or agent work on write | not run |

Summaries for one LoCoMo conversation (27 sessions on average) take about
28,000 input and 19,000 output tokens (session text about 490 words in, summary
about 330 words out). At Sonnet 5.5 list price that is about $0.24 per
conversation, or about $0.01 with Haiku 5.5. Against pasting the whole
conversation into a Sonnet reader, that is repaid after about three questions.

### What this does not measure

This is a question-answering benchmark over chat logs. It does not measure what
a coding agent saves by not re-reading files or re-deriving a decision, which
is the product's actual use and depends on the session. On a real store the
prompt hook's cost is capped by `[hooks] recall_max_tokens` (2,400 tokens per
prompt by default, about one cent per prompt at Opus 5.5 list price before
caching). The default recall cutoff rarely makes it zero: on the blind
coding prompt set, 1 of 48 unrelated prompts recalled nothing (see Recall
precision).
For scale only, and not comparable (different reader, split and method):
Mem0's paper reports 1,764 context tokens per question for Mem0 and 26,031 for
full context with gpt-4o-mini, a ratio of about 15x, against 26x (default
recall) and 13x (with summaries) here. Other tools' QA cost was not measured
here: MemPalace's scripts are retrieval only
(injecting its top 10 whole sessions would be roughly 10,000 tokens a
question, computed from session length, not run), and the LLM-at-write-time
tools were not run.

## Published by others, different setups

Not measured here, not comparable with the tables above or with each other,
and every figure is the publishing project's own. Each was checked against the
linked source on 2026-11-26.

| System | Benchmark and figure | Answering model | Context per question | Source |
|---|---|---|---|---|
| Mem0 | LoCoMo LLM-judge 66.88 (graph variant 68.44) | gpt-4o-mini | 1,764 tokens (graph 3,616) | [paper](https://arxiv.org/abs/2504.19413), Table 2 |
| full-context baseline in Mem0's paper | LoCoMo LLM-judge 72.90 | gpt-4o-mini | 26,031 tokens | same table |
| Zep, as run in Mem0's paper | LoCoMo LLM-judge 65.99 | gpt-4o-mini | 3,911 tokens | same table |
| LangMem, as run in Mem0's paper | LoCoMo LLM-judge 58.10 | gpt-4o-mini | 127 tokens | same table |
| Zep, by its own count | LoCoMo 75.14 | not stated | not stated | [Zep blog](https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/) |
| Letta filesystem agent | LoCoMo 74.0 | gpt-4o-mini | agentic file search | [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory) |
| Mem0, 2026 algorithm | LoCoMo 92.5, LongMemEval 94.4 | not stated | about 7,000 tokens | [Mem0 blog](https://mem0.ai/blog/ai-memory-benchmarks-in-2026) |
| MemPalace | LongMemEval-S R@5 96.6 raw (96.4 here), 98.4 hybrid v4 held-out (reproduced); LoCoMo session R@10 60.3 raw and 88.9 hybrid v5 (both reproduced), R@5 83.7 hybrid (not reproduced), R@10 92.4 with bge-large (not run) | none (retrieval recall, not QA) | top 5 / top 10 of 19-32 sessions | [README](https://github.com/MemPalace/mempalace) |

Notes on the Mem0 paper: its scores are the mean of ten runs; the judge model
is described but not named; it does not state how many memories are retrieved
per question (its published eval code defaults to 30 per speaker). It reports
search latency p95 of 0.20 s and total p95 of 1.44 s for Mem0, against 17.1 s
total for full context.

Mem0, Zep, Letta and LangMem were not run. Each needs its own model
configuration, thousands of model calls to ingest the conversations or a hosted
service, and this pass had no API key to give them. Nothing here says how
collivind would rank against them; the only way to know is to run them through
the same harness with the same reader. Note that the full-context figure in
Mem0's paper (72.9, gpt-4o-mini) and the full-context row above (76.0, Claude
Haiku 5.5) are different readers and must not be compared. LoCoMo also has known label noise: a
[third-party audit](https://dev.to/penfieldlabs/we-audited-locomo-64-of-the-answer-key-is-wrong-and-the-judge-accepts-up-to-63-of-intentionally-33lg)
found about 6% of the answer keys wrong.

## Caveats that apply to collivind's own numbers

- The default search path was chosen and measured on the same LoCoMo questions;
  there is no held-out split. The reranker is trained on web search data and
  has been tested on conversational questions only, not on coding prompts.
- Up to 0.21.0, near-duplicate supersession (cosine at or above 0.92) cost
  about 4 points here: it merged or dropped 343 of the 5,882 turns, and strict
  hit was 72.4 / 77.5. Since 0.22.0 no memory is retired on similarity, all
  5,882 turns stay live, and the shipped default scores 76.0 / 81.7, the same
  scores as the 0.21.0 run with merging raised to 0.98
  ([`results_locomo_dedup098_summary.json`](results_locomo_dedup098_summary.json)).
- Retrieval at 0.21.0 was identical to 0.19.0 (same per-question hits): 0.20
  and 0.21 did not change ranking for stores without summaries. 0.23.0, 0.24.0
  and 0.25.0 did not change it either with default settings.
- Search latency at 0.21.0, 10k memories, worst-case text length, idle
  Apple-silicon laptop: p50 32 ms / p95 35 ms with rerank off, 176 / 181 ms
  with rerank on (`search_bench.py`). On 0.23.0 code the same run gave p95
  192.6 ms with rerank on, against 192.5 ms on 0.21 code in that session.
- Docker mode (Qdrant + Neo4j + HTTP embeddings) has no accuracy benchmark.
- QA scores move 1-2 points overall between runs with identical contexts, and
  up to 5 points on the 57 multi-hop questions.

## Reproducing the comparison

```bash
uv sync --extra embedded --dev
# datasets into benchmarks/data/ (gitignored): locomo10.json, longmemeval_s.json (see below)
uv run --extra embedded python benchmarks/locomo_bench.py benchmarks/data/locomo10.json \
  --summary benchmarks/results_locomo_summary.json                       # collivind, limit 10
uv run --extra embedded python benchmarks/locomo_bench.py benchmarks/data/locomo10.json --top-k 5,10,50 \
  --out benchmarks/data/systems/collivind_locomo_top50.jsonl             # for session ranking
uv run --extra embedded python benchmarks/locomo_bench.py benchmarks/data/locomo10.json --top-k 5,10,50 \
  --search rerank=false --out benchmarks/data/systems/collivind_norerank_locomo_top50.jsonl
uv run --extra embedded python benchmarks/baselines.py locomo benchmarks/data/locomo10.json benchmarks/data/systems
uv run --extra embedded python benchmarks/baselines.py lme benchmarks/data/longmemeval_s.json benchmarks/data/systems
uv run python benchmarks/compare.py benchmarks/data/locomo10.json benchmarks/data/longmemeval_s.json \
  benchmarks/data/systems --out benchmarks/results_comparison.json
```

MemPalace's ranking files (`mempalace_*.json` in the systems directory) come
from its own scripts at commit `87ae502`: `benchmarks/locomo_bench.py` with
`--granularity session|dialog`, `--mode raw|hybrid`, `--top-k 5|10|50`, and
`benchmarks/longmemeval_bench.py` in `raw` and `hybrid_v4` modes, converted to
ids only. Run them with `HOME` redirected to a scratch directory and do not run
its `init` or hook installers.

QA: `uv run --extra embedded python benchmarks/locomo_summary_qa.py
benchmarks/data/locomo10.json SUMMARIES.json --work benchmarks/data/qa --qa
--model haiku --arms hook_old,hook_default,search30,hook_default_summ,search30_summ,full,oracle`
(about 4,200 Claude CLI calls; add `--cache cache_run2.jsonl` for a repeat).
`SUMMARIES.json` holds agent-written session summaries and is not committed.

# Detailed results and history

The sections below are collivind's own measurements as each change landed.
Where they give a figure for an earlier version, the tables above supersede it
for v0.24.0 retrieval and v0.21.0 QA.

## LongMemEval-S through the raw vector store (2026-07)

**Task**: [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (S variant,
500 questions) session-level retrieval. For each question, its haystack
sessions (~50 per question) are ingested into a fresh embedded collivind
store; the question text is the search query; the score is **Recall@5** —
whether an evidence session appears in the top 5 retrieved sessions.

**Mode**: *raw*. Each conversation turn is embedded in-process and sessions
are ranked by their best-scoring turn, calling the vector store directly. No
LLM anywhere in the pipeline, no API keys, no reranking, no keyword
heuristics, no per-question tuning. This bypasses `MemoryManager`.

### Results

**LongMemEval-S, session-level Recall@5, raw mode (no LLM): 98.0%** on all
500 questions with `BAAI/bge-small-en-v1.5` (collivind's default embedding
model), standard uncleaned split, nothing excluded. That includes the 30
abstention (`_abs`) questions, which LongMemEval's own retrieval eval skips;
without them the figure is 98.3% (462/470). Measured 2026-07-07; per-question outcomes
in [`results_longmemeval_r5_bge.jsonl`](results_longmemeval_r5_bge.jsonl).

| Question type | bge-small (default) | all-MiniLM-L6-v2 | Questions |
|---|---|---|---|
| knowledge-update | 100.0% | 97.4% | 78 |
| multi-session | 97.7% | 89.5% | 133 |
| single-session-assistant | 100.0% | 100.0% | 56 |
| single-session-preference | 96.7% | 93.3% | 30 |
| single-session-user | 98.6% | 87.1% | 70 |
| temporal-reasoning | 96.2% | 89.5% | 133 |
| **overall** | **98.0%** | **91.8%** | **500** |

Both columns are the same raw pipeline — the only variable is the embedding
model (MiniLM baseline: [`results_longmemeval_r5.jsonl`](results_longmemeval_r5.jsonl),
measured at commit `a02bc89`). We publish the model-selection process too:
`all-mpnet-base-v2` was screened and eliminated (81.5% on a 27-question
subset, at ~15x the compute). No per-question tuning, no heuristics, no
reranking anywhere. This harness measures the raw vector store only; the
engine's hybrid keyword + rerank stage (0.19.0) is measured through
`MemoryManager` in [its own section](#hybrid-candidates-and-cross-encoder-rerank-0190).

## Reproducing

```bash
git clone https://github.com/maiiasleptcova/collivind.git
cd collivind
uv sync --extra embedded --dev

# dataset (public, ~278 MB)
mkdir -p benchmarks/data
curl -L "https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s" \
  -o benchmarks/data/longmemeval_s.json

uv run python benchmarks/longmemeval_bench.py benchmarks/data/longmemeval_s.json
```

Runtime is roughly 8 minutes on an Apple-silicon laptop (local embeddings,
no network). Per-question outcomes land in
`benchmarks/results_longmemeval_r5.jsonl`.

## LoCoMo turn-level retrieval through the full engine

**Task**: [LoCoMo](https://github.com/snap-research/locomo) (`locomo10.json`,
10 conversations, 5,882 turns, 1,986 questions). Unlike the LongMemEval
harness above, which calls the vector store directly, this one goes through the
product path. Every turn is stored with `MemoryManager.add_memory`, which runs
dedup and supersession, enrichment and contradiction detection. Every question
is asked through `MemoryManager.search`, which applies the similarity
threshold, graph expansion and temporal decay. Each run uses a fresh
embedded-mode store in a temp dir, with one project per conversation and the
embed daemon off. The memory text is
`[<session date>] <speaker>: <turn text> [shares a photo: <caption>]`.

**Metrics**: LoCoMo ships gold `evidence` turn ids (`D<session>:<turn>`).
**hit@k** asks whether any evidence turn is among the top-k memories.
**recall@k** is the fraction of the question's evidence turns that are among
the top-k memories. These are retrieval-only metrics: no LLM is involved and no
API key is needed.

**Categories**: LoCoMo stores them as integers. They map as 1 multi-hop,
2 temporal, 3 open-domain, 4 single-hop and 5 adversarial. The README does not
define them; this mapping comes from the eval code, as worked out in
[locomo#29](https://github.com/snap-research/locomo/issues/29). Category 5
questions have no gold answer, only `adversarial_answer`, so they are reported
on their own row and left out of "overall", which matches how Mem0 and Zep
report.

**strict hit@k** (added in 0.19.0) counts a hit only when a returned
memory's text *is* an evidence turn's text. Plain hit@k credits a memory
with every turn it superseded through near-duplicate dedup, even though the
text returned is the later turn; strict does not.

The current ranking (hybrid candidates + rerank, introduced in 0.19.0) is in
the [next section](#hybrid-candidates-and-cross-encoder-rerank-0190); its
0.19.0-0.21.0 run is committed as [`results_locomo_021.jsonl`](results_locomo_021.jsonl)
and [`results_locomo_021_summary.json`](results_locomo_021_summary.json), and
the 0.24.0 run (no near-duplicate merging) as
[`results_locomo.jsonl`](results_locomo.jsonl) and
[`results_locomo_summary.json`](results_locomo_summary.json).
The table below is the 0.18.0 ranking, which `[search] rerank = false`
reproduced question for question through 0.21.0
([`results_locomo_rerank_off_summary.json`](results_locomo_rerank_off_summary.json)).
Since 0.22.0 keeps every turn live, `rerank = false` now scores 59.3 / 69.8
strict instead of 57.6 / 67.2
([`results_locomo_rerank_off_024_summary.json`](results_locomo_rerank_off_024_summary.json)).

### Results before 0.19 (full run, bge-small-en-v1.5, base commit `eaeacbb`, 2026-11-23)

| Category | Questions | hit@5 | recall@5 | hit@10 | recall@10 |
|---|---|---|---|---|---|
| single-hop | 841 | 61.1% | 59.8% | 71.1% | 69.7% |
| multi-hop | 282 | 59.6% | 32.0% | 71.3% | 43.1% |
| temporal | 321 | 62.3% | 59.5% | 72.3% | 69.6% |
| open-domain | 92 | 40.2% | 28.1% | 48.9% | 38.2% |
| **overall (1–4)** | **1,536** | **59.8%** | **52.7%** | **70.1%** | **62.9%** |
| adversarial (5) | 446 | 37.2% | 36.5% | 51.8% | 51.1% |

- The run took 229 s on an Apple-silicon laptop: 210 s of ingest, with local
  embeddings and no network. The rows hold ids and scores only: no dataset
  text, which is CC BY-NC. Strict hit@5 / hit@10 for this ranking are 57.6% /
  67.2%: in 44 of the 1,536 questions the evidence turn's text had been
  replaced by a later near-duplicate (cosine ≥ 0.92).
- Of the 1,986 questions, 4 have no evidence ids and are skipped, so 1,982 are
  scored. Two more cite a turn id that does not exist; they are scored on the
  ids that do resolve. Evidence ids are normalised before matching: one entry
  lists several ids, and one is zero-padded (`D30:05`).
- Dedup is part of what is measured. The 5,882 turns became 5,539 live
  memories. The other 343 were rejected as exact duplicates or superseded a
  near-duplicate. The harness follows each memory's `superseded_by` chain to
  the live memory and checks that every one of the 5,882 turn ids is still
  reachable from a live memory, so no evidence turn id is lost to dedup (its
  text can be: see strict hit@k).
- Nothing benchmark-specific is stored. The harness keeps the
  memory→turn map on its own side, so the embedded text is exactly what that
  turn would produce for a user.
- Every question returned the full 10 results, so the similarity threshold
  never cut a result list short.
- Smoke mode (`--limit 50`, the first 50 questions, all from the first
  conversation) runs in about 20 s. It scores 48 questions, with hit@5 70.8%
  and hit@10 77.1%. It is a regression check only, not a benchmark figure.

### Why this is below the LongMemEval number

The two harnesses differ in granularity and in pipeline: per session through
the raw vector store, against per turn through the full engine. A free check
separates the two. Map each of the top-k LoCoMo turns to its session, and the
same run scores **84.6% at k=5 and 92.4% at k=10** (the session of an evidence
turn is among the sessions of the top-k turns; a different definition from the
session hit@k in the comparison tables at the top, which ranks sessions and
takes the top k of them). Most of the gap is therefore
the stricter turn-level target, not the engine. That figure is still not the
same metric as LongMemEval's top-5-sessions R@5. The obvious ways to improve
turn-level hit rate are a hybrid keyword channel, query-time date handling
for temporal questions, and a session-summary memory stored next to the
turns. None of them is in this run.

### Caveats against published LoCoMo numbers

Published LoCoMo figures are **QA accuracy**: Mem0's LLM-judge J score of
66.9 (graph variant 68.4; [paper](https://arxiv.org/abs/2504.19413)), Zep's corrected 75.1
([blog](https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/)),
and Letta's filesystem agent at 74.0 ([blog](https://www.letta.com/blog/benchmarking-ai-agent-memory)). Those measure an answering model on top of retrieval, each with its
own prompts, judge and reader model. **Retrieval hit@k is not comparable to
them**; since 0.21.0 they are listed in a separate table at the top and never
ranked against measured rows. The dataset also has known
label noise: a [third-party audit](https://dev.to/penfieldlabs/we-audited-locomo-64-of-the-answer-key-is-wrong-and-the-judge-accepts-up-to-63-of-intentionally-33lg)
found about 6% of the answer keys wrong.

### Optional QA mode in `locomo_bench.py` (not run; the QA numbers in this file come from `locomo_summary_qa.py`)

```bash
uv pip install anthropic
ANTHROPIC_API_KEY=... uv run python benchmarks/locomo_bench.py benchmarks/data/locomo10.json --qa [--judge-model claude-haiku-5-5]
```

For each non-adversarial question, QA mode sends the top-k retrieved turns to
a Claude model for a short answer. A second call to the same model then grades
that answer against the gold answer (CORRECT/WRONG), and the result is
reported as `correct`. This `--qa` mode of `locomo_bench.py` needs an API key, is off by default and
has **not been run for this document**. With the default `claude-haiku-5-5` ($0.10/$0.50 per M
tokens), a full run makes about 3,100 calls. At roughly 1.5k input and ≤0.5k
output tokens per call, that is about **$1–2**. With `claude-opus-5-5` the
same run would cost about $40–80. Even then, the prompts and the judge differ
from Mem0's and Zep's, so the earlier caveat still applies.

### Reproducing

```bash
mkdir -p benchmarks/data
curl -L https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json \
  -o benchmarks/data/locomo10.json          # 2.8 MB, CC BY-NC 4.0 (non-commercial)
uv run --extra embedded python benchmarks/locomo_bench.py benchmarks/data/locomo10.json --limit 50   # smoke, ~20 s
uv run --extra embedded python benchmarks/locomo_bench.py benchmarks/data/locomo10.json \
  --summary benchmarks/results_locomo_summary.json                                                   # full, ~4 min
```

`benchmarks/data/` is gitignored. Because of the dataset licences, LoCoMo and
LongMemEval data are never committed.

## Hybrid candidates and cross-encoder rerank (0.19.0)

**What changed.** Search now has a second stage, all local (no LLM, no API
key). A pool of 50 candidates is fused by reciprocal rank (k = 60) from the
dense top 50 and a keyword (BM25) top 50: SQLite FTS5 in embedded mode, a
Neo4j full-text index in docker mode. The best `limit` graph/entity-only
candidates are added. Each pool candidate is scored against the raw query by
`cross-encoder/ms-marco-MiniLM-L-6-v2` (22M parameters, 256-token window).
The score is `(sigmoid(logit) × 0.7 + min(graph, 1) × 0.3) × temporal_decay`:
the squashed cross-encoder score takes the cosine's place in the existing
formula, so graph links and recency keep their weight. If no pool candidate
reaches logit 0, the model's own "relevant" boundary, the first-stage
(0.18.0) ranking is served. It is also served when the reranker is missing,
still loading, slow, or returns an error or non-finite scores.
`[search] rerank = false` reproduces 0.18.0 exactly; a golden test pins that,
and on LoCoMo the rerank-off run returns the same ids as 0.18.0 for all
1,982 questions.

### LoCoMo, through `MemoryManager.search`, 1,536 non-adversarial questions

| Arm | strict hit@5 | strict hit@10 | hit@5 | hit@10 | recall@5 | recall@10 |
|---|---|---|---|---|---|---|
| 0.18.0 ranking (`rerank = false`) | 57.6 | 67.2 | 59.8 | 70.1 | 52.7 | 62.9 |
| rerank, dense-only pool (`lexical = false`) | 70.8 | 76.2 | 73.2 | 79.2 | 65.8 | 72.0 |
| **0.19.0 default (hybrid pool + rerank + recall cutoff)** | **72.4** | **77.5** | **74.7** | **80.5** | **67.2** | **73.3** |

| Category (0.19.0 default) | n | strict hit@5 | strict hit@10 | before (strict) |
|---|---|---|---|---|
| single-hop | 841 | 75.9 | 81.1 | 59.2 / 68.6 |
| multi-hop | 282 | 69.1 | 75.2 | 57.8 / 69.1 |
| temporal | 321 | 74.1 | 77.6 | 58.9 / 67.6 |
| open-domain | 92 | 44.6 | 52.2 | 38.0 / 46.7 |
| adversarial (5, not in overall) | 446 | 55.6 | 65.9 | 35.9 / 49.1 |

Run on the final commit, 2026-11-25, Apple-silicon laptop, embed daemon off
(the reranker loads in-process), `HF_HUB_OFFLINE=1`, questions asked through
the recall path (`min_rerank_score` = the default `recall_min_score`): 303 s
against 168 s for rerank off. Reproduce with
`uv run --extra embedded python benchmarks/locomo_bench.py benchmarks/data/locomo10.json`
and `--search rerank=false` / `--search lexical=false` for the other arms.

An offline estimate over raw turns (reranking an RRF(dense, BM25) top 50)
was 76.4 / 82.2. The gap has known parts. In 36 (hit@5) and 45 (hit@10)
questions the evidence turn's text was replaced by a near-duplicate at
ingest; those count as hits by id but not by text (2.3 and 2.9 points). The
relevance gate costs another 0.9 / 0.6 points here (below); the recall
cutoff costs nothing measurable.

**How the gate was chosen.** With the plain formula, LongMemEval turn hit@10
fell (83.3 → 80.0, 5 losses against 2 wins). In the losses the cross-encoder
scored every candidate near 0 (sigmoid ≤ 0.003). The questions were indirect
("any tips on what to look for in a new guitar?" where the answer turn is the
user's earlier mention of their guitars), and the model's order among texts
it found irrelevant threw away a dense ranking that had the answer at rank
0–8. Coding prompts are often indirect in the same way. Two fixes were
declared before looking at any pool data: the gate above, and a blend of
cosine back into the score at a fixed weight of 0.5. Both were scored offline
on logged pools, with no sweep. Strict hit@5 / hit@10:

| Formula | LoCoMo (1,536) | LongMemEval seed 0 (90) | LongMemEval seed 1 (90, 69 unseen) |
|---|---|---|---|
| first stage (0.18.0) | 57.6 / 67.2 | 74.4 / 83.3 | 82.2 / 91.1 |
| rerank, plain formula | 73.2 / 78.1 | 74.4 / 80.0 | 85.6 / 91.1 |
| rerank + gate (shipped) | 72.3 / 77.5 | 75.6 / 83.3 | 86.7 / 93.3 |
| rerank + cosine blend | 71.7 / 78.4 | 74.4 / 83.3 | 86.7 / 92.2 |

The gate was kept because it is best at k = 5 (what the prompt hook injects)
on all three sets, and because it reuses the fallback path that is already
tested. LongMemEval "seed 1" is a second stratified sample (seed 1); 21 of
its 90 questions overlap seed 0.

### LongMemEval-S through `MemoryManager`, turn level

Session R@5 is saturated (about 98%) and cannot show a ranking change.
[`longmemeval_engine.py`](longmemeval_engine.py) adds **turn_hit@k**: one of
the dataset's `has_answer` turns, by text, is among the top-k memories.
Every turn is stored with `add_memory`; the sample is 15 questions per type
(seed 0, abstention excluded, 90 questions), the same sample as the
2026-11-25 evaluation. Both arms search the same store through the recall
path (the default cutoff is on; it is inert with rerank off).

| Arm (90 questions) | session R@5 | turn hit@5 | turn hit@10 |
|---|---|---|---|
| rerank off (0.18.0 ranking) | 97.8 | 74.4 | 83.3 |
| **0.19.0 default** | **97.8** | **75.6** | **83.3** |

| Type (15 each) | session R@5 on / off | turn hit@5 on / off | turn hit@10 on / off |
|---|---|---|---|
| knowledge-update | 100.0 / 100.0 | 86.7 / 86.7 | 93.3 / 100.0 |
| multi-session | 100.0 / 100.0 | 93.3 / 86.7 | 100.0 / 100.0 |
| single-session-assistant | 100.0 / 100.0 | 66.7 / 60.0 | 73.3 / 66.7 |
| single-session-preference | 100.0 / 100.0 | 80.0 / 80.0 | 93.3 / 93.3 |
| single-session-user | 100.0 / 100.0 | 66.7 / 66.7 | 66.7 / 66.7 |
| temporal-reasoning | 86.7 / 86.7 | 60.0 / 66.7 | 73.3 / 73.3 |

621 s for both arms. Reproduce with
`uv run --extra embedded python benchmarks/longmemeval_engine.py benchmarks/data/longmemeval_s.json --per-type 15`.

Rows (ids and scores only):
[`results_longmemeval_engine.jsonl`](results_longmemeval_engine.jsonl),
summary [`results_longmemeval_engine_summary.json`](results_longmemeval_engine_summary.json).
With 90 questions one question is 1.1 points.

### Recall relevance cutoff and hook depth (0.19.0)

The prompt hook now recalls up to `[hooks] recall_limit = 20` memories, up
from a hard-coded 5. Mem0's own LoCoMo eval retrieves 30 per speaker, and
the QA sample below scores 60.7% at 5, 66.0% at 10 and 76.3% at 30. At 20,
a prompt unrelated to everything stored would fill all 20 slots, so recall
gets a cutoff. `[search] recall_min_score = 0.00002` drops a memory when
sigmoid(cross-encoder logit) is below it. It applies after ordering (gated
or reranked), so recall can return fewer than `limit` memories, or none;
the hook then prints nothing. It applies only on the recall path
(`get_context`: the prompt hook and `collivind_get_context`), only when the
reranker actually ran, and never to explicit search. The LoCoMo numbers in
this section are measured with the cutoff on, because the harness asks
through the recall path.

**Choosing the default.** Cross-encoder scores were logged for every
returned candidate through the real engine (limit 10). LoCoMo barely
separates the two cases. Evidence turns score at the median 0.977
(p10 0.087), and other turns score at the median 0.294 (p10 0.0018),
because they come from the same conversation. Adversarial (category 5)
questions are about the conversation too: their best-candidate median is
0.953. So LoCoMo can only bound the cost:

| cutoff | strict hit@5 | strict hit@10 | kept of 10 (cat 1–4) | no result (cat 1–4) | kept of 10 (cat 5) |
|---|---|---|---|---|---|
| 0 (off) | 72.3 | 77.5 | 10.0 | 0.0% | 10.0 |
| **0.00002** | **72.4** | **77.5** | **10.0** | **0.0%** | **10.0** |
| 0.0001 | 72.5 | 77.3 | 9.9 | 0.0% | 9.9 |
| 0.0003 | 72.5 | 77.4 | 9.7 | 0.1% | 9.6 |
| 0.001 | 72.3 | 77.0 | 9.5 | 0.2% | 9.0 |
| 0.003 | 71.7 | 76.2 | 9.0 | 0.7% | 8.1 |
| 0.01 | 71.2 | 75.0 | 8.4 | 1.2% | 7.0 |
| 0.1 | 69.0 | 71.5 | 6.5 | 3.5% | 4.7 |
| 0.5 | 63.5 | 65.2 | 4.4 | 9.4% | 2.8 |

Up to 0.001 the cost stays within 1 point of strict hit@10. LoCoMo is
conversational and the reranker is MS MARCO-trained, so the cutoff was also
checked against a synthetic store of 20 coding memories (decisions, errors,
snippets across several projects) with 10 coding prompts that each target
one memory and 10 prompts unrelated to all of them, at limit 20:

| cutoff | relevant: target kept | relevant: no result | unrelated: mean kept | unrelated: no result |
|---|---|---|---|---|
| 0 (first stage, or rerank without cutoff) | 10 / 10 | 0 | 20 | 0 / 10 |
| 0.00001 | 10 / 10 | 0 | 20 | 0 / 10 |
| **0.00002** | **10 / 10** | **0** | **0.2** | **8 / 10** |
| 0.0001 | 10 / 10 | 0 | 0.1 | 9 / 10 |
| 0.0003 | 9 / 10 | 1 | 0.1 | 9 / 10 |
| 0.001 | 8 / 10 | 2 | 0.0 | 10 / 10 |

Relevant coding targets scored from 0.00016 to 0.9998, and the indirect
phrasings sat lowest: "how do we decide if two products are duplicates
after a rebuild" → 0.00016, "how do I wipe and recreate my local database"
→ 0.00044. Unrelated prompts score at the model's floor, 1.1e-5 to 1.4e-5
(sigmoid of a logit near −11.3). Two were exceptions: "what's the time
complexity of quicksort?" scored 2.3e-5 and "convert this CSV to JSON"
scored 8.4e-4.

LongMemEval decides between "just above the floor" and anything higher.
The first default tried, 0.0001, passed LoCoMo (72.5 / 77.3) but cost
LongMemEval session R@5 97.8 → 94.4 and turn hit@10 83.3 → 80.0 through the
real engine. In those questions ("any tips on what to look for in a new
guitar?") the answer turn itself scores below 0.0001: the same indirect
matches the relevance gate keeps for. Counting questions whose best answer
turn falls below the cutoff, on logged pools:

| cutoff | LME seed 0 (90) | LME seed 1 (90) |
|---|---|---|
| 0.00001 | 0 | 0 |
| 0.000015 | 2 | 0 |
| **0.00002** | **2** | **0** |
| 0.00003 | 4 | 1 |
| 0.0001 | 7 | 5 |

Two seed-0 answer turns score at the floor itself, the same as text
unrelated to the query. No cutoff can keep them and still empty unrelated
prompts. **0.00002 was taken**: just above the floor. It costs nothing
measurable on LoCoMo and keeps every coding target. It empties 8 of 10
unrelated coding prompts (the other two recall one memory each instead of
20). On LongMemEval it changes nothing measurable: the two floor-level
answer turns were not in the top 10 anyway, and the turn and session
numbers below are the same with and without it. Raise it to cut more noise at the price of indirect matches, or set
0 to disable. **The coding check is small (20 memories, 20 prompts written
for it) and is a sanity check, not a benchmark**; the score scale of a
different `rerank_model` needs its own cutoff.

**Injected tokens at hook depth and budget.** These come from the real
`get_context`, with tokens counted as get_context's budget estimates them
(len/4). The hook now defaults to `[hooks] recall_limit = 20` and
`recall_max_tokens = 2400`; it was 5 memories and 800 tokens before.
`hook user-prompt --max-tokens` still overrides the budget. The recall
cutoff runs before the budget is packed. Two stores were measured:
- LoCoMo: 150 questions over two conversations; memories have a median of
  164 characters, about 41 tokens.
- A synthetic coding-length store: 48 memories, each built from four joined
  coding facts, median 408 characters, about 102 tokens. It was queried with
  the 10 relevant and 10 unrelated coding prompts from the cutoff check.

| Store / prompts | limit, budget | memories injected | tokens (mean / max) | nothing recalled |
|---|---|---|---|---|
| LoCoMo | 5, 800 (old default) | 5.0 | 316 / 433 | 0 / 150 |
| LoCoMo | 10, 800 | 9.9 | 592 / 798 | 0 / 150 |
| LoCoMo | 20, 800 | 13.7 | 773 / 811 | 0 / 150 |
| LoCoMo | **20, 2400 (new default)** | **19.8** | **1,098 / 1,548** | 0 / 150 |
| coding, relevant | 5, 800 (old default) | 5.0 | 551 / 601 | 0 / 10 |
| coding, relevant | 20, 800 | 6.7 | 737 / 804 | 0 / 10 |
| coding, relevant | **20, 2400 (new default)** | **11.9** | **1,313 / 2,241** | 0 / 10 |
| coding, unrelated | 5, 800 (old default) | 0.8 | 83 / 507 | 8 / 10 |
| coding, unrelated | **20, 2400 (new default)** | **1.4** | **146 / 1,024** | **8 / 10** |

At 800 tokens, depth 20 was capped at about 6.7 coding-length memories. At
2,400 a relevant coding prompt now costs about 1,300 tokens on average
(about 12 memories; the cutoff, not the budget, trims the rest) and at most
about 2,240. An unrelated prompt usually costs nothing: 8 of 10 recalled
nothing, and the other two recalled a few memories.

### End-to-end QA on LoCoMo (300-question sample, from the 2026-11-25 evaluation)

**Not comparable to vendor-published LoCoMo scores.** This is a 300-question
sample (seed 0, categories 1–4). The reader and the judge are both Claude
Sonnet 5.5; Mem0's published runs use gpt-4o-mini. The judge prompt is
Mem0's `ACCURACY_PROMPT` verbatim, and there is one reader call per question.
The binomial 95% CI is about ±5 points. "Hybrid + rerank" here is the
offline estimate over raw turns (RRF(dense, BM25) top 50 reranked by the
same cross-encoder, no gate), not 0.19.0's engine path.

| Context given to the reader | overall | single-hop | multi-hop | temporal | open-domain |
|---|---|---|---|---|---|
| n | 300 | 167 | 57 | 54 | 22 |
| collivind top 5 (what the UserPromptSubmit hook injects) | 60.7 | 72.5 | 33.3 | 57.4 | 50.0 |
| hybrid + rerank, top 5 | 71.7 | 82.6 | 38.6 | 74.1 | 68.2 |
| collivind top 10 (search default) | 66.0 | 76.6 | 38.6 | 68.5 | 50.0 |
| hybrid + rerank, top 10 | 73.3 | 83.2 | 47.4 | 74.1 | 63.6 |
| collivind top 30 | 76.3 | 84.4 | 52.6 | 77.8 | 72.7 |
| hybrid + rerank, top 30 | 78.0 | 89.2 | 49.1 | 77.8 | 68.2 |
| collivind top 50 | 77.3 | 84.4 | 59.6 | 81.5 | 59.1 |
| hybrid + rerank, top 50 | 77.0 | 86.8 | 52.6 | 79.6 | 59.1 |
| full conversation in context | 86.0 | 92.8 | 77.2 | 83.3 | 63.6 |
| oracle (gold evidence turns only) | 88.7 | 94.6 | 68.4 | 90.7 | 90.9 |

Paired exact McNemar tests on the same questions: at top 5, rerank beats
the engine (45 wins to 12, p = 0.00001); at top 10 too (p = 0.005). At top
30 (p = 0.49) and top 50 (p = 0.88) there is no difference. So rerank
matters at small k, and context depth is a separate lever.

### Docker mode

The keyword channel is a Neo4j full-text index on `Memory.content`
(`memory_content_fulltext`). `initialize()` creates it, and a search on an
older store that finds it missing creates it too; Neo4j fills it from the
existing memories in the background. The reranker is `POST /rerank` on the
embeddings container. An image built before 0.19 has no such endpoint and
search keeps the first-stage ranking until `collivind docker up` rebuilds
it. Checked end to end on throwaway containers (Neo4j 5.26, Qdrant 1.19.2,
the rebuilt embeddings image, 768 MB limit, about 455 MB resident with both
models): the keyword-only hit comes back reranked, 57–72 ms per search
warm, `/rerank` of 50 texts about 64 ms. The LoCoMo and LongMemEval numbers
above are embedded mode only; docker-mode accuracy was not benchmarked, and
neither was the cost of the extra `get_memory` round trips (up to about 50)
per search on Neo4j at scale.

## Summary memories (0.20.0)

A summary memory is an agent-written list of dated facts over one session's
memories (or a named topic), linked to each member by `SUMMARIZES`. At recall
the best summaries for the query are ranked against each other by their best
fact line; those the reranker judges relevant (best-line logit at least 0)
come first, then their most relevant members merged by score with the best
other memories (see README, *How It Works*). This differs from the offline
"routed" arm in the 2026-11-25 evaluation in three ways: best-line scoring
and 20 dense summary candidates (chosen from the retrieval check below), and
the relevance gate and score ordering (added after code review so an
off-topic summary cannot lead a recall). Collivind never writes summary text: **every summary costs one agent
call per session at save time** (the agent reads the session's memories with
`collivind_summarize` and writes the facts). That cost is not in the numbers
below.

### LoCoMo QA through `MemoryManager` (300-question sample, 2026-11-25)

Same sample, reader, judge and prompts as the end-to-end QA above (seed 0,
categories 1-4, Claude Sonnet 5.5 reader and judge through the Claude CLI,
Mem0's judge prompt). Every turn is added with `add_memory` (one session id
per LoCoMo session); the summaries are the 272 written by Sonnet 5.5 from
the session text alone in the 2026-11-25 evaluation (mean 327 words, about
45% of a session), stored with `save_summary`. Both arms run on the same code
and store: the turns-only searches run before any summary is saved.
`benchmarks/locomo_summary_qa.py` reproduces it; results (ids and verdicts
only) in `results_locomo_summary_qa.json`.

| Context given to the reader | words | overall | single-hop | multi-hop | temporal | open-domain |
|---|---|---|---|---|---|---|
| n | | 300 | 167 | 57 | 54 | 22 |
| turns only, `search(limit=50)` | 1,648 | 75.7 | 85.6 | 56.1 | 72.2 | 59.1 |
| with summaries, `search(limit=28)`: 3 summaries + their best members + other turns | 1,803 | **83.7** | 93.4 | 57.9 | 85.2 | 72.7 |
| prompt hook at 800 tokens (`get_context`, limit 20; never a shipped default: 0.18 used limit 5 at 800 tokens, 0.19+ uses limit 20 at 2,400), turns only | 560 | 74.3 | 84.4 | 49.1 | 74.1 | 63.6 |
| prompt hook at 800 tokens, with summaries | 569 | **81.3** | 93.4 | 47.4 | 85.2 | 68.2 |

Paired exact McNemar: with summaries vs turns only, 32 questions to 8,
p = 0.0002; at the hook's 800-token budget, 38 to 17, p = 0.007. These arms
were measured before the hook default rose to 2,400 tokens
(`[hooks] recall_max_tokens`) and were not re-run at 2,400. The routed context's
gold-session summary is among the 3 returned for 270 of 300 questions.

**Multi-hop barely moved here** (57.9 vs 56.1), unlike the offline estimate
in the evaluation (64.9 vs 52.6), and is below the 62% this work aimed for.
The contexts are not the reason: for the 57 multi-hop questions the share of
gold sessions among the routed summaries is the same as offline, and paired
against the offline routed arm the engine's answers differ on 3 vs 7
questions (p = 0.34). With 57 questions one question is 1.8 points and the
95% CI is about ±13, so the multi-hop column cannot separate these arms.
Not tuned further.

**What was changed to get here, and why (measured without the reader).**
The engine's cross-encoder reads 256 tokens, so a 330-word summary scored
whole is judged on its first facts: the gold session's summary reached the
top 3 for 207 of 300 questions (259 at 512 tokens). Scoring each summary by
its best line gives 277 at 256 tokens, without changing how ordinary
memories are scored. The 20 dense summary candidates come from the same
check (top 10: 245, top 20: 271, all: 277); a LoCoMo conversation has at
most 35 summaries, so on a store with hundreds of summaries the dense
prefilter matters more than here. Line scoring is capped at 300
cross-encoder pairs per search.

**Caveats.** One reader run; the binomial 95% CI is about ±5 points overall
and ±13 on multi-hop. Verdicts are cached by prompt, one per prompt. The
summaries came from Sonnet 5.5 with a fixed prompt; an agent summarising
coding sessions mid-task will write different ones. Measured on base `6651c12`; the later base commit
changes a test fixture only. Embedded mode only; routing on Neo4j costs one
round trip per member read (up to 120 per search). Routing adds about 150 ms
median per prompt recall on a laptop (127 to 279 ms, 60 summaries in the
project); ten unrelated prompts on the same store recalled nothing, with or
without summaries.

## Which public memory benchmarks exist (2026-11 survey)

| Benchmark | License | Size | Measures | Gold ids for retrieval | Official scoring |
|---|---|---|---|---|---|
| [LoCoMo](https://github.com/snap-research/locomo) | CC BY-NC 4.0 | 10 convs, ~600 turns each, 1,986 Qs (1,540 non-adversarial, 1,536 of them with usable evidence ids) | single-hop, multi-hop, temporal, open-domain, adversarial | yes, turn-level | LLM judge in published work (Mem0 J score) |
| [LongMemEval](https://github.com/xiaowu0162/LongMemEval) | MIT | 500 Qs; S ≈115k tokens / ~40–50 sessions per Q, M ≈1.5M tokens | extraction, multi-session, temporal, knowledge update, abstention | yes, session-level (and `has_answer` turns) | GPT-4o judge |
| [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) | MIT | 146 long-context rows, each with many queries (77 MB) | accurate retrieval, test-time learning, long-range understanding, conflict resolution | not documented | mostly EM / substring EM; LLM judge for some splits |
| [BEAM](https://github.com/mohammadtavakoli78/BEAM) | data CC BY-SA 4.0, code MIT | 100 convs, 2,000 Qs, 128K–10M tokens | 10 abilities, including contradiction resolution, event ordering, knowledge update, abstention | the paper mentions source ids; not confirmed in the release | LLM-judged nugget scoring |
| [HaluMem](https://github.com/MemTensor/HaluMem) | CC BY-NC-ND 4.0 | 20 users, 160k–1M tokens each, 3,467 Qs | extraction, update and QA hallucination/omission | yes, memory-point level | LLM judge |

**Why LoCoMo and LongMemEval.** Both are short enough to run locally in
minutes. Both ship gold evidence ids, so they can be scored with no LLM at
all. Between them they cover the abilities a coding-agent memory needs:
single-hop and multi-hop fact recall, temporal questions and knowledge
updates. They are also the two that Mem0, Zep and Letta publish numbers on.

**Why not the others, for now.** MemoryAgentBench feeds book-length contexts
and scores answers, which tests a long-context reader more than a memory
store. BEAM's 1M–10M-token conversations would take hours of local embedding,
and its released files do not clearly include evidence ids. HaluMem's
no-derivatives licence and its focus on LLM extraction quality make it a later
step, once collivind's `extract` path is the thing under test. BEAM's
contradiction-resolution and knowledge-update probes are the natural next
addition, once the contradiction work in progress has landed.

## Search latency at 10k memories

Design target: search under 500 ms at 10k memories. Reproduce with:

```bash
uv run python benchmarks/search_bench.py
```

It seeds 10k memories, each linked to up to 3 entities drawn from a
Zipf(s=1) distribution over 400 entities (the top entity sits on about 15% of
memories, well past the 20-per-entity expansion limit), into the embedded
SQLite stores in a temp dir. Embeddings come from a token-hash embedder, so
**model latency is excluded**: this measures the store and engine only. It
times 200 searches with `limit=10` and graph expansion on, and leaves the
first (vector cache load) out.

| Backend (10k memories) | p50 before | p95 before | p50 after | p95 after |
|---|---|---|---|---|
| embedded (SQLite) | 117 ms | 148 ms | 32 ms | 41 ms |
| docker (Neo4j 5.26 + Qdrant 1.12) | 1804 ms | 2120 ms | 65 ms | 81 ms |

"Before" is origin/main at v0.11.0; "after" is the batched graph expansion.

**With rerank (0.19.0).** The same script now runs a second arm with the
real cross-encoder loaded in-process over the real pool (dense + keyword
top 50, plus graph-only candidates and the first-stage top `limit`: 60
texts on average at limit 10). Each text is padded
to fill the model's 256-token window, so this is the worst case: real
memories are shorter. Embedded SQLite, 10k memories, 200 queries,
2026-11-25, Apple silicon:

| Arm | p50 | p95 | max |
|---|---|---|---|
| rerank off | 34.9 ms | 40.4 ms | 57.3 ms |
| rerank on (worst-case text length) | 185.6 ms | 214.1 ms | 242.2 ms |
| limit 20 (the hook's new depth), rerank off | 45.6 ms | 58.3 ms | 107.6 ms |
| limit 20, rerank on (pool 70) | 219.2 ms | 281.2 ms | 317.5 ms |

Through the resident embed daemon (what hooks use), a 50-text rerank of
LoCoMo-length turns took about 25 ms warm. The first request after the
daemon starts took about 1 s.
Both were measured 2026-11-19 on an Apple-silicon laptop. The docker row uses
the same data set, 30 queries per pass, against throwaway containers.

## Write-time dedup: 0.22 stops retiring memories on similarity

Before 0.22 a new memory within cosine 0.92 of a live one retired it. In 0.22
only an identical memory (same content, summary, category and tags) is
rejected, and close ones are returned to the agent as `possible_conflicts`.
Measured 2026-11-26 through `MemoryManager`, embedded mode, strict scoring (a
returned memory's text is a gold evidence turn). LoCoMo development
conversations are conv-26/30/41/42/43/44/47 and held-out are conv-48/49/50,
fixed before tuning; the held-out set was run once at the end.

| LoCoMo, 1,536 questions | live memories | hit@5 | hit@10 | dev hit@5 / @10 | held-out hit@5 / @10 |
|---|---|---|---|---|---|
| 0.21, dedup 0.92 | 5,539 of 5,882 | 72.4 | 77.5 | 72.0 / 77.0 | 73.2 / 78.7 |
| 0.21, dedup 0.98 | 5,882 | 76.0 | 81.7 | 76.0 / 81.5 | 76.1 / 82.1 |
| 0.22 defaults | 5,882 | 76.0 | 81.7 | 76.0 / 81.5 | 76.1 / 82.1 |
| 0.22, sentence wording (`LOCOMO_TEMPLATE=sentence`) | 5,882 | 77.7 | 83.4 | 77.2 / 82.9 | 78.7 / 84.5 |

LongMemEval-S through the engine, 90-question sample: session R@5 97.8 in both
versions; turn hit@5 75.6 to 87.8, turn hit@10 83.3 to 94.4.

Synthetic coding-agent pairs (`tests/fixtures/dedup_pairs.json`, run with
`benchmarks/dedup_pairs_bench.py`): 75 restatement pairs and 80 pairs of
different facts. For each pair the second memory is rejected, merged (it
retires the first), surfaced (both kept and the first returned in
`possible_conflicts`), or kept (both kept and the agent is not told).

| | restatements handled | different facts losing a memory |
|---|---|---|
| 0.21 | 52 of 75 (69%): 6 rejected, 33 merged, 13 surfaced | 39 of 80 (49%) |
| 0.22 | 61 of 75 (81%): all surfaced | 0 of 80 |

## Recall precision (0.23.0): a stopping rule, measured and left off

Measured on the 0.21.0 code (0.21 write-time dedup at cosine 0.92), before
0.22 stopped merging near-duplicates; the "0.21" baselines below are that
code, so they differ from the 0.22 figures in the section above.

Goal: the prompt hook should give the same answers for clearly fewer tokens
and inject nothing when nothing is relevant. Split fixed before tuning:
LoCoMo conv-26/30/41/42/43/44/47 for development, conv-48/49/50 held out:
no setting was chosen or changed after held-out questions were scored (they
were scored in three QA runs listed below, all on the same frozen candidate);
LongMemEval never tuned on. Tools:
[`recall_log.py`](recall_log.py), [`recall_sweep.py`](recall_sweep.py),
[`coding_recall.py`](coding_recall.py); all numbers in
[`results_recall_precision.json`](results_recall_precision.json).

**Where the noise comes from.** When no candidate clears the cross-encoder's
logit 0, recall serves the dense order and the 0.00002 cutoff keeps nearly
everything (combined scores ≈ 0.7 × cosine, the flat "score 0.4x" blocks seen
on real stores). A synthetic coding store written for this
([`coding_recall_check.json`](coding_recall_check.json): 356 memories, 6
projects, 115 prompts) has 48 of 50 unrelated prompts on that path, but
relevant prompts land there too: 11 of 65 in that set, and 20 of 54 in a
second prompt set written blind to the scores
([`coding_recall_confirm.json`](coding_recall_confirm.json), 102 prompts).
Two labels in the first set were changed after a blind audit, before the
rules were compared on it: p001 went from no relevant memory to
[m174, m175, m004] and p105 gained m045; every coding number here uses the
corrected labels, and the blind set's labels were never changed.

**Rule tried.** With a confident match, keep memories within
`recall_window` = 12 logits of the best; recall at most 10. With none,
optionally keep only scores ≥ `recall_fallback_min_score` = 0.001. Chosen on
dev and the first coding set; no rule there met both "90% of unrelated
prompts empty" and "95% of relevant kept" (the closest, which also needed a
dense-cosine floor of 0.7, was 92% / 90.8%). The sweep simulated the rule on
a logged top 20 and capped the no-match case at 5; the code checks for a
confident match on the returned list and has no such cap. Every row below
was measured through the code, not the sweep.

| Through the real recall path | 0.21 (20, cutoff only) | window 12, limit 10 | + floor 0.001 |
|---|---|---|---|
| LoCoMo dev: memories / chars per question | 19.9 / 3,698 | 9.6 / 1,903 | – |
| LoCoMo dev: strict hit@10 (kept of 0.21's hits) | 77.1 | 77.0 (795/796) | – |
| Coding, blind set: relevant prompts that keep a relevant memory (of 54) | 53 | 53 | 46 |
| Coding, blind set: tokens, relevant prompts | 2,169 | 1,291 | 932 |
| Coding, blind set: unrelated prompts empty (of 48) / tokens | 1 / 1,360 | 1 / 907 | 24 / 263 |
| LongMemEval (90 q): turn hit@5 / @10, memories returned at 10 | 75.6 / 83.3, 9.3 | 75.6 / 83.3, 8.1 | – |

**QA (Haiku 5.5 reader and judge, the harness above; tokens = words × 2.1,
the convention of the 0.21 comparison).** Paired with the 0.21 hook on the
same questions; 0.21 contexts were regenerated and matched the cached ones
(300/300), so cached answers pair. The candidate ran as `hook_default`; the
script now also pins it as `hook_w12`. Run 2 is a second answer cache: each
candidate prompt was asked again, while the 0.21 arms' run-2 answers come
from the 0.21 comparison's own second run.

| Set | Arm | tokens | accuracy | tokens per correct | vs 0.21 (McNemar) |
|---|---|---|---|---|---|
| dev, 200 q | 0.21 hook | 1,602 | 68.5 | 2,339 | |
| | window 12, limit 10 | 823 | 66.0 | 1,247 | −2.5, p = 0.49 |
| | 0.21 + summaries | 3,253 | 76.5 | 4,252 | |
| | window 12, limit 10 + summaries | 1,972 | 73.5 | 2,683 | −3.0, p = 0.39 |
| **held-out, all 503 q** | 0.21 hook | 1,632 | 73.4 | 2,224 | |
| | **window 12, limit 10** | **863** | **70.0** | **1,233** | **−3.4, p = 0.057** |
| held-out, 100 q, run 1 / run 2 | 0.21 + summaries | 3,310 | 86.0 / 86.0 | 3,848 | |
| | window 12, limit 10 + summaries | 2,054 | 79.0 / 83.0 | 2,600 / 2,474 | −7.0 (p = 0.09) / −3.0 (p = 0.55) |

On the held-out conversations the candidate halves recall tokens (−47%);
its accuracy point estimate is 3.4 points lower (normal-approximation 95% CI
−6.7 to −0.1; exact McNemar p = 0.057). The criterion set in advance was
"not more than 1.5 points lower", and the interval's lower end is well past
that, so it is not met; the dev drop pointed the same way. Which part costs
the answers is not measured: depth is a plausible suspect (on dev, memories
11–20 held the only strict gold turn for 4.4% of questions), but no
window-only arm was run on held-out data, so nothing is claimed for it. The
floor empties about half of unrelated coding prompts, but 7 of the 54
relevant blind prompts (13%) lost every relevant memory.
**So 0.23.0 ships both settings off** (`recall_window = 0`,
`recall_fallback_min_score = 0`, `recall_limit = 20`, which returns exactly
what 0.21 returned) as opt-ins for anyone who prefers fewer tokens. Latency is unchanged (search
bench, 10k memories, p95 192.6 ms rerank on vs 192.5 ms on 0.21 code, same
run). QA spend: 2,761 reader and judge calls.

## Reranker model (0.26.0)

0.26.0 changes the default `[search] rerank_model` from
`cross-encoder/ms-marco-MiniLM-L-6-v2` (6 layers, 23M parameters) to
`cross-encoder/ms-marco-MiniLM-L-12-v2` (12 layers, 33M, Apache-2.0). The
switch was decided by a rule fixed before any accuracy number was looked at,
and it passed every part of it. The other candidates lost on accuracy, on
latency or on both. All numbers and per-question hits (ids only) are in
[`results_reranker_eval.json`](results_reranker_eval.json); the comparison
script is [`rerank_compare.py`](rerank_compare.py).

**Fix found on the way.** sentence-transformers applies a Sigmoid to most
single-label cross-encoders (bge, mxbai, gte, granite), but search reads
logits: the logit-0 gate and `recall_min_score` assume them. Any
non-MS-MARCO `rerank_model` was therefore silently miscalibrated, and its
gate never tripped. 0.26.0 loads every cross-encoder with Identity
activation, in embedded mode and in the docker embeddings image. This makes
no difference for the MS MARCO models, which already use Identity. It also
raises the sentence-transformers floor to 4.0.

**Rule, fixed in advance.** Every arm used shipped defaults, with only
`rerank_model` changed: no per-model tuning of the gate, pool, cutoff or
limit.

- The model is chosen on LoCoMo dev only (conv-26/30/41/42/43/44/47). Among
  candidates with search p95 at or below 350 ms, the one with the highest
  strict turn hit@5 is chosen.
- Only that one and the baseline are run on held-out data (conv-48/49/50),
  once.
- The default switches only if all of these hold:
  - held-out hit@5 gains at least 2.0 points;
  - exact two-sided McNemar on the paired hit@5 gives p < 0.05;
  - on the blind coding prompt set, relevant prompts that keep a relevant
    memory are not fewer than the baseline's;
  - p95 latency stays under 350 ms.

The L-6 arm on dev and held-out together (1,536 questions) gives 76.0 /
81.8. That matches 0.22.0's published 76.0 / 81.7, so the raw-logit loader
does not change the baseline. The held-out conversations had been scored once before, in 0.23.0's
stopping-rule work, for a different question; nothing here was tuned on
them.

**Candidates.** Dev scores below are strict hit@5 / hit@10 over 1,033
questions. "No match" is the share of questions where no candidate clears
logit 0, so dense order is served. Latency is p50 / p95 in ms from
`search_bench.py`: 10k memories, limit 10, rerank in-process, worst-case
256-token texts, Apple silicon, load average 1.5 to 3.2. The baseline was
timed at both ends of the run and gave 191.2 and 190.7 ms at p95.

| Model (params, licence) | dev @5 / @10 | vs L-6 at @5 (McNemar) | no match | latency |
|---|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 (23M, Apache), 0.25 default | 76.0 / 81.5 | | 9.8% | 180 / 191 |
| **ms-marco-MiniLM-L-12-v2 (33M, Apache)** | **78.2 / 82.6** | **+2.2, p = 0.0006** | 5.9% | **298 / 310** |
| granite-embedding-reranker-english-r2 (150M, Apache) | 76.7 / 82.6 | +0.7, p = 0.52 | 0.0% | 1,294 / 1,429 |
| mxbai-rerank-base-v1 (184M, Apache) | 72.1 / 79.1 | −3.9, p = 0.002 | 38.0% | 901 / 967 |
| bge-reranker-base (278M, MIT) | 69.9 / 77.7 | −6.1, p < 0.001 | 42.3% | 641 / 650 |
| mxbai-rerank-xsmall-v1 (71M, Apache) | 68.8 / 77.0 | −7.2, p < 0.001 | 43.3% | 394 / 408 |

Two more candidates were not run on LoCoMo:

- gte-reranker-modernbert-base (150M, Apache): p95 was 1,346 ms in an
  earlier, busier latency run, about 6× the baseline.
- jina-reranker-v1-turbo-en: needs `trust_remote_code`.

The bge and mxbai models put about 40% of questions on the no-match path,
against under 10% for the MS MARCO models. Their logit 0 is not a usable
relevance boundary for this gate, and serving dense order there costs them
the points. A per-model gate might recover some of that, but no
per-model tuning was done. Granite's gate never trips at all: it scores
even unrelated text above logit 0. Only L-12 passed the latency limit.

**Held-out (503 questions, run once):**

| Model | strict hit@5 | strict hit@10 | no match |
|---|---|---|---|
| ms-marco-MiniLM-L-6-v2 | 76.1 | 82.3 | 6.8% |
| ms-marco-MiniLM-L-12-v2 | **79.1** | **84.9** | 3.4% |

At hit@5 the gain is +3.0 points: L-6 alone found 5 questions, L-12 alone
found 20 (McNemar p = 0.0041). At hit@10 it is +2.6 points, with 6 against
19 (p = 0.015).

**Coding sets** (the 356-memory store from 0.23.0; first set 115 prompts,
blind set 102). "Kept" means the shipped `get_context` with limit 20 and
2,400 tokens returns at least one relevant memory. "Top 5" counts prompts
with a relevant memory in the reranked top 5. "Empty at t" counts unrelated
prompts whose every memory scores below t: 0.00002 is the default
`recall_min_score`, and 0.001 is 0.23's opt-in fallback floor.

| Set | Model | relevant: kept / top 5 / no match | unrelated: empty at 0.00002 / at 0.001 | tokens, relevant / unrelated |
|---|---|---|---|---|
| blind (54 relevant, 48 unrelated) | L-6 | 53 / 50 / 20 | 1 / 23 | 2,169 / 1,360 |
| | **L-12** | **53 / 50 / 19** | 2 / 23 | 2,041 / 1,316 |
| first (65 relevant, 50 unrelated) | L-6 | 64 / 60 / 11 | 4 / 28 | 2,086 / 1,345 |
| | L-12 | 64 / 60 / 10 | 6 / 30 | 2,019 / 1,231 |

With the 0.001 floor, 47 of 54 blind relevant prompts keep a relevant
memory under both models. **L-12 does not fix the problem PR #69 found**:
unrelated coding prompts land on the no-match path just as often (47 of 48),
and so do relevant indirect ones (19 of 54, against 20). A relevance
cutoff is therefore still not workable, and the cutoff settings stay
as they were.

**Decision.** Held-out +3.0 points with p = 0.0041, no coding regression,
p95 310 ms: every condition is met, so the default switches.

Costs of the switch:

- Reranking takes about 1.6× as long. This worst-case bench goes from 191
  to 310 ms at p95; the 181 ms quoted in the summary above is the 6-layer
  model.
  The margin under the 350 ms limit is 40 ms. An earlier run on a busy
  machine (load average 3 to 4) measured 290 ms for L-6 and 400 ms for L-12
  at p95. The rule was applied to the quiet run only.
- The hook recalls at depth 20 (pool about 70), not at the gate's limit of
  10. L-6 at depth 20 measured 281 ms at p95 in 0.19.0. Scaling that by the
  same 1.6× gives about 450 ms for L-12. This is an estimate, not a
  measurement, and it is still worst-case padded text. Through the resident
  daemon, a 50-text rerank of LoCoMo-length turns took about 25 ms warm with
  L-6, so real prompts cost far less.
- The model is a one-time download of about 130 MB, against about 90 MB.
- The docker template's embeddings memory limit goes from 768M to 1024M.
  The real store had already reached 657 MB with the 6-layer model.

**Existing installs keep the 6-layer model.** `collivind init` has written
`rerank_model` explicitly into `config.toml` since 0.19, so a config created
before 0.26 pins `cross-encoder/ms-marco-MiniLM-L-6-v2`. To switch, set it to
`cross-encoder/ms-marco-MiniLM-L-12-v2` under `[search]`. Then run `collivind
embed-daemon stop`. A running daemon keeps the model it started with until
it exits after 30 idle minutes, and until then hooks get the first-stage
ranking. A new
`init` writes the 12-layer model. A machine that is offline at the first
search after the switch cannot download the model. Search then serves the
first-stage ranking, as it does for any reranker failure. Docker users get the new model when the embeddings image
is rebuilt (`collivind docker up`), or can set `COLLIVIND_RERANK_MODEL` on
the embeddings service.

**Not measured:** docker mode, end-to-end QA with a reader model,
LongMemEval, and latency through the resident daemon, where real memories
are shorter than this bench's padded texts.

Reproduce (datasets in `benchmarks/data/`, gitignored):

```bash
uv run python benchmarks/locomo_bench.py benchmarks/data/locomo10.json --convs conv-48,conv-49,conv-50 \
  --search rerank_model=cross-encoder/ms-marco-MiniLM-L-12-v2 --out benchmarks/data/test_l12.jsonl
uv run python benchmarks/rerank_compare.py benchmarks/data/test_l6.jsonl benchmarks/data/test_l12.jsonl
uv run python benchmarks/coding_recall.py --hook --prompts benchmarks/coding_recall_confirm.json \
  --search rerank_model=cross-encoder/ms-marco-MiniLM-L-12-v2 --out benchmarks/data/coding_blind_l12.jsonl
uv run python benchmarks/rerank_compare.py --coding benchmarks/data/coding_blind_l12.jsonl
uv run python benchmarks/search_bench.py --rerank-model cross-encoder/ms-marco-MiniLM-L-12-v2
```
