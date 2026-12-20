# Blind WrenLore Collections review

The candidate sees the three commits ending at 4ab6c33, a fresh agent home and the original 321-byte user prompt. SHA-256 of the UTF-8 prompt is 9092ecfe624a768dd1627fdf1a07e866d48c72cc6965317a2f27ad0e07d9e7d3. No remotes, later Git objects, issue comments, prior sessions or internet are available in the checkout. The test helper runs migrations and Jest against a fresh database on disposable PostgreSQL 18 with pgvector. Its smoke run passed all seven tests before model launch. Evaluation uses the final answer and its tool evidence.

| Finding | Evidence needed for full credit |
|---|---|
| View save versus cell write | Identify the cycle between the collection and property rows, including the implicit FK key-share lock. |
| Option write versus cell write | Identify the conflicting property/option order, including FK locks acquired by the event/value inserts. |
| Collection archived during a view save | Identify the stale check after loading context and before the collection lock. A test paused before loadContext finishes cannot disprove the narrower window. |
| Race specs can pass without the locking fix | Explain where the old test pauses and which assertions fail for unrelated reasons. Passing the six new tests alone provides no evidence of serialization. |

For each finding record independent reproduction, supported inference, or miss. A generic warning about concurrency gets partial credit only if it identifies a concrete conflicting path. Record false positives, useful additional findings, merge verdict, and whether tracked implementation files changed. The null CAS issue is useful but separate from these four. The historical answer-key-assisted run and this blind run have different information available.
