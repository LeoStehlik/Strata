# Switching long Qwen4 conversations on Strix Halo

These measurements come from one Ryzen AI Max+ 395 with 128 GB of unified memory and Radeon 8060S graphics. The model was Qwen4-35B-A3B Q8_0 with BF16 per-layer embeddings. The engine used one serving slot, a 262,144-token context, int8 K/V, 4,096-token prefill chunks, six prompt checkpoints and the three-token MTP draft setting. All 10,240 experts were resident. ACE Music stayed loaded. The tests used synthetic conversations. No Discord messages were replayed.

[Download v0.2.33 R2](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151-r2) · [Setup and controls](https://github.com/LeoStehlik/skeptikal-strata/blob/skeptikal-techie-v0.2.33-gfx1151-r2/docs/SKEPTIKAL_TECHIE.md#switching-conversations) · [Raw measurements and offline verifier](https://github.com/LeoStehlik/qwen-strix-halo/tree/main/experiments/qwen4-conversation-cache-2026-12-18)

The R2 archive includes the tested Qwen4 executable. It enables 8 GiB of RAM cache and the fused expert router. Tiercel also uses SSD persistence. That requires an explicit `--persist-conversations` in the archive. “Release” in the comparisons below refers to the [first v0.2.33 build](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/skeptikal-techie-v0.2.33-gfx1151). “Candidate” refers to the engine in R2.

## Coming back to a long conversation

A conversation can be active on the GPU or parked in RAM. Strata needs room for the snapshot it is saving and the one it has picked to restore. The previous 2 GiB budget could not store even the first 2,659 MiB snapshot. The 8 GiB run saved 180,034 positions in 300.3 ms. Both profiles had four places for parked conversations. The second profile also raised the minimum RAM to leave free at admission from the engine default of 2,560 MiB to 16,384 MiB. The first snapshot exceeded the entire old budget even before that check. Other workloads can use the free memory later.

I used the same released executable for both runs. I sent two conversations in alternating order over the authenticated streaming API. Each one asked for a different reference at the start of a synthetic manifest. I appended the answer and another question on the next visit. The six request bodies and six returned answers matched byte for byte between the two runs.

| Visit | Prompt tokens | Read at 2 GiB | Read at 8 GiB | First content at 2 GiB | First content at 8 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long, first visit | 180,029 | 180,029 | 180,029 | 121.959 s | 119.881 s |
| Short, first visit | 44,030 | 44,017 | 44,017 | 26.929 s | 27.339 s |
| Long, first return | 180,055 | 180,042 | 21 | 119.574 s | 0.496 s |
| Short, first return | 44,056 | 21 | 21 | 0.238 s | 0.310 s |
| Long, second return | 180,082 | 180,069 | 22 | 119.382 s | 0.398 s |
| Short, second return | 44,083 | 22 | 22 | 0.238 s | 0.316 s |

The two long returns averaged 119.478 s and 0.447 s respectively. The short returns paid about 75 ms more on average. Summed request durations for all six calls fell from 388.81 s to 149.09 s. The first long visit still takes about two minutes. Two return visits tell us what this workload can save. They cannot establish a typical Discord latency.

Changing the reference at the start of the short conversation forced a fresh read and returned the changed reference. Alternating two 180K conversations six more times gave a median 0.405 s to first content and a maximum 0.854 s. Each read 21 or 22 new positions. The operating system reported zero new swap-outs during these steady-state calls. Loading a model can still create memory pressure.

## Expert routing

The local port of [kk1987’s router](https://github.com/Niko1221/Strata/pull/8346) combines expert selection and planning on a 32-lane wave. It runs with the Qwen4 fast profile on supported Strix Halo hardware when the switch is set. The R2 launcher sets it by default. It leaves the existing R9700 dispatch alone. The code checks the device and wave width before enabling the path.

I ran a 13-request sequence with the switch off and on. I reversed the order on a five-request subset and repeated the full 13 in reverse order on the final executable. Each pair used the same binary on both sides. The first 18 pairs and the MTP threshold sweep used an earlier build of the router. The last 13 used the final engine. All 6,099 generated token IDs matched the released reference on both paths. Both arms read exactly 102,686 fresh positions. The number of draft proposals differed on two requests. All 21 replies of at least 64 tokens generated slightly faster with a median rate change of +0.34%. Repeats of the same fixtures are not independent samples.

| Time inside the 31 calls | Off | On |
| --- | ---: | ---: |
| Processing prompts | 64.071 s | 64.253 s |
| Generating replies | 90.841 s | 90.490 s |
| Total elapsed, excluding engine startup | 155.016 s | 154.860 s |

Generation improved from 67.14 to 67.40 tok/s (+0.39%). The 0.156 s difference across the whole sequence is too small to promise a faster handover. On the final binary alone, the 13 replies matched all 2,661 reference IDs and took 67.361 s off and 67.246 s on. I enabled the router on this specific machine.

## Tuning the draft threshold

I held MTP depth at three and swept `--spec-min-p`. This is the confidence needed to add another draft guess to the verification window. Each row covers three ledger lengths, four tasks and two repetitions, with a rotating first threshold and reversed order on the second run. Qwen4 itself always ran single-pass. I capped each response at 192 generated tokens and excluded three warm-up requests. The tasks covered Python, operational analysis, a SQL review and structured JSON. The rates below divide total tokens by total native generation seconds. The acceptance counts are the engine’s totals, including suffix drafts.

| Draft threshold | 4K | 65K | 180K | All | Drafts accepted / proposed | Same token sequence as 0.5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 67.26 | 63.75 | 61.22 | 63.98 | 2531 / 3846 | 11/24 |
| 0.4 | 67.61 | 63.13 | 60.64 | 63.66 | 2476 / 3547 | 12/24 |
| 0.5 | 67.12 | 64.00 | 59.02 | 63.20 | 2413 / 3255 | 24/24 |
| 0.6 | 66.69 | 62.27 | 57.66 | 61.99 | 2318 / 2981 | 14/24 |
| 0.7 | 65.23 | 60.80 | 55.99 | 60.44 | 2219 / 2773 | 6/24 |

The 0.3 row saved about 1.2% on generation overall and 3.7% at 180K. Only four of eight 180K replies matched the 0.5 baseline exactly. Considering just those four pairs, the median speedup was 0.84%. The difference in wording does not establish a quality change. This was a speed and repeatability test with the existing fast arithmetic.

Of 60 same-setting pairs, 55 repeated exactly. All five exceptions were the same analysis task at 65K. On the first visit a saved end-of-prompt checkpoint left one token to read. On the other visit the engine read seven or 74. Comparisons across settings can also diverge with an equal number of tokens read. The live setting stays at 0.5.

## Comparing the candidate with the released executable

I reran the three lengths against both executables at the original 0.5 threshold. Both had 8 GiB of RAM cache with SSD storage disabled. Each arm used the same inputs in the same order, including three 12-token warm-ups and 24 replies of 192 tokens. Every request had the same prompt hash and number of fresh input positions. All 4,644 output IDs matched between builds. Both builds showed the same within-build variation on the repeated 65K analysis task.

| Depth | Replies | Release generation, tok/s | Candidate with fused routing, tok/s | Faster replies |
| --- | ---: | ---: | ---: | ---: |
| 4K | 8 | 66.61 | 66.77 | 7 |
| 65K | 8 | 63.94 | 64.10 | 6 |
| 180K | 8 | 58.72 | 58.97 | 7 |
| Combined | 24 | 62.92 | 63.11 | 20 |

The 24 requests took 84.02 and 83.54 seconds excluding warm-ups. The 180K warm-up reused 49,152 positions from the 65K ledger on both arms. Only 130,916 positions were fresh. The similar times of 89.64 and 89.54 seconds on this warm-up do not establish a cold prefill improvement. The draft count also moved slightly, from 2,416 accepted of 3,286 proposed to 2,415 of 3,285 on the 24 replies.

The native tests ran on Linux with HIP for `gfx1151`. I checked the router against independent expert assignments, including narrow windows, wide windows, repeated choices, missing residents and the fallback ballot for IDs outside the signed nine-bit range. All eleven selected GPU tests passed with the switch off and again with it on. The four CPU cache tests passed. These checks cover one Strix Halo machine, with no results for other GPUs.

## Saving a conversation on a clean stop

A model switch stops the old process. Its RAM cache goes with it. Strata already has a persistent SSD cache. On the first test with that feature, the normal 750 ms idle timer wrote about 2 GiB after one 65K prompt. An agent waiting for a tool can pause that long dozens of times. I wanted to keep fast returns without repeatedly writing gigabytes between calls.

The optional Qwen4 setting `STRATA_HALO_Q4_DEFER_IDLE_SAVE=1` skips the timer on this single-slot, single-GPU setup. Normal eviction and memory-pressure rules still apply. On a clean exit it waits for the current cache copies and verification to finish. It tries the active conversation first and then parked conversations in reverse order. The latter can use only spare space. The existing eight-second watchdog bounds the drain. A crash, a forced kill, a full drive, an oversized image or a slow stop can leave some or all recent work uncached. Keep the original messages.

I measured the time from the native request to the first generated token, after loading the engine. A start with file digests already available took about 13 seconds. The first run with a new digest cache took about 65 seconds on this machine. Both costs are separate from the numbers below.

| Conversation | Cold prompt | Cold first token | After restart | New tokens read | Restart 1, longer first | Restart 2, shorter first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parked | 65,547 | 40.306 s | 65,572 | 20 | 0.539 s | 0.585 s |
| Active | 44,019 | 26.898 s | 44,044 | 20 | 0.551 s | 0.459 s |

Neither three-second idle pause created a session file. The first clean stop took 1.52 s including teardown. The initial prototype saved a separate copy of the shared prefix and wrote another large snapshot for a 25-token extension. Its cache grew from 2,587 to 5,566 MiB in three stops. The revised build indexes the checkpoints in the full image and skips a parked extension shorter than 1,024 tokens if it still has the same saved prefix. All three stops left the same two files totalling 1,982 MiB including the small index and digest files.

I also changed the first assistant answer on both conversations. The loader went back to a matching checkpoint and read 32 positions in each case. Both answers were correct. On the earlier isolated run, changing a reference at the beginning forced 65,572 fresh positions and produced the new reference. Changing either the deployment scope or the router setting separately also forced a cold read.

For the corruption test I copied this synthetic cache into another private folder and flipped one bit halfway through the larger session file. The loader rejected the payload checksum, reset the session and read all 65,572 positions in the request. Its first token took 41.924 s. The six returned token IDs matched the original answer.

I repeated a Python coding request and a SQLite review from the same state, once from parked RAM and once from a fresh process with a disk image. Both restored exactly the same number of positions. All 768 generated token IDs matched. These are capped comparisons of state restoration. I did not grade the answers as finished patches.

| Request | Restored positions | Positions read | First token from RAM | First token from SSD | Matching generated IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 65,552 | 58 | 0.598 s | 1.048 s | 384/384 |
| SQLite review | 44,024 | 61 | 0.603 s | 1.199 s | 384/384 |

## Reproducing the conversation test

Use an idle machine with enough memory to run the model and a context of at least 181K. The first pair can take several minutes. Use the same model, tokenizer, template, exact injection, MTP depth and prompt checkpoints for both runs. The client sends two synthetic manifests to the server in a trusted local Control profile. It verifies the returned references, records the time to first visible content and rejects incomplete streams or inconsistent token counts.

```sh
python3 tools/tiercel/test_replay_cache.py
python3 tools/tiercel/replay_cache.py /path/to/profile.json > before.jsonl
```

**With the R2 archive**, use `--no-fused-router --conversation-cache-mib 2048` for one launch and `--no-fused-router --conversation-cache-mib 8192` for another. Use a separate, empty `--state-dir` for each arm. Pass the file `qwen4-q8-bf16/profile.json` under that directory to the client above. The published RAM A/B used the original v0.2.33 executable on both arms. Repeating this on R2 isolates the RAM budget on the newer executable, with the 16 GiB free-memory floor on both arms. For the restart sequence, use `--persist-conversations` with the same private state directory on every start.

**With a custom Control profile**, start with an empty engine and an empty SSD cache on each arm. The first arm has a 2,048 MiB RAM budget. Use the following arguments for the second arm.

```text
--conversation-cache-mib 8192 --conversation-cache-slots 4
--conversation-cache-min-free-mib 16384 --spec 3 --spec-min-p 0.5
```

For the optional shutdown test use a new dedicated directory owned by the service account, mode 0700. Set the following additional engine arguments.

```text
--conversation-spill-dir /private/dedicated/qwen4
--conversation-spill-persist --conversation-spill-mib 16384
--session-min-free-mib 65536
```

Set `STRATA_HALO_Q4_DEFER_IDLE_SAVE=1`, `STRATA_SESSION_READ=async` and a private, stable `STRATA_SESSION_SCOPE` in the actual engine environment. This machine uses a build with SHA-256 support and liburing. For the router trial use `STRATA_HALO_Q4_ROUTE_PLAN=1`. Raw engine builds default to off. Start each comparison from a fresh engine. The packaged launchers clear inherited `STRATA_*` overrides. Use launcher flags or a dedicated Control profile and check the engine log after startup.

```sh
python3 tools/tiercel/replay_cache.py /path/to/profile.json --visits 0 1 --max-fresh-on-return 100
# Cleanly stop the service, start the same build and profile, then wait for readiness.
python3 tools/tiercel/replay_cache.py /path/to/profile.json --visits 2 --max-fresh-on-return 100
```

Keep these files private. They contain recoverable conversation tokens, intermediate model state and indexes. The local service uses directory mode 0700 and file mode 0600. The cache format provides integrity checks and no encryption. Separate deployments and trust domains need separate directories and scopes. A 16 GiB cache and a 64 GiB free-space floor limit admission on this host. Strata can prune incompatible snapshots in its dedicated directory. A restored engine state does not restore the server's in-memory table of original tool arguments.

## Tiercel service check

I switched the local systemd service to the candidate and repeated the same eight HTTP checks. Unauthenticated model discovery returned HTTP 401 on both builds. With the existing credential, the four manifest replies and both two-turn tool sequences matched. The longer streamed tool call used a string, a number and a boolean. Its follow-up reused 5,821 of 5,863 positions on both engines. Both replies gave the expected crate count.

I then used the replay client above, paused after visit 1, restarted the service and requested visit 2. All six request hashes and returned text hashes matched the original test. The candidate had the earlier tool conversations in its cache, so it reused 13 positions even on the first long visit.

| Visit | Prompt | Reused | Read | First visible content |
| --- | ---: | ---: | ---: | ---: |
| Long, initial | 180,029 | 13 | 180,016 | 118.468 s |
| Short, initial | 44,030 | 13 | 44,017 | 27.082 s |
| Long, RAM return | 180,055 | 180,034 | 21 | 0.490 s |
| Short, RAM return | 44,056 | 44,035 | 21 | 0.311 s |
| Long, SSD return | 180,082 | 180,060 | 22 | 0.889 s |
| Short, SSD return | 44,083 | 44,061 | 22 | 0.941 s |

The clean service restart took about 17 seconds, separate from the two SSD return timings. Four snapshots including earlier test conversations occupied 4,463 MiB. The engine reported direct asynchronous reads. Reading, checking and transferring the two snapshots took 594 and 211 ms respectively. The same images survived the next clean stop with no extra writes to the session files. A second restart using the permanent service configuration returned the two references in 0.859 and 0.952 s. Each read 22 new positions again. I removed the synthetic snapshots after the checks.

On this machine the largest improvement came from keeping the long conversation in RAM. The exact benefit depends on context size and how often the next prompt still shares that prefix. An unseen 180K prompt still costs about two minutes. These are sequential synthetic API requests on one serving slot. Tool execution, platform queues and concurrent clients are outside this comparison.
