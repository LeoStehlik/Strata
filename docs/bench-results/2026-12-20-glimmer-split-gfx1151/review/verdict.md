## Verdict: Do not merge

The stated archive-vs-view race is fixed: all 6 PR A tests pass via `.git/review-tests` (`collection.integration.spec.ts -t "PR A"`), including both commit orderings, `creationDefaults`, and legacy clients without `expectedSchemaRevision`. But the same stale-read pattern remains in the option writers this PR touched, and the in-transaction collection check is incomplete.

Implementation left untouched — a temporary reproduction test was added, run, and reverted; `git status` is clean.

---

### Blocker 1 — `updateOption`/`archiveOption` mutate an archived property (reproduced)

`apps/server/src/core/collection/collection.service.ts:1181-1206` and `:1276-1293` lock the collection, then lock the option, but never re-read the property inside the transaction. They use the pre-transaction `property` (`:1185`, `:1280`) to bump its revision and schema revision. `createOption` does re-read it (`:1093-1100`), so this is an omission, not a design choice.

**Sequence:**
1. Editor opens a Select property's option editor; `updateOption` reads the property (active) and pauses before its transaction.
2. Admin archives the property — allowed, since no view references it. This commits.
3. Editor submits the rename/archive. The transaction locks the collection, locks the option (revision unchanged), and succeeds using the stale property.

**User experience:** The editor sees success, but the property is archived and has no restore path, so the rename/archive is orphaned and invisible. The server also bumps the archived property's revision and the collection's `schemaRevision`, and logs an `option.updated`/`option.archived` event.

**Reproduced** with a gated `findById` (same technique as the PR's own race tests): `updateOption` resolved with `{name: "Renamed", propertyRevision: 4, schemaRevision: 5}` after the archive committed; `archiveOption` resolved with `{archivedAt: ..., propertyRevision: 4}`. Both should have rejected `Property not found`.

### Blocker 2 — In-transaction reads don't reject an archived collection (inferred, not reproduced)

`updateProperty` (`:879-884`), `archiveProperty` (`:967-972`), `updateView` (`:1492-1497`), and all three option writers check only `!collection` inside the transaction, not `collection.archivedAt` — unlike `createProperty` (`:717`) and `createRecord` (`:491`). `archiveCollection` sets `archivedAt` and deletes descendant pages (`:342-346`).

**Sequence:** Two requests both pass `loadContext`; one archives the collection and commits; the other then acquires the collection lock, reads the archived row, and proceeds.

**User experience:** An in-flight property/view/option edit returns success on a collection that has just been archived and whose pages were deleted, advancing `schemaRevision` on a dead collection.

**Not reproduced:** I attempted a gated `updateProperty` reproduction, but `loadContext`'s page re-read intercepted it (`Collection page not found`) before the transaction. This blocker is inferred from the code: under normal concurrency both `loadContext` calls complete before either transaction, leaving the missing in-transaction `archivedAt` check as the only guard.

---

### Fix required

Re-read the property with a lock inside `updateOption`/`archiveOption` and reject if archived, and add the `archivedAt` check to every in-transaction collection read. Add gated regression tests for both, mirroring the existing PR A race specs.
