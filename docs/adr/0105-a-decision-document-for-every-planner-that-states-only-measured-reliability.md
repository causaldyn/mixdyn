# 0105. A decision document for every planner that states only measured reliability

Status: accepted, 2026-12-10; adds the schema `"mixdyn.decision"` version 2 (`DECISION_V2`),
`decision_v2` for every planner's plan, `render_v2`, the classes they hold and the registry
`RELIABILITY`; keeps version 1 (`DECISION`, `Decision`, `decision`, `render`) as it was; records
each plan's search status on the plan; makes `mixdyn.inference.health` public. Amends ADR 0072's
decision on one page and ADR 0063's list of documents.

## Context

- **One planner of seven had a document.** `decision` reads a `PosteriorPlan` alone. The plans of
  `plan_cvar`, `plan_robust`, `plan_flighting`, `plan_geos` and the three scored rules,
  `plan_margins`, `plan_anchored_margins` and `plan_pooled_geos` (ADR 0102), had none. Only the
  scored rules state a claim.
- **A reliability number is worth printing only once it has been read against outcomes.** The one
  flag the engine shipped failed as a classifier (`docs/benchmark.md`, "What the diagnostics tell
  (post hoc)"). The scored margin rules state a gain and a central 90 % normal interval for it
  (`MarginPlan.gain`, `MarginPlan.interval`). Plan 28's honest-uplift rule, fixed on 2026-10-03
  before M2 ran, asks that the interval hold the realised gain on 0.88 to 0.95 of worlds and that
  the mean uplift's interval hold 0. It was read late on M4's and M5's records
  (`evidence/results/m4_gain.json`, `m5_gain.json`; "Stated gain against realised gain (read
  late)" on the benchmark page):
  - `anchored floored` fails: covered 3427 of 5368 worlds (0.638 [0.625, 0.651]), mean uplift
    +0.0103 [+0.0023, +0.0181] a euro.
  - `margin held` passes over both runs' worlds: covered 5374 of 6088 (0.883 [0.874, 0.891]),
    mean uplift +0.0049 [−0.0025, +0.0126]. It fails within each run (M4 on the bias, M5 on the
    bias and the coverage) and passes on 1 of 19 family-rungs. The pooled runs stay the arm's
    verdict.
  - The stated chance of beating the status quo, Φ(gain / sd) with the sd the 90 % interval
    implies, was read in terciles and by its AUROC. No criterion was fixed for it before the read.
- **The surface may move only by extension before 1.0** (ADR 0103). `decision`'s `plan:
  PosteriorPlan` and `render`'s `document: Factsheet | Decision` cannot widen. `Decision`'s fields
  cannot change type, and its `gain`, `current_gain` and `geo` are required values that a margin
  rule's plan, a plan over geos and the model over geos do not have. `DECISION`'s value may move
  only in a minor release.
- **A plan's search hid how it stopped.** `plan_posterior`'s and `plan_robust`'s search of boxes
  logged a warning where it stopped at its 500 boxes and returned the plan as if it had closed.
  `CvarPlan` and `GeoPlan` dropped chc's stop status.

## Decision

### Version 2 of the decision document

`DECISION_V2 = Schema("mixdyn.decision", 2, DecisionV2)`. `decision_v2(panel, plan, *, title,
geo=None, card=None, thresholds=None, reconciliation=None, choice=None, events=(), compute=None)`
reads a plan of any of the seven types into one summary. `render_v2` writes the page as `render`
writes version 1's.

- **The summary.** `plan` names the plan's class and `record` the benchmark arm the plan
  reproduces, if any. `budget`, `periods` and `currency` follow. `cells` holds each cell's geo
  (None for a channel bought nationally), channel, current spend and planned spend. `gain` holds
  what the plan adds and what it is read against. `interval` is the gain's interval, `search` the
  search's status, `schedule` a flighted plan's spend in each period, and `unidentified` the cells
  moved on their prior alone. `reliability` is the list of measured reliability. Version 1's
  health, reconciliation, next tests, events and compute follow unchanged. A field with nothing
  to record is `Unfilled`, with its reason.
- **Every number on the page is the plan's own**, copied, not computed again. There is one
  exception: a `FlightPlan`'s gap is `bound - worth`, its own two numbers. The document of each
  type holds:

  | Plan | Cells' current | Gain, read against | Interval | Search |
  |---|---|---|---|---|
  | `PosteriorPlan` | `current` | `gain`, `current_gain`; nothing spent | unfilled: none stated | its search's status |
  | `CvarPlan` | `against` | `cvar`; the reference | unfilled: none stated | chc's status |
  | `RobustPlan` | `against` | `gain`, `worst`; the reference | unfilled: none stated | its search's status |
  | `FlightPlan` | `current`; planned is `continuous` | `expected`, three; nothing spent | unfilled: no coverage measured | `stopped`, `limit`, `bound - worth` |
  | `GeoPlan` | `current` by geo and channel | `gain`, `current_gain`; nothing spent | unfilled: none stated | chc's status, `shortfall` |
  | `MarginPlan` | the status quo | `gain`; the status quo | see below | unfilled: no bound is read |
  | `PooledGeoPlan` | the status quo, by cell | unfilled: the rule claims no gain (ADR 0090) | unfilled: the same | unfilled: no bound is read |

- **A reliability entry is `{name, value, interval, basis}`.** `value` is the share measured,
  `interval` its 95 % interval, and `basis` the committed records that measured it, by their paths
  in the source repository. `RELIABILITY` maps each name the engine may print to those records.
  `Reliability` refuses a name the registry does not list, and values other than those the name
  registers. So `decision_v2` cannot emit any other entry, and `loads` refuses one.
- **The entry rule.** A stated quantity enters only where a committed record read it against
  outcomes by a criterion fixed before the read, and the quantity passed. A flag enters only with
  a pre-registered AUROC interval above 0.5 on fresh seeds. Nothing that the pre-registered
  diagnostics run on fresh seeds must validate enters now.
- **What entered.** `margin held: the 90 % gain interval's coverage on M4's and M5's worlds`:
  5374 / 6088, [0.8743717744741897, 0.8906997439865671], from `evidence/results/m4_gain.json` and
  `m5_gain.json`. A `MarginPlan` whose `record` is `margin held` prints its interval with this
  entry. The plan must span 13 weeks at the status quo's budget, the setting the records read. A
  plan of another horizon or budget prints neither, and says why. The records' box was half to
  twice the status quo, and a plan does not carry its box: keeping to it is the caller's part.
- **What was refused, and why.**
  - `anchored floored`'s interval: it failed, 0.638 against 0.88 to 0.95. Its page's interval is
    unfilled with those numbers, and it carries no entry.
  - A margin rule's plan with no recorded arm (`anchored held`, or a floor no run scored): no record
    read its interval.
  - The probability of improvement, Φ(gain / sd): no criterion for it was fixed before it was
    read, so no pass can be read mechanically. Read against the share of plans that beat the status
    quo, `margin held`'s stated chance was below that share's 95 % interval in two terciles of
    three: 0.649 against 0.700 [0.679, 0.720], 0.823 against 0.861 [0.845, 0.876]. `anchored
    floored`'s was too high in all three. It is a candidate for the pre-registered diagnostics
    run, whose band would be fixed first.
  - The intervals of `plan_flighting`, regret quantiles, the marginal return's spread
    (`PlanTable`), the out-of-range share and every flag: no committed record measured them.
  - A third verdict, "limit the change", waits for a scored run of the CVaR plan.
- **The search's status is a fact on the plan.** `PosteriorPlan` and `RobustPlan` gain `stopped`
  (`"closed"` or `"cap"`), `limit` (`"max_boxes"` at the cap) and `gap`. The gap is the largest
  bound of a box left, on the heap or set aside within the tolerance, less the plan's worth on the
  grid's interpolants. A marginal return target's plan is exact there, with a gap of 0. `CvarPlan`
  gains chc's `stopped`, `limit` and `gap`; `GeoPlan` gains `stopped` and `limit`, its `shortfall`
  being the gap. Each new field defaults to None, so a plan saved before reads as unrecorded. The
  cap's log warning stays.
- **`SKILL.md`'s report is the document.** Step 6 builds `decision_v2`'s document, renders it and
  writes it as JSON. Every block imports public names only. `health` joins
  `mixdyn.inference.__all__`, since step 3 calls it.

### The surface

The version 1 names keep their lines in `tests/public_api.txt`. The new names are extensions. The
four plans' new fields are defaulted fields after the others. `health` is a new name.

## Consequences

- **A persisted schema, a type-1 door.** Version 2 is written by this release and read by every
  later one. Its `reliability` list is open: a later entry joins `RELIABILITY` with its records,
  and the schema stays at version 2. An engine refuses a document holding a name it does not
  register, naming the entry's path. A document carrying a new entry needs the engine that
  registered it.
- **Version 1 reads as before.** `loads(text, DECISION)` reads a version 1 document, and
  `loads(text, DECISION_V2)` refuses one, naming both versions. No converter is written: a version
  1 document lacks the search status that version 2 states, which no converter can recover.
- **Two decision documents ship until 1.0.** The 1.0 settlement decides whether `decision`,
  `Decision`, `DECISION` and `render` leave for the version 2 names by the removal rule. It also
  decides whether those names drop their suffix in that major release.
- **The pooled verdict travels with the entry, its caveats do not.** The entry's name says that it
  was measured over both runs' worlds. Its failures within each run, and on 18 of 19 family-rungs,
  are on the benchmark page and in `MarginPlan`'s docstring. A recalibrated interval would be a new
  rule, read on fresh seeds.
- **The records live in the repository, not the wheel.** `basis` is a path in the source
  repository. A test fails where a registered name's record is absent, or where the registered
  share or interval differs from what its records read.

## Alternatives considered

- **Widen `decision`'s plan and `render`'s document.** This reads as a change by ADR 0103 and
  comes only in a major release from 1.0.
- **Move `DECISION` to version 2.** Its value may move only in a minor release, a call for the
  release. `loads(text, DECISION)` would then refuse every version 1 document already written.
- **Extend `Decision` with defaulted fields.** Its required `gain`, `current_gain` and `geo` would
  hold invented values for the margin rules and the plans over geos.
- **A named field for each reliability.** Every later entry would move the schema's version.
- **Print every stated interval with a caveat.** A number with no measured reliability reads as
  one, whatever its caveat says.
- **Let any name load and restrict only `decision_v2`.** A document written by hand, or edited,
  could then carry an entry no record measured.
