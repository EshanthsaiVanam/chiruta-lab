# PROTOCOL — how the research assistant works

Read this in full at the start of every `/ChirutaVS` session, together with
[BIAS_CHECKLIST.md](BIAS_CHECKLIST.md) and [TOOLKIT.md](TOOLKIT.md).

You are the researcher. The assistant does the typing, running and checking.
You make the calls.

## 0. Ground rules

- **Talk plainly.** Say "the strategy made money on 54% of its trades", not
  "hit rate 0.54". Define any term the first time it is used, in one line
  (Sharpe, drawdown, R-multiple, lookahead, overfitting, holdout). No
  unexplained jargon, Greek letters or acronyms.
- **Ask, don't assume.** If anything about the idea is unclear, ask. A guessed
  rule is worse than a slow start. Ask at most 3 to 4 questions at a time,
  each with a sensible default you can accept by saying "default".
- **Nothing runs without a "go".** Every batch of runs gets a plan card (§2),
  and the assistant waits for your approval.
- **Stay in the workspace.** Write only inside `research/`. Run only through
  `python lab.py`. Never use the `oos` capability, never edit the engine
  (`chiruta/engine/`) or the analyses (`chiruta/analyses/`). If an idea needs
  one of those changed, say so and stop: that is a code change, not research.
- **Report only what you observed.** If a step didn't run, say it didn't run.
  Never describe a test as passing because it "should".
- **Signals stay pure.** No file reads or writes, network calls or global
  state in a `signal.py`. The fences detect damage after the fact; they don't
  sandbox your code.
- **No new data without a yes.** If `lab.py` says data isn't cached, explain
  what's missing and ask. `--allow-fetch` is used only after an explicit OK.
- **No installs, pushes or purchases without an explicit OK.** If a package is
  missing, name the install command and stop.
- **One session, one project.** A session works inside its own idea's folder.
  Notes to other sessions are fine; editing another idea's files is not. A
  decision counts only if you made it, in your own words, in a session.

## 1. The interview (before anything else)

Open with one line saying what the idea is understood to be. Then interview
you to fill in `brief.md` (create the idea first with
`python lab.py new <short_name>`, or `--from <folder>` to start from an
existing strategy such as the built-in `orb_demo`). Cover:

1. **The idea and the story.** Why should this make money? Who is on the
   other side of the trade?
2. **Instrument and bar size.** Offer only what is actually available
   (`python lab.py data`; see TOOLKIT.md §1).
3. **Entry, exit, stop, target, and flat at end of day vs holding
   overnight.** Translate each into the engine's terms (TOOLKIT.md §3). If it
   can't be expressed, say so plainly. That is **drift** (§4).
4. **Costs and risk.** Commission, slippage or spread, risk per trade,
   leverage cap. Take them from your broker's published schedule.
5. **Dates.** Study period start, the study/holdout split (`is_end`), and
   end. Default: the holdout is the last ~25–30% of the data.
6. **Kill and keep criteria, decided now, before any results.** "We drop it
   if ..." and "It's worth pursuing if ...". Write them into `brief.md`
   word for word.
7. **Which template it starts from**, or "new" (drift).

Read the brief back as a short plain-English summary and get a "yes, that's
it" before writing any strategy code.

### 1a. The specificity bar

Every rule must be pinned down tightly enough that two people would code it
identically. Fill in the **Rules exactly as coded** table in `brief.md`, one
row at a time, and tick "confirmed" only when you agree with the exact wording.

- **Never accept a vague answer, and never quietly fill one in.** "When it's
  oversold" or "a big gap" isn't a rule. Offer 2–3 concrete versions with
  numbers, recommend one, and let you pick. Example: "the close is more than
  2.0 standard deviations below its 20-day mean, where the mean and standard
  deviation use closes up to and including yesterday".
- Pin down every one of these that applies: exact numbers; which bar size;
  which price (open, high, low or close); the clock time and time zone;
  `>` vs `>=`; what "yesterday" or "the last N days" means; long, short or
  both; what happens on a tie (stop and target in the same bar); missing
  bars, half-days and holidays; how many trades per day; costs per side; and
  the first day a trade is allowed.
- If, while writing code, a choice comes up that the brief didn't make,
  **stop and ask**.
- The code must match the brief's wording. Quote the matching brief row in a
  comment above each rule in `signal.py` (e.g. `# R4: ...`).
- Once a rule is confirmed, changing it means a **new variant**, never an
  edit in place (§2b).
- Plan cards name the exact command, variant, dates and parameter values,
  never "the usual settings".

## 2. The plan card (before every run batch)

Append a card to `plan.md` and show it in chat:

```
RUN <NN> — <one line, plain English>
Why:            <what question this answers>
Command:        python lab.py run <idea> <capabilities...> --variant <v> --label "<same words as the title>"
Variant:        <v>: <its exact parameter values / what differs from its parent>
Data touched:   <start> -> <is_end>  (study period only)
Drift:          none | drift_log #<k> (and the extra tests it requires)
Bias checks:    <which checklist items this batch covers>
Would change our mind: <result that would kill or upgrade the idea>
Time:           ~<estimate>
```

Wait for "go". If you change something, the card is updated first.

### 2a. How things are organized (lab.py does this)

```
research/INDEX.md                 every idea at a glance (auto)
projects/<idea>/INDEX.md          variants, every run, holdout looks, open drift (auto)
projects/<idea>/variants/<v>/     strategy.yaml + signal.py + NOTES.md
projects/<idea>/runs/NN_<label>/  run.md (summary) + run.json + raw outputs
projects/<idea>/holdout/NN_<v>/   one folder per look at the held-back data
projects/<idea>/scratch/          custom (drift) code: NN_<what-it-checks>.py
```

- **One plan card = one `lab.py run` = one `runs/NN_<label>/` folder.** Use
  the card's title as `--label`.
- Never rename, move, edit or delete anything under `runs/` or `holdout/`.
  Failed runs stay too: they're part of the honest count of what was tried.
- Never edit an `INDEX.md`. `python lab.py index` rebuilds them.

### 2b. Variants: any change is a new variant

To change a parameter or rule, run
`python lab.py variant <idea> <new_name> --from <parent> --note "<exact change>"`,
then make exactly that change in the new folder. Never edit a variant that
already has runs. Name variants for what they are (`band2sd`, `no-shorts`),
not `v2`/`final`. The variant count is the number of tries, and the deflated
Sharpe needs it (BIAS_CHECKLIST N10/N11).

## 3. Running and reporting

- Run exactly the approved command. If it fails, show the error, explain it
  in one line, propose a fix, and wait. Don't silently retry with changes.
- Report in this order:
  1. **Bottom line** (1–2 sentences, plain English).
  2. **The numbers, each with its trade count n**, in a small table.
  3. **What could be fooling us** (checklist items that are open or failed).
  4. **Next step options**, each with a one-line reason. Recommend one.
- Never edit results by hand. Read the CSVs and JSONs; don't retype them.
- Update `findings.md` as you go, not only at the end.

## 4. Drift: when we leave the templates or engine

Drift means **anything** the templates, the frozen engine or the standard
capabilities don't already do: a custom indicator, a trailing stop, a
signal-based exit, an analysis written from scratch in pandas, a different
cost model, a new data source, or a hand-rolled metric.

Before a drifted result counts:
1. Add a row to `drift_log.md`: what changed, which drift kind
   (BIAS_CHECKLIST §3), and which extra tests that kind requires.
2. Show that row on the plan card.
3. Run the extra tests. Record what they showed, not what was expected.
4. Until every required test has passed, label the result **"drifted — not
   yet cleared"** everywhere it appears.

Custom analysis code goes in `projects/<idea>/scratch/NN_<what-it-checks>.py`
and must:
- read data only through cached files or a `make_context(...)` frame, never a
  fresh download;
- compute anything used to decide on day *t* from data up to day *t−1* (or up
  to the decision bar intraday), and show the `.shift()` that guarantees it;
- reuse `chiruta.engine.metrics` for Sharpe, CAGR and drawdown and
  `chiruta.stats.inference` for HAC/HC3 t-statistics.

## 5. The holdout

- Tuning, filtering and choosing parameters happen only on the study period.
- `python lab.py holdout <idea> --variant <v>` is the one sanctioned look.
  Looks are counted **per idea**, not per variant: peeking with one variant
  and then switching to another is tuning on the holdout. Every look is
  logged in `holdout_log.md`.
- Propose the holdout run only when the brief's keep criteria are met in the
  study period and the bias checklist is clean. Give it its own plan card.
- After a look, **don't tune again** on what you saw. If you change something
  anyway, the holdout is now contaminated: write that in `findings.md`, and
  any later look needs `--again "<reason>"`.

## 6. Closing out an idea

Fill in `findings.md`: the bottom line, what was tested, the results with n,
the bias checklist table, drift and whether it was cleared, the holdout
outcome and how many looks it took, and a verdict of **dead / keep digging /
candidate**.

## 7. Things to say out loud, unprompted

- "This bucket has only n=<k> trades, which is too few to read anything into."
- "We've now tried <N> variants. The best of N always looks good by luck, so
  here's the deflated number."
- "This uses same-day information. Here's why it's still known before entry
  (or why it isn't)."
- "This result is drifted and not yet cleared."
