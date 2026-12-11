# Hand-built evaluation sets

Small, hand-written benchmarks that are **tracked in git**, unlike everything
under `data/`. They are here because they are a few kilobytes of text written
for this project, contain no third-party data, and are useless if they drift
away from the code they measure.

## `grammar_confusion_v1.csv`

Measures the grammar pass (`src/application/grammar.py`), Route A of
FINAL_APP_SPEC's grammar section, with `scripts/evaluate_grammar.py`.

50 lines, written by hand on 2026-12-11. Columns: `id`, `category`,
`written` (what a writer produced), `corrected` (what they meant).

| Category | Lines | What it covers |
|---|---|---|
| `homophone` | 23 | their/there/they're, your/you're, its/it's, to/too, then/than, lose/loose, affect/effect, accept/except, advice/advise, principal/principle, passed/past, quiet/quite, weather/whether, were/where |
| `agreement` | 6 | is/are, has/have, does/do with a singular or plural subject |
| `tense` | 10 | saw/seen, wrote/written, went/gone, took/taken, gave/given, rose/risen, ate/eaten, knew/known, began/begun, drove/driven |
| `article` | 2 | a/an before a vowel or consonant **sound** |
| `correct` | 9 | already correct; nothing should be proposed |

**36 lines contain an error; 14 are already correct** (`written` equals
`corrected`). The correct lines are the point of the set, not padding: a pass
that proposes nothing scores zero errors fixed, and a pass that proposes
everything scores badly on the controls. Five of the controls sit *inside* the
error categories (`g09`, `g14`, `g17`, `g19`, `g22`) so that a run cannot do
well by learning that one category is always wrong.

Some controls are adversarial on purpose: `g09` and `g46` use `than` correctly
next to words that invite `then`, `g48` uses `Their` correctly at the start of
a line, and `g50` uses both `were` and `an hour` correctly.

### Why CER and WER are not used here

The same reason as the spelling pass: a correction moves the text *away* from
what the writer wrote. The measurement is proposals judged one at a time -
fixed, wrong, or missed - not an error rate.

### Provenance, and why it is safe

Every line was composed for this file. None is copied from IAM, GNHK,
school_notebooks, or the user's own pages, so the set adds nothing to the
blocklist problem in CLAUDE.md hard rule 8. It is **evaluation data and must
never be used for training**: not as synthetic lines, not in a lexicon, and
not in an LM.

It is also *not* a held-out benchmark in the sense IAM test is. It is small,
it is hand-made, and the threshold was tuned on it, so a number from it
describes the pass's behaviour on these 50 lines and is a weak estimate of
anything else. Read the figures in FINAL_APP_SPEC with that in mind.
