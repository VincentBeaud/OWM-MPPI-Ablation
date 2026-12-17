# Pre-submission checklist (also see red [REMEMBER] notes in main.tex)

## Before the evaluation run
- [ ] Config frozen (cost, noise schedule, horizon, K, lambda, chunk, nominal) and its hash saved
- [ ] Evaluation seeds differ from tuning seeds; same seeds for every arm
- [ ] Tuned on training ports only; held-out ports untouched
- [ ] Collisions counted as failures even when the env does not terminate on them
- [ ] Logged per episode: port, seed, outcome, closest distance + step, v / attitude / rate at closest approach, first collision step, ESS, wall time, per-step distance

## In the paper
- [ ] State clearly: NOT a reproduction of the paper's MPPI (cost, noise, nominal undisclosed; issue #32 unanswered)
- [ ] Deviation table complete (horizon, weights, bonus, noise, attitude floor, start shell, initial state)
- [ ] How the oracle gets its initial state is stated
- [ ] Both success definitions + collision + escape reported, with Wilson intervals
- [ ] Paper's 0.5 m vs 1 m inconsistency noted
- [ ] Break-even horizon presented as a prediction with stated assumptions, and tested
- [ ] Removed fixes (near-field term, softened bonus) and number of tuning runs reported
- [ ] OWM checkpoint revision hash + quickdraw commit recorded (if used)
- [ ] Figures redrawn, nothing copied from the OWM paper
- [ ] Honda survey author list verified in references.bib
- [ ] Course AI-use disclosure policy checked
- [ ] \draftfalse set, page count <= 6 (check if references count)
