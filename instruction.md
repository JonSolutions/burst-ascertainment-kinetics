Implement `/app/recover.py` to compare the supplied kinetic models and rate scales from continuous-time two-channel photon records when detector recovery is itself hidden and stochastic. The traces were retained by an acquisition rule, so model comparison must use the photon-record likelihood conditional on that selection event. Report the selected model together with posterior molecular and detector-state statistics.

Keep all code in the regular file `/app/recover.py`. Only that file is collected. It is executed on fresh inputs with `python -I /app/recover.py INPUT.json OUTPUT.json`. Python 3.13, NumPy and SciPy are available. An example input is provided at `/app/data/observations.json`.

Inputs are seeded synthetic single-molecule traces. Times are in seconds and rates are per second. Each input contains exactly `case_id`, `initial_state`, `models`, `scale_grid`, `traces` and `queries`.

There are three molecular states: conformations 0 and 1 and irreversibly bleached state 2. `initial_state` is the molecular state distribution at recording start. Each model has a unique `id`, a 3-by-3 `transition_rates` array, a 3-by-2 `brightness` array and two `background` rates. Only 0→1, 1→0, 0→2 and 1→2 are nonzero hidden molecular transitions. Multiply 0→1 and 1→0 by the proposed `kinetic_scale`; leave bleaching rates unchanged. State 2 is absorbing.

Each trace has a unique `id`, `duration`, `trigger_deadline`, two positive `recovery_rate` values, a `laser` schedule and its recorded `photons`. The laser schedule partitions the trace into contiguous half-open intervals with fields `start`, `end` and two nonnegative `gain` values. In molecular state z, while the schedule gain is g, emitted photons in channel c form a Poisson process with rate

`background[c] + brightness[z][c] * g[c]`.

The molecular process and the two detector-recovery processes evolve continuously between recorded photons.

Each detector channel is either live or blocked. Both channels start live. A photon emitted in a live channel is recorded. Immediately after any recorded photon, both channels are blocked. A blocked channel becomes live after an independent exponential waiting time with its trace-specific `recovery_rate[c]`. Detector recovery is not observed. A photon emitted while its own channel is blocked is lost and has no other effect. If one channel has already recovered while the other remains blocked, photons in the recovered channel can again be recorded; such a detection blocks both channels again. Because exponential recovery is memoryless, re-blocking an already blocked channel leaves it simply blocked from that instant onward.

Recorded photons are strictly increasing, never coincide with a laser boundary, and are valid realizations of this process. The molecular state never changes merely because a photon is emitted or recorded.

The experiment retains a trace exactly when its second recorded photon occurs strictly before `trigger_deadline`. Every provided trace satisfies that rule. For each candidate model and scale, divide the full recorded-photon density for each trace by the exact probability that an unselected trace with the same initial molecular distribution, laser schedule and detector recovery rates would satisfy this second-photon entry rule. Compute this probability under the stochastic detector model above. Include the final no-recorded-photon interval through `duration` in the trace likelihood.

Compare all model/scale combinations by the sum of these conditional negative log likelihoods. Choose the smallest result. For an exact tie, prefer the model appearing first in `models`, then the smaller numeric scale. Do not add a prior.

For the chosen model and scale, return the entry probability for every trace schedule in input order. For each item in `queries`, return two posterior quantities at the requested continuous time, conditional on the complete recorded trace: the three molecular-state probabilities and the probability that each detector channel is live. Queries preserve input order, may occur at time zero or at the recording endpoint, and never occur exactly at a recorded photon time.

Also report posterior path statistics, summed over all traces under the selected model and scale:

- expected seconds spent in each of the three molecular states;
- expected seconds that detector channel 0 and channel 1 are blocked;
- expected counts of the four hidden molecular transitions 0→1, 1→0, 0→2 and 1→2.

Posterior quantities and path statistics must be computed under the stochastic detector model specified above.

Finally return `rate_score`, the derivative of the summed conditional log likelihood with respect to `log(kinetic_scale)` at the selected grid value while holding the selected model fixed. Let the scale vary continuously for this derivative. The derivative includes the model-dependent second-photon entry probability; do not reselect a grid point when taking it.

Write one UTF-8 JSON object to the requested output path with exactly these keys:

- `case_id`: unchanged input identifier.
- `model_id`: selected model id.
- `kinetic_scale`: selected numeric scale.
- `conditional_nll`: summed negative conditional log likelihood.
- `selection_probabilities`: one second-photon entry probability per trace, in trace order.
- `smoothed_states`: one three-element molecular posterior vector per query, in query order.
- `detector_live_probabilities`: one two-element vector per query giving the posterior live probability of channels 0 and 1.
- `dwell_seconds`: three nonnegative posterior expected molecular residence times, summed over traces.
- `detector_blocked_seconds`: two nonnegative posterior expected blocked times, summed over traces.
- `expected_switches`: a 3-by-3 array of nonnegative hidden molecular transition counts. Its diagonal and entire third row are zero.
- `rate_score`: the finite derivative defined above.

Use double precision without deliberate output rounding. Every molecular posterior vector must sum to one. The three dwell times must sum to the total duration of all input traces within normal floating-point error. Each detector live probability lies in [0,1]. Each detector blocked-time total lies between zero and the total recording duration. Create the output parent directory when necessary. Output must be smaller than 2 MiB.

Scored inputs have at most four models, seven scales, five traces, five laser intervals per trace, forty recorded photons per trace and six queries per trace. Durations are at most 0.45 seconds. Molecular transition rates lie between 0 and 8, brightnesses between 0 and 160, backgrounds between 0.1 and 3, laser gains between 0 and 1.7, scales between 0.5 and 2.2 and detector recovery rates between 20 and 120. Trigger deadlines lie between 0.05 and 0.14 seconds. Inputs are finite and every provided trace has positive selection probability.

A separate verifier executes your file without network access using single-threaded numerical libraries, a 90-second wall-clock limit, a 70-second CPU limit and a 2 MiB file-size cap. Each scored case is a fresh process.

You have 14400 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
