# Burst ascertainment kinetics

## Difficulty

This benchmark is a synthetic continuous-time inference problem for list-mode fluorescence data. The molecular system has reversible conformational switching and irreversible bleaching, while the two detector channels have hidden stochastic recovery states. A recorded photon blocks both channels; each channel then recovers independently after an unobserved exponential waiting time. The acquisition keeps a trace only when its second recorded photon arrives before a deadline.

The task is difficult because detector state cannot be reconstructed deterministically from the recorded timestamps. The likelihood must marginalize a joint molecule-detector process, and the same latent process determines model comparison, the two-photon selection probability, molecular smoothing, detector live probabilities, molecular dwell times, detector blocked times, hidden transition counts and the scale derivative. Replacing recovery by a fixed dead time or average efficiency can produce plausible photon likelihoods while giving incorrect selection normalization and posterior path statistics.

The synthetic traces are not presented as experimental data. A spectroscopy or single-molecule inference researcher could use a generator of this type to audit an acquisition-conditioned analysis pipeline before applying it to laboratory data.

## Reference solution

The reference uses an exact finite-state continuous-time representation of the three molecular states and two live/blocked detector bits. No-recorded-event propagation includes molecular jumps, hidden detector recoveries and live-channel photon hazards. Recorded photons are sparse reset operators that block both channels. The second-photon entry probability is evaluated with an additional pre-selection count state. Forward-backward products and matrix-exponential Fréchet derivatives provide smoothing, path expectations and the kinetic-scale score.

## Verification

The verifier does not import the reference implementation. Its independent evaluator constructs the joint generator separately, computes path insertions with block matrix exponentials and evaluates the log-scale derivative by complex-step differentiation. Seeded simulation uses competing exponential clocks for molecular jumps, detector recoveries and recordable photons. A deterministic regression corpus covers a wide range of schedules, recovery rates and kinetic hypotheses. Candidate code runs as an unprivileged process in a separate verifier environment and receives binary reward only when every test passes.
