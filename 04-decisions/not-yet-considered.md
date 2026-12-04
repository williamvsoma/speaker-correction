# Not yet considered

Topics that have come up only in passing, or not at all. Each needs a discussion before it becomes a decision or an open question.

| ID | Topic | Why it matters |
|---|---|---|
| N-01 | Remaining measurement hardware details, including the computer. | The hardware on hand and the mic and clock options (Q-14, Q-19) are listed in [measurement.md](../03-architecture/measurement.md). |
| N-02 | Two ears instead of one mic. | A head shadows and delays sound between the ears. A dummy head or two mics would measure something closer to what is heard. |
| N-03 | The listener's body. | A person in the seat changes the sound field. Measurements are taken with the seat empty. |
| N-04 | Recalibration. | Furniture moves, speakers get nudged, seasons change. How often the system is re-measured, and how much effort that takes. |
| N-05 | Subwoofers, more than two speakers, and driving a speaker's drivers separately. | Each adds channels and changes what "per speaker" means. The monitors on hand take one channel each. |
| N-06 | The listening test. | How a blind comparison is run, with loudness matched, and who listens. |
| N-07 | Safety during long unattended recording runs. | P-25, P-26, P-27 and D-29 are [Agreed](../docs/adr/decisions.md#agreed). The starting values are agreed (P-28) until measurements on William's music replace them (Q-24). See [level limits](../03-architecture/level-limits.md). |
| N-08 | Sources at different sample rates. | The corrector is trained at one rate. Other rates need resampling or separate filters. |
| N-09 | Connections for a later physical box. | The proof of concept runs on the connected computer (D-11). Routing on the computer is agreed for the proof of concept (D-28). See [On the computer](../03-architecture/runtime.md#on-the-computer). |
| N-10 | Adapting while listening. | A mic left in the room could track drift. It would also hear the listener and everything else. |
| N-12 | The mic's phase response. | Agreed as P-16 in [Agreed](../docs/adr/decisions.md#agreed). |
| N-13 | A masking-based loss. | The experiment is [Agreed](../docs/adr/decisions.md#agreed) as D-20. The evaluation suggestion in P-15 waits for the masking and listening checks. |
| N-11 | Overfitting to the training music. | Covered by D-31. Reserve kinds of sound outside training and keep the final test locked until all choices are frozen. |
