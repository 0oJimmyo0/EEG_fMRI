# PB-ASY1 — Replay-Free Asynchronous Multimodal Perception WEAR Feasibility

**Status:** COMPLETE — independently verified; descriptive only, no research decision.

Protocol SHA `8260604a1549ca76a9104708468df55e5c46cfcebe11fc61dd51ce3b01f223a5`; base HEAD `746c447d09f8c399f467fab255603631665c5117`.

| Regime | Arm | Method | Macro-F1 | CE | Accuracy | Transition F1 |
|---|---:|---|---:|---:|---:|---:|
| fixed0 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| fixed0 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| fixed0 | 3 | arrival_time_gru | 0.634256 | 1.289440 | 0.724696 | 0.1270537153385629 |
| fixed0 | 4 | delay_conditioned_gru | 0.641073 | 1.257765 | 0.729145 | 0.13825967039080544 |
| fixed0 | 5 | timestamp_correctable | 0.607229 | 2.896612 | 0.708985 | 0.10408889305995067 |
| fixed0 | 6 | correctable_no_transport | 0.607229 | 2.896612 | 0.708985 | 0.10408889305995067 |
| fixed0 | 7 | exact_chronological_replay | 0.607229 | 2.896612 | 0.708985 | 0.10408889305995067 |
| fixed1 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| fixed1 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| fixed1 | 3 | arrival_time_gru | 0.636476 | 1.293899 | 0.724998 | 0.11170001374228318 |
| fixed1 | 4 | delay_conditioned_gru | 0.640188 | 1.269489 | 0.727728 | 0.11245222954731614 |
| fixed1 | 5 | timestamp_correctable | 0.613638 | 2.390809 | 0.711984 | 0.08999394594128685 |
| fixed1 | 6 | correctable_no_transport | 0.604639 | 2.948149 | 0.706121 | 0.08459489084932847 |
| fixed1 | 7 | exact_chronological_replay | 0.613638 | 2.390809 | 0.711984 | 0.08999394594128685 |
| fixed2 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| fixed2 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| fixed2 | 3 | arrival_time_gru | 0.635345 | 1.300955 | 0.723199 | 0.10001708121468457 |
| fixed2 | 4 | delay_conditioned_gru | 0.639118 | 1.282729 | 0.726210 | 0.10160940000142131 |
| fixed2 | 5 | timestamp_correctable | 0.615744 | 2.043202 | 0.711299 | 0.08565977854963798 |
| fixed2 | 6 | correctable_no_transport | 0.601402 | 3.011230 | 0.702441 | 0.07833223678297913 |
| fixed2 | 7 | exact_chronological_replay | 0.615744 | 2.043202 | 0.711299 | 0.08565977854963798 |
| fixed4 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| fixed4 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| fixed4 | 3 | arrival_time_gru | 0.625902 | 1.347795 | 0.714742 | 0.08851732398281911 |
| fixed4 | 4 | delay_conditioned_gru | 0.631593 | 1.329370 | 0.720055 | 0.08569146418319874 |
| fixed4 | 5 | timestamp_correctable | 0.612300 | 1.643037 | 0.704658 | 0.09205404507181497 |
| fixed4 | 6 | correctable_no_transport | 0.594608 | 3.150940 | 0.694771 | 0.0645507163140029 |
| fixed4 | 7 | exact_chronological_replay | 0.612300 | 1.643037 | 0.704658 | 0.09205404507181497 |
| fixed8 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| fixed8 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| fixed8 | 3 | arrival_time_gru | 0.618433 | 1.418620 | 0.706006 | 0.07824236922746569 |
| fixed8 | 4 | delay_conditioned_gru | 0.612168 | 1.437369 | 0.704354 | 0.07474213801503649 |
| fixed8 | 5 | timestamp_correctable | 0.593048 | 1.415633 | 0.680693 | 0.12177852593399804 |
| fixed8 | 6 | correctable_no_transport | 0.579527 | 3.456655 | 0.677949 | 0.06263466653797148 |
| fixed8 | 7 | exact_chronological_replay | 0.593048 | 1.415633 | 0.680693 | 0.12177852593399804 |
| iid_uniform_0_8 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| iid_uniform_0_8 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| iid_uniform_0_8 | 3 | arrival_time_gru | 0.636501 | 1.333884 | 0.722939 | 0.09163070608915316 |
| iid_uniform_0_8 | 4 | delay_conditioned_gru | 0.640450 | 1.324193 | 0.724836 | 0.08948532741434816 |
| iid_uniform_0_8 | 5 | timestamp_correctable | 0.616487 | 1.763962 | 0.709225 | 0.09383141459801339 |
| iid_uniform_0_8 | 6 | correctable_no_transport | 0.597983 | 3.074513 | 0.698761 | 0.06276985939211294 |
| iid_uniform_0_8 | 7 | exact_chronological_replay | 0.616487 | 1.763962 | 0.709225 | 0.09383141459801339 |
| correlated_0_8 | 1 | inertial_only_gru | 0.576527 | 1.741887 | 0.666569 | 0.12913053879255432 |
| correlated_0_8 | 2 | synchronous_multimodal_gru | 0.699890 | 1.146082 | 0.774324 | 0.13418800052065186 |
| correlated_0_8 | 3 | arrival_time_gru | 0.634012 | 1.338017 | 0.719649 | 0.08848623195491774 |
| correlated_0_8 | 4 | delay_conditioned_gru | 0.636775 | 1.330557 | 0.722598 | 0.09399113454493487 |
| correlated_0_8 | 5 | timestamp_correctable | 0.614552 | 1.816480 | 0.703671 | 0.09759528154717319 |
| correlated_0_8 | 6 | correctable_no_transport | 0.596158 | 3.133713 | 0.695479 | 0.06975295154793468 |
| correlated_0_8 | 7 | exact_chronological_replay | 0.614552 | 1.816480 | 0.703671 | 0.09759528154717319 |

Full pairwise contrasts (all unordered arm pairs), positive counts, descriptive bootstrap CIs, latency P50/P95/P99, throughput, memory and replay speedup are in `acmmm/paper_b/CMJ_PBASY1_COMPARISON_TABLE.csv` and `PB_ASY0_PB_ASY1_RESULTS.json`.
