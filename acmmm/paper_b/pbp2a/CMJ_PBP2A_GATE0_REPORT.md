# PB-P2A GATE 0 — Outcome-Blind Qualification Report

**Status:** `GATE0_PASSED_AWAITING_PROTOCOL_FREEZE`. No retrieval outcome was computed in Gate 0.

- Data integrity: 34/34 authorized feature arrays (17 participants × inertial 600 / I3D 2048) verified against PB-N3B verified SHA-256/size/shape/dtype/finite records; annotation file SHA-256 `83aac59f8a86d863ccd4dc23867bed59c9f6d2f97cb030937bcd33537ad8f793`; `sbj_0`/sealed participants excluded; NaN/Inf entries 0; zero feature rows 0; sampled 1s grid `[0,1,2,...]` validated; original totals inertial rows 103431, visual rows 103431; sampled rows inertial 51717, visual 51717.
- Annotation alignment/support: strict full-containment eligible row fraction min/mean/max `0.420/0.589/0.796`; 17–18 activity classes present per participant (classes present min/max 17/18); total strict eligible rows 29258 / 51717; background/transition/partial-boundary windows excluded by strict containment.
- Roles: all 17 rotations partition 17 authorized participants into disjoint roles (5 IMU-only, 5 video-only, 3 paired-anchor, 4 held-out eval); no cross-role participant reuse.
- Anchors: 85 rotation×seed manifests; nested m [4, 8, 16, 32, 64, 128] all exact 128 max; participant-balanced; min separation ≥4s; high-pair budget 2048 available in all rotations/seeds (min count 2048).
- Candidate eligibility: 680 manifests (17 rotations ×5 seeds ×4 eval participants ×2 protocols); queries per manifest min/max `256/256`, total 174080; all candidate rows strict-eligible, nonbackground, 16 unique per query, center separation ≥2s pairwise and from true match; same-activity all candidates same class; mixed-activity min unique classes 5; target positions cover all 16; infeasible sets 0.
- Unresolved I3D caveat retained: I3D internal receptive-field/optical-flow boundary and upstream feature normalization fit `UNVERIFIED`; processed features used as given.
- Outcome-blind profile: rotation0 preprocessing CPU/wall `11.21/11.31` s; selection manifest build `88.06` s; peak RSS `839372800` B; projected total scoring CPU `0.161` /30 core-h; private/public caps preserved. No retrieval scoring performed before protocol freeze.
