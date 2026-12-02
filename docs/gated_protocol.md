# Frozen obstacle-blind protocol

## Paired selection

- The 100 episode records are byte-canonicalized and checked against the
  known-map benchmark episode-record SHA-256:
  `86291b3d29486182e98652d330ac3616a3991b4e56208a1540e91d8a9f823b4d`.
- Valid sources are binary, connected, black-boundary PNG worlds of size 50
  or 100 from divisions 1–3.
- Division allocation is 34 / 33 / 33.
- Mode parity produces exactly 50 common-target and 50 multiple-target
  episodes.
- Agent count is `7 + (global_episode_index mod 7)`.
- Multiple-target counts cycle deterministically through 3–6.
- Starts and goals, source hashes, route lengths, and budgets are identical to
  the paired known-map protocol.
- The same ten animation episode IDs are retained in the same order.

Selection uses source identity and topology only, never GAT/controller
outcomes. The resulting obstacle-blind manifest SHA-256 is stored inside
[the selection manifest](../evidence/discrete/selection_manifest.json).

## Runtime contract

- Each agent owns an independent D* Lite planner over the complete
  four-connected square grid.
- The initial D* obstacle set is empty. The PNG obstacle map and offline route
  are never supplied to the planner.
- The step budget remains paired:
  `max(256, 8 × locked offline true-map route length)`.
- At a timestamp, the obstacle sender set is exactly
  `true obstacles ∩ union(active agents' wait/cardinal action spaces)`.
- Every selected obstacle is a sender-only node connected to every active
  mover in the GAT graph.
- The raw-five node features are current `(x, y)`, proposed `(x, y)`, and the
  agent/obstacle indicator.
- Runtime thresholds are the checkpoint's zero-false-negative calibration
  anchors: full `0.3972417414`, agents-only `0.8153398633`, and obstacle-only
  `0.8258088231`.
- The deployed veto is `full OR obstacles-only`.
- An obstacle-only veto permanently blocks the proposed cell for all D*
  planners unless that cell is already known free from a start, goal, or
  committed traversal.
- Agent/mixed moving-action vetoes and deterministic-priority losses block only
  the rejected directed edge for that agent and expire next timestamp.
- Native D* backtracking remains available; the controller does not impose the
  known-map immediate-reversal heuristic on a partially learned map.
- After deterministic priority protects stationary occupants, raw GAT flags on
  conflict-free no-op WAIT actions are retained for audit but are removed from
  the controller-effective veto set.
- If the same active IDs and positions recur without a new shared obstacle
  discovery, one nominal moving edge is selected in deterministic rotation and
  blocked privately for that timestamp. The repaired proposal is still passed
  through priority and the GAT.
- Exact collision labels are post-decision audit only. They cannot shield an
  action; a committed violation terminates that episode.

## Interpretation

The planner is obstacle-blind, but the sensor is not. Ground-truth obstacles
inside the current action-space union are deliberately exposed to the GAT.
The complete wall map appears in animations solely as viewer context.

The controller is decentralized at the D* state level but shares permanent
obstacle discoveries. It does not claim globally optimal multi-agent paths.

The obstacle-blind policy was piloted on
`d02_r13_multiple_0ca233062f` before the v4 replay. The backtracking/WAIT
policy was selected after v4 and the repeated-state escape after v5.
Therefore this v6 100-world comparison is an engineering regression study,
not a sealed test.
