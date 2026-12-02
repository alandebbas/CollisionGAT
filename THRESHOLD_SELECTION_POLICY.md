# Frozen-Weight Controller Threshold Policy

This policy is fixed before the development sweep is run.

## Data separation

- Pilot: 30 episodes, seed `20260801`; diagnostic only.
- Development: 40 new episodes, seed `20260811`; threshold selection only.
- Confirmation: 30 new episodes, seed `20260829`; evaluated once after lock.

Every suite has its own group-ID prefix and independently generated episode
contents. All three prefixes are disjoint from the primitive and controller
groups used for model training. The model weights remain frozen.

## Candidate thresholds

Sweep the checkpoint calibration threshold, every value from `0.10` through
`0.95` in increments of `0.025`, and `0.975` and `0.99`. Only the full-sender
output used by the controller is varied.

## Selection rule

First run the exact swept-geometry controller on the development suite. A GAT
threshold is eligible when both:

1. its arrived-agent count is at least 85% of the exact controller's count,
   rounded upward; and
2. its completed-episode count is at least 75% of the exact controller's count,
   rounded upward.

Rank eligible thresholds lexicographically by:

1. fewer episodes with an executed swept collision;
2. fewer executed collision events;
3. more completed episodes;
4. more arrived agents;
5. fewer repair evaluations;
6. fewer joint holds; and
7. lower threshold as the deterministic final tie-breaker.

If no threshold is eligible, first minimize the sum of the normalized arrival
and completion deficits, then apply the same ranking. This fallback is declared
before observing development results.

The chosen threshold, policy hash, checkpoint hash, development-manifest hash,
reference targets, and selected development metrics are written to a threshold
lock. The confirmation runner consumes that lock and contains no selection
step.
