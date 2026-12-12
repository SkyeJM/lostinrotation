# Findings

`lir analyze` writes this file from the tables under `runs/default/results/`. The decision rule is carried over unchanged from the commit made before the eval run. To change anything else, change `src/lir/analyze.py` and rerun.

## The question

When the mid-layer states of one language model are rotated into another model and patched in, how much of the receiver's next-token loss comes back, and what is the missing part made of? The loss ledger splits what one rotation fit on web text still loses into coverage, curvature, shape and residual.

Model A is `Qwen/Qwen2.5-1.5B`, read at block 14. Model B is `ibm-granite/granite-3.1-2b-base`, read at block 20. Each direction is scored on 1,350 eval documents in 9 classes. Losses are in nats per token. Numbers in parentheses are 95% bootstrap intervals over documents. The `dialogue` class is SODA, whose dialogues are machine-generated.

Headline numbers:

- **A into B** (Qwen2.5-1.5B into granite-3.1-2b-base). On `web`, `global` recovers 0.608 (0.591 to 0.625) of the loss, and token identity alone recovers 0.537 (0.528 to 0.546). Averaged over the classes, `global` leaves an excess of 2.616 nats over the receiver's own loss. Of that: coverage 21%, curvature 2%, shape 0%, residual 76%. Tokens whose pairing is inexact are 16% of the eval tokens and carry 60% of that excess. The decision rule reads **One key**.
- **B into A** (granite-3.1-2b-base into Qwen2.5-1.5B). On `web`, `global` recovers 0.952 (0.945 to 0.957) of the loss, and token identity alone recovers 0.696 (0.684 to 0.708). Averaged over the classes, `global` leaves an excess of 1.562 nats over the receiver's own loss. Of that: coverage 55%, curvature 6%, shape 8%, residual 31%. Tokens whose pairing is inexact are 4% of the eval tokens and carry 21% of that excess. The decision rule reads **Mixed**.

## Decision rule

Written on December 10, 2026, before any eval document was read by a model.

The loss ledger splits each class's excess loss into coverage, curvature, shape and residual, in that order. Curvature is `excess_pooled - excess_local`: the loss recovered only by a rotation of the class's own. The rule below is applied to each direction, A to B and B to A, separately.

- **One key**: curvature is under 10% of `excess_global` in at least seven of the nine classes.
- **Keyring**: curvature is over 25% of `excess_global`, with an interval that excludes zero, in at least three classes.
- **Mixed**: anything else, reported class by class.

Intervals are 95% bootstrap intervals over documents, with 1,000 resamples.

## What the data supports

Curvature is `excess_pooled - excess_local`. Its share is of `excess_global` and is signed, so a negative curvature counts as under 10%. "An interval that excludes zero" is read as the interval of the curvature in nats.

- **A into B: One key.** Curvature is under 10% of `excess_global` in 9 of the 9 classes (`web`, `wiki_en`, `code`, `math`, `dialogue`, `french`, `structured`, `poetry`, `punct`); one key needs 7. It is over 25% with an interval that excludes zero in 0 (none); keyring needs 3.
- **B into A: Mixed.** Curvature is under 10% of `excess_global` in 6 of the 9 classes (`web`, `wiki_en`, `math`, `french`, `structured`, `punct`); one key needs 7. It is over 25% with an interval that excludes zero in 0 (none); keyring needs 3.

| Class | A into B: curvature, nats | B into A: curvature, nats | A into B: share | B into A: share |
| --- | --- | --- | --- | --- |
| `web` | 0.007 (-0.005 to 0.018) | 0.011 (-0.018 to 0.033) | 0.3% | 1.9% |
| `wiki_en` | 0.006 (-0.009 to 0.021) | 0.009 (-0.006 to 0.023) | 0.2% | 1.1% |
| `code` | 0.230 (0.204 to 0.256) | 0.306 (0.280 to 0.334) | 8.0% | 13.5% |
| `math` | 0.011 (-0.006 to 0.028) | 0.051 (0.026 to 0.077) | 0.5% | 3.6% |
| `dialogue` | 0.020 (0.009 to 0.032) | 0.074 (0.059 to 0.087) | 1.1% | 13.3% |
| `french` | 0.046 (0.027 to 0.063) | 0.023 (-0.003 to 0.044) | 1.2% | 0.5% |
| `structured` | -0.003 (-0.015 to 0.010) | 0.156 (0.134 to 0.180) | -0.1% | 8.7% |
| `poetry` | 0.064 (0.054 to 0.073) | 0.053 (0.036 to 0.073) | 2.5% | 10.3% |
| `punct` | 0.079 (0.073 to 0.085) | 0.096 (0.080 to 0.116) | 4.2% | 5.7% |

For `web`, `local` equals `global` by construction, so its curvature is the negative of its coverage and the class counts toward the rule as measured.

- **Size check, A into B.** `pooled` sees 278,046 fit positions and `global` and `local` at most 30,000. Refit on 30,000 positions, `pooled` moves most in `code`: its recovery changes by -0.007 (-0.008 to -0.006). The limit is 0.02. No class moves by more than the limit, so the ledger is not sensitive to fit size by this check. With the refit in `pooled`'s place the rule reads **One key** (under 10% in 9 classes, over 25% in 0).
- **Size check, B into A.** `pooled` sees 242,685 fit positions and `global` and `local` at most 30,000. Refit on 30,000 positions, `pooled` moves most in `wiki_en`: its recovery changes by -0.003 (-0.004 to -0.003). The limit is 0.02. No class moves by more than the limit, so the ledger is not sensitive to fit size by this check. With the refit in `pooled`'s place the rule reads **Mixed** (under 10% in 6 classes, over 25% in 0).

## Recovery and fidelity by class and map

Recovery is `(L_mean - L_c) / (L_mean - L_native)`: 0 at the `mean` floor and 1 at the receiver's own loss. Context recovery uses the `tokonly` floor in place of `mean`, so it is what a map adds to token identity. Fidelity is `1 - KL_c / KL_mean`. A recovery is left out where its floor is within 0.5 nats of `native`.

### A into B: Qwen2.5-1.5B into granite-3.1-2b-base

Recovery from the `mean` floor:

| Class | native loss | mean loss | `tokonly` | `global` | `pooled` | `local` | `flex` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `web` | 1.934 | 8.564 | 0.537 (0.528 to 0.546) | 0.608 (0.591 to 0.625) | 0.607 (0.589 to 0.625) | 0.608 (0.591 to 0.625) | 0.599 (0.582 to 0.615) |
| `wiki_en` | 1.706 | 8.665 | 0.571 (0.558 to 0.584) | 0.568 (0.557 to 0.580) | 0.577 (0.565 to 0.589) | 0.578 (0.566 to 0.590) | 0.564 (0.552 to 0.576) |
| `code` | 1.520 | 10.147 | 0.607 (0.594 to 0.619) | 0.665 (0.656 to 0.674) | 0.768 (0.759 to 0.776) | 0.795 (0.785 to 0.803) | 0.799 (0.789 to 0.808) |
| `math` | 0.634 | 8.536 | 0.716 (0.708 to 0.723) | 0.715 (0.702 to 0.727) | 0.776 (0.763 to 0.788) | 0.777 (0.764 to 0.789) | 0.773 (0.759 to 0.785) |
| `dialogue` | 1.160 | 7.618 | 0.660 (0.653 to 0.669) | 0.709 (0.698 to 0.720) | 0.763 (0.753 to 0.774) | 0.766 (0.756 to 0.778) | 0.763 (0.752 to 0.775) |
| `french` | 1.624 | 9.707 | 0.627 (0.620 to 0.634) | 0.534 (0.523 to 0.544) | 0.626 (0.618 to 0.634) | 0.632 (0.624 to 0.640) | 0.626 (0.619 to 0.635) |
| `structured` | 1.916 | 9.974 | 0.799 (0.780 to 0.818) | 0.653 (0.646 to 0.659) | 0.778 (0.762 to 0.795) | 0.778 (0.761 to 0.794) | 0.803 (0.788 to 0.819) |
| `poetry` | 2.836 | 8.184 | 0.535 (0.525 to 0.546) | 0.532 (0.519 to 0.545) | 0.563 (0.550 to 0.576) | 0.575 (0.561 to 0.588) | 0.574 (0.561 to 0.587) |
| `punct` | 3.940 | 9.701 | 0.972 (0.970 to 0.973) | 0.677 (0.672 to 0.682) | 0.914 (0.910 to 0.919) | 0.928 (0.924 to 0.932) | 0.941 (0.937 to 0.945) |

Context recovery from the `tokonly` floor:

| Class | tokonly loss | `global` | `pooled` | `local` | `flex` |
| --- | --- | --- | --- | --- | --- |
| `web` | 5.004 | 0.154 (0.112 to 0.197) | 0.152 (0.109 to 0.198) | 0.154 (0.112 to 0.197) | 0.134 (0.091 to 0.177) |
| `wiki_en` | 4.691 | -0.006 (-0.048 to 0.032) | 0.015 (-0.026 to 0.054) | 0.017 (-0.025 to 0.056) | -0.016 (-0.055 to 0.021) |
| `code` | 4.911 | 0.149 (0.115 to 0.181) | 0.410 (0.383 to 0.435) | 0.477 (0.453 to 0.500) | 0.488 (0.464 to 0.511) |
| `math` | 2.881 | -0.003 (-0.052 to 0.046) | 0.211 (0.165 to 0.258) | 0.216 (0.169 to 0.262) | 0.201 (0.153 to 0.248) |
| `dialogue` | 3.353 | 0.142 (0.106 to 0.176) | 0.303 (0.268 to 0.336) | 0.312 (0.278 to 0.345) | 0.303 (0.269 to 0.335) |
| `french` | 4.641 | -0.250 (-0.294 to -0.209) | -0.002 (-0.035 to 0.030) | 0.013 (-0.019 to 0.043) | -0.001 (-0.031 to 0.028) |
| `structured` | 3.535 | -0.727 (-0.882 to -0.603) | -0.105 (-0.147 to -0.072) | -0.107 (-0.149 to -0.072) | 0.022 (-0.015 to 0.051) |
| `poetry` | 5.321 | -0.006 (-0.042 to 0.027) | 0.059 (0.023 to 0.092) | 0.085 (0.050 to 0.117) | 0.083 (0.048 to 0.115) |
| `punct` | 4.104 | not reported | not reported | not reported | not reported |

Fidelity:

| Class | `tokonly` | `global` | `pooled` | `local` | `flex` |
| --- | --- | --- | --- | --- | --- |
| `web` | 0.537 (0.528 to 0.546) | 0.598 (0.581 to 0.614) | 0.596 (0.579 to 0.613) | 0.598 (0.581 to 0.614) | 0.590 (0.573 to 0.606) |
| `wiki_en` | 0.567 (0.554 to 0.579) | 0.556 (0.545 to 0.567) | 0.565 (0.554 to 0.577) | 0.565 (0.554 to 0.576) | 0.552 (0.540 to 0.564) |
| `code` | 0.603 (0.590 to 0.615) | 0.662 (0.653 to 0.672) | 0.760 (0.751 to 0.768) | 0.786 (0.777 to 0.794) | 0.791 (0.782 to 0.800) |
| `math` | 0.718 (0.710 to 0.725) | 0.716 (0.703 to 0.728) | 0.770 (0.758 to 0.783) | 0.769 (0.757 to 0.782) | 0.765 (0.752 to 0.778) |
| `dialogue` | 0.669 (0.662 to 0.676) | 0.699 (0.689 to 0.710) | 0.745 (0.734 to 0.756) | 0.743 (0.732 to 0.755) | 0.743 (0.732 to 0.755) |
| `french` | 0.623 (0.616 to 0.631) | 0.528 (0.518 to 0.539) | 0.615 (0.607 to 0.622) | 0.620 (0.613 to 0.628) | 0.615 (0.608 to 0.623) |
| `structured` | 0.766 (0.746 to 0.786) | 0.651 (0.645 to 0.658) | 0.765 (0.749 to 0.782) | 0.764 (0.747 to 0.782) | 0.788 (0.773 to 0.804) |
| `poetry` | 0.526 (0.517 to 0.536) | 0.528 (0.516 to 0.541) | 0.555 (0.543 to 0.567) | 0.563 (0.551 to 0.575) | 0.564 (0.552 to 0.576) |
| `punct` | 0.944 (0.943 to 0.945) | 0.669 (0.665 to 0.673) | 0.907 (0.904 to 0.910) | 0.919 (0.917 to 0.922) | 0.931 (0.928 to 0.934) |

### B into A: granite-3.1-2b-base into Qwen2.5-1.5B

Recovery from the `mean` floor:

| Class | native loss | mean loss | `tokonly` | `global` | `pooled` | `local` | `flex` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `web` | 2.337 | 14.873 | 0.696 (0.684 to 0.708) | 0.952 (0.945 to 0.957) | 0.951 (0.945 to 0.956) | 0.952 (0.945 to 0.957) | 0.961 (0.957 to 0.965) |
| `wiki_en` | 2.229 | 14.278 | 0.731 (0.720 to 0.741) | 0.933 (0.929 to 0.936) | 0.946 (0.942 to 0.949) | 0.947 (0.943 to 0.950) | 0.957 (0.954 to 0.960) |
| `code` | 1.650 | 14.462 | 0.683 (0.667 to 0.699) | 0.824 (0.817 to 0.829) | 0.905 (0.900 to 0.910) | 0.929 (0.924 to 0.934) | 0.935 (0.930 to 0.939) |
| `math` | 0.508 | 12.768 | 0.796 (0.790 to 0.803) | 0.884 (0.880 to 0.887) | 0.924 (0.920 to 0.927) | 0.928 (0.924 to 0.932) | 0.942 (0.938 to 0.946) |
| `dialogue` | 1.406 | 15.212 | 0.850 (0.844 to 0.855) | 0.960 (0.957 to 0.962) | 0.969 (0.967 to 0.972) | 0.975 (0.972 to 0.977) | 0.984 (0.981 to 0.987) |
| `french` | 2.195 | 15.603 | 0.774 (0.766 to 0.780) | 0.669 (0.658 to 0.680) | 0.934 (0.931 to 0.936) | 0.935 (0.932 to 0.939) | 0.944 (0.941 to 0.947) |
| `structured` | 2.540 | 13.742 | 0.886 (0.876 to 0.896) | 0.841 (0.838 to 0.844) | 0.935 (0.926 to 0.942) | 0.949 (0.942 to 0.955) | 0.963 (0.958 to 0.968) |
| `poetry` | 3.882 | 15.449 | 0.803 (0.793 to 0.812) | 0.955 (0.952 to 0.959) | 0.961 (0.957 to 0.965) | 0.965 (0.961 to 0.969) | 0.976 (0.972 to 0.979) |
| `punct` | 4.041 | 14.585 | 0.984 (0.983 to 0.985) | 0.841 (0.839 to 0.844) | 0.962 (0.959 to 0.964) | 0.971 (0.969 to 0.973) | 0.986 (0.985 to 0.988) |

Context recovery from the `tokonly` floor:

| Class | tokonly loss | `global` | `pooled` | `local` | `flex` |
| --- | --- | --- | --- | --- | --- |
| `web` | 6.154 | 0.841 (0.821 to 0.858) | 0.838 (0.821 to 0.853) | 0.841 (0.821 to 0.858) | 0.872 (0.860 to 0.883) |
| `wiki_en` | 5.464 | 0.749 (0.736 to 0.763) | 0.799 (0.787 to 0.811) | 0.801 (0.790 to 0.813) | 0.840 (0.830 to 0.850) |
| `code` | 5.709 | 0.443 (0.411 to 0.471) | 0.700 (0.681 to 0.717) | 0.775 (0.759 to 0.789) | 0.794 (0.779 to 0.808) |
| `math` | 3.005 | 0.430 (0.408 to 0.451) | 0.625 (0.607 to 0.642) | 0.645 (0.627 to 0.663) | 0.716 (0.701 to 0.731) |
| `dialogue` | 3.482 | 0.733 (0.713 to 0.749) | 0.796 (0.778 to 0.813) | 0.832 (0.815 to 0.847) | 0.893 (0.875 to 0.910) |
| `french` | 5.231 | -0.460 (-0.533 to -0.393) | 0.707 (0.694 to 0.721) | 0.714 (0.700 to 0.728) | 0.752 (0.741 to 0.765) |
| `structured` | 3.813 | -0.397 (-0.527 to -0.280) | 0.425 (0.391 to 0.457) | 0.547 (0.519 to 0.576) | 0.676 (0.651 to 0.701) |
| `poetry` | 6.163 | 0.773 (0.756 to 0.789) | 0.801 (0.782 to 0.818) | 0.824 (0.806 to 0.841) | 0.877 (0.862 to 0.892) |
| `punct` | 4.207 | not reported | not reported | not reported | not reported |

Fidelity:

| Class | `tokonly` | `global` | `pooled` | `local` | `flex` |
| --- | --- | --- | --- | --- | --- |
| `web` | 0.696 (0.684 to 0.708) | 0.943 (0.937 to 0.948) | 0.942 (0.937 to 0.947) | 0.943 (0.937 to 0.948) | 0.954 (0.950 to 0.957) |
| `wiki_en` | 0.727 (0.717 to 0.737) | 0.917 (0.913 to 0.921) | 0.928 (0.924 to 0.931) | 0.932 (0.929 to 0.935) | 0.944 (0.941 to 0.947) |
| `code` | 0.681 (0.664 to 0.697) | 0.821 (0.815 to 0.827) | 0.901 (0.896 to 0.906) | 0.925 (0.920 to 0.929) | 0.931 (0.926 to 0.935) |
| `math` | 0.803 (0.796 to 0.809) | 0.890 (0.887 to 0.893) | 0.927 (0.924 to 0.931) | 0.931 (0.927 to 0.935) | 0.943 (0.940 to 0.947) |
| `dialogue` | 0.849 (0.844 to 0.854) | 0.951 (0.949 to 0.953) | 0.960 (0.958 to 0.962) | 0.966 (0.964 to 0.968) | 0.974 (0.972 to 0.977) |
| `french` | 0.766 (0.759 to 0.773) | 0.660 (0.649 to 0.670) | 0.919 (0.916 to 0.922) | 0.922 (0.918 to 0.926) | 0.932 (0.928 to 0.935) |
| `structured` | 0.857 (0.845 to 0.868) | 0.829 (0.825 to 0.832) | 0.913 (0.905 to 0.921) | 0.928 (0.921 to 0.935) | 0.942 (0.936 to 0.947) |
| `poetry` | 0.794 (0.785 to 0.802) | 0.929 (0.925 to 0.932) | 0.929 (0.926 to 0.933) | 0.934 (0.931 to 0.938) | 0.949 (0.946 to 0.952) |
| `punct` | 0.971 (0.970 to 0.972) | 0.851 (0.848 to 0.854) | 0.951 (0.948 to 0.953) | 0.964 (0.962 to 0.965) | 0.977 (0.976 to 0.977) |

### Controls

| Direction | Class | `randrot` recovery | `otherdoc` recovery | `selfmap` loss minus `native` |
| --- | --- | --- | --- | --- |
| A into B | `web` | -0.108 | -0.608 | +0.00001 |
| A into B | `wiki_en` | -0.193 | -0.514 | +0.00005 |
| A into B | `code` | -0.166 | -0.108 | -0.00001 |
| A into B | `math` | -0.147 | -0.272 | +0.00001 |
| A into B | `dialogue` | -0.156 | -0.582 | -0.00003 |
| A into B | `french` | -0.271 | -0.281 | +0.00002 |
| A into B | `structured` | -0.275 | -0.106 | -0.00005 |
| A into B | `poetry` | -0.217 | -0.489 | -0.00009 |
| A into B | `punct` | -0.440 | 0.568 | -0.00003 |
| B into A | `web` | 0.404 | 0.039 | +0.00000 |
| B into A | `wiki_en` | 0.251 | 0.007 | -0.00000 |
| B into A | `code` | 0.166 | 0.100 | +0.00001 |
| B into A | `math` | 0.184 | 0.039 | +0.00000 |
| B into A | `dialogue` | 0.437 | 0.127 | +0.00000 |
| B into A | `french` | 0.133 | 0.085 | +0.00000 |
| B into A | `structured` | 0.018 | 0.015 | +0.00000 |
| B into A | `poetry` | 0.437 | 0.284 | +0.00000 |
| B into A | `punct` | 0.319 | 0.759 | +0.00000 |

- **A control check fails.** B into A, `randrot` recovers 0.404 on `web`, and the limit set for the eval run is 0.15. The limit was kept and the failure is on record. The next point gives its cause.
- **Recovery depends on the floor.** A into B, the `mean` floor on `web` costs 8.56 nats, and a uniform guess over the receiver's 49,152 tokens would cost 10.80. B into A, the `mean` floor on `web` costs 14.87 nats, and a uniform guess over the receiver's 151,936 tokens would cost 11.93. A floor above a uniform guess makes every recovery in that direction read high, and lets a control that carries no information recover some of it. Compare the two directions in nats, as the ledger does.

## The ledger

The split is sequential, in this order: coverage (`excess_global - excess_pooled`), curvature (`excess_pooled - excess_local`), shape (`excess_local - excess_flex`), residual (`excess_flex`). The four lines sum to `excess_global`. A line can be negative, and it is reported as measured.

### A into B: Qwen2.5-1.5B into granite-3.1-2b-base

| Class | excess_global | coverage | curvature | shape | residual |
| --- | --- | --- | --- | --- | --- |
| `web` | 2.596 (2.476 to 2.721) | -0.007 (-0.018 to 0.005) | 0.007 (-0.005 to 0.018) | -0.062 (-0.074 to -0.052) | 2.658 (2.536 to 2.783) |
| `wiki_en` | 3.003 (2.919 to 3.088) | 0.062 (0.047 to 0.078) | 0.006 (-0.009 to 0.021) | -0.099 (-0.125 to -0.074) | 3.033 (2.945 to 3.124) |
| `code` | 2.887 (2.787 to 2.989) | 0.884 (0.837 to 0.933) | 0.230 (0.204 to 0.256) | 0.037 (0.016 to 0.057) | 1.735 (1.650 to 1.827) |
| `math` | 2.254 (2.154 to 2.361) | 0.482 (0.461 to 0.502) | 0.011 (-0.006 to 0.028) | -0.033 (-0.047 to -0.021) | 1.795 (1.696 to 1.905) |
| `dialogue` | 1.881 (1.810 to 1.949) | 0.352 (0.339 to 0.365) | 0.020 (0.009 to 0.032) | -0.020 (-0.030 to -0.011) | 1.529 (1.452 to 1.602) |
| `french` | 3.771 (3.678 to 3.857) | 0.747 (0.692 to 0.806) | 0.046 (0.027 to 0.063) | -0.042 (-0.056 to -0.027) | 3.020 (2.951 to 3.080) |
| `structured` | 2.795 (2.736 to 2.859) | 1.006 (0.895 to 1.128) | -0.003 (-0.015 to 0.010) | 0.209 (0.197 to 0.220) | 1.583 (1.501 to 1.663) |
| `poetry` | 2.501 (2.408 to 2.596) | 0.163 (0.147 to 0.179) | 0.064 (0.054 to 0.073) | -0.003 (-0.014 to 0.008) | 2.278 (2.191 to 2.371) |
| `punct` | 1.859 (1.826 to 1.894) | 1.366 (1.344 to 1.391) | 0.079 (0.073 to 0.085) | 0.074 (0.064 to 0.084) | 0.339 (0.314 to 0.362) |

As shares of `excess_global`:

| Class | coverage | curvature | shape | residual |
| --- | --- | --- | --- | --- |
| `web` | 0% | 0% | -2% | 102% |
| `wiki_en` | 2% | 0% | -3% | 101% |
| `code` | 31% | 8% | 1% | 60% |
| `math` | 21% | 0% | -1% | 80% |
| `dialogue` | 19% | 1% | -1% | 81% |
| `french` | 20% | 1% | -1% | 80% |
| `structured` | 36% | 0% | 7% | 57% |
| `poetry` | 7% | 3% | 0% | 91% |
| `punct` | 73% | 4% | 4% | 18% |

### B into A: granite-3.1-2b-base into Qwen2.5-1.5B

| Class | excess_global | coverage | curvature | shape | residual |
| --- | --- | --- | --- | --- | --- |
| `web` | 0.606 (0.533 to 0.695) | -0.011 (-0.033 to 0.018) | 0.011 (-0.018 to 0.033) | 0.117 (0.086 to 0.166) | 0.489 (0.440 to 0.543) |
| `wiki_en` | 0.812 (0.766 to 0.859) | 0.161 (0.146 to 0.175) | 0.009 (-0.006 to 0.023) | 0.125 (0.112 to 0.139) | 0.517 (0.480 to 0.556) |
| `code` | 2.261 (2.184 to 2.347) | 1.043 (0.987 to 1.099) | 0.306 (0.280 to 0.334) | 0.076 (0.058 to 0.095) | 0.836 (0.777 to 0.898) |
| `math` | 1.424 (1.382 to 1.467) | 0.486 (0.457 to 0.520) | 0.051 (0.026 to 0.077) | 0.177 (0.158 to 0.197) | 0.709 (0.663 to 0.755) |
| `dialogue` | 0.555 (0.522 to 0.592) | 0.132 (0.118 to 0.146) | 0.074 (0.059 to 0.087) | 0.127 (0.117 to 0.138) | 0.223 (0.186 to 0.262) |
| `french` | 4.434 (4.276 to 4.598) | 3.543 (3.376 to 3.713) | 0.023 (-0.003 to 0.044) | 0.116 (0.104 to 0.130) | 0.752 (0.711 to 0.792) |
| `structured` | 1.779 (1.726 to 1.831) | 1.047 (0.947 to 1.143) | 0.156 (0.134 to 0.180) | 0.163 (0.142 to 0.187) | 0.413 (0.369 to 0.460) |
| `poetry` | 0.517 (0.475 to 0.557) | 0.063 (0.042 to 0.081) | 0.053 (0.036 to 0.073) | 0.121 (0.102 to 0.143) | 0.279 (0.242 to 0.318) |
| `punct` | 1.672 (1.641 to 1.704) | 1.269 (1.245 to 1.293) | 0.096 (0.080 to 0.116) | 0.163 (0.151 to 0.175) | 0.144 (0.130 to 0.158) |

As shares of `excess_global`:

| Class | coverage | curvature | shape | residual |
| --- | --- | --- | --- | --- |
| `web` | -2% | 2% | 19% | 81% |
| `wiki_en` | 20% | 1% | 15% | 64% |
| `code` | 46% | 14% | 3% | 37% |
| `math` | 34% | 4% | 12% | 50% |
| `dialogue` | 24% | 13% | 23% | 40% |
| `french` | 80% | 1% | 3% | 17% |
| `structured` | 59% | 9% | 9% | 23% |
| `poetry` | 12% | 10% | 23% | 54% |
| `punct` | 76% | 6% | 10% | 9% |

### The structure ladder

On up to 2,000 paired eval positions per class. Each score is shown minus the mean of 20 nulls: a shuffled pairing for the first two rungs and a random rotation for the third. A class that keeps the first two rungs and loses the third points to shape. A class that loses all three points to residual. These numbers come from the stored states, not from the token table.

A into B:

| Class | local: 10-NN overlap | global: linear CKA | metric: cosine after `local` |
| --- | --- | --- | --- |
| `web` | 0.397 (raw 0.402) | 0.600 (raw 0.668) | 0.576 (raw 0.618) |
| `wiki_en` | 0.417 (raw 0.422) | 0.625 (raw 0.674) | 0.569 (raw 0.617) |
| `code` | 0.467 (raw 0.472) | 0.655 (raw 0.707) | 0.570 (raw 0.678) |
| `math` | 0.519 (raw 0.524) | 0.778 (raw 0.809) | 0.599 (raw 0.717) |
| `dialogue` | 0.523 (raw 0.528) | 0.715 (raw 0.750) | 0.584 (raw 0.746) |
| `french` | 0.374 (raw 0.379) | 0.587 (raw 0.637) | 0.554 (raw 0.619) |
| `structured` | 0.468 (raw 0.473) | 0.738 (raw 0.756) | 0.625 (raw 0.756) |
| `poetry` | 0.353 (raw 0.358) | 0.589 (raw 0.640) | 0.523 (raw 0.657) |
| `punct` | 0.500 (raw 0.505) | 0.732 (raw 0.746) | 0.415 (raw 0.853) |

B into A:

| Class | local: 10-NN overlap | global: linear CKA | metric: cosine after `local` |
| --- | --- | --- | --- |
| `web` | 0.524 (raw 0.529) | 0.731 (raw 0.801) | 0.661 (raw 0.709) |
| `wiki_en` | 0.536 (raw 0.541) | 0.754 (raw 0.804) | 0.647 (raw 0.704) |
| `code` | 0.578 (raw 0.583) | 0.754 (raw 0.804) | 0.628 (raw 0.729) |
| `math` | 0.587 (raw 0.592) | 0.837 (raw 0.866) | 0.642 (raw 0.766) |
| `dialogue` | 0.611 (raw 0.616) | 0.829 (raw 0.866) | 0.659 (raw 0.796) |
| `french` | 0.495 (raw 0.500) | 0.735 (raw 0.784) | 0.618 (raw 0.702) |
| `structured` | 0.567 (raw 0.572) | 0.854 (raw 0.870) | 0.670 (raw 0.833) |
| `poetry` | 0.517 (raw 0.522) | 0.757 (raw 0.810) | 0.629 (raw 0.734) |
| `punct` | 0.521 (raw 0.526) | 0.756 (raw 0.770) | 0.435 (raw 0.848) |

### What the source never knew

Where the pairing is exact and both models predict the same next characters, the source's own loss can be set beside the receiver's. A token is flagged where the source's loss is more than 1 nat above the receiver's. The last column is the share of `excess_flex`, on the comparable tokens, that falls on flagged ones. It is left out where `flex` leaves no excess on those tokens to split.

| Direction | Class | tokens comparable | source loss | receiver loss | tokens flagged | excess_flex on comparable tokens | share of it on flagged tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A into B | `web` | 70% | 2.185 | 2.140 | 8% | 0.564 (0.517 to 0.619) | 0.23 (0.21 to 0.26) |
| A into B | `wiki_en` | 67% | 1.980 | 1.848 | 11% | 0.803 (0.739 to 0.870) | 0.23 (0.21 to 0.25) |
| A into B | `code` | 59% | 1.868 | 1.883 | 6% | 0.483 (0.439 to 0.531) | 0.17 (0.14 to 0.19) |
| A into B | `math` | 83% | 0.474 | 0.638 | 2% | 0.553 (0.522 to 0.587) | 0.02 (0.01 to 0.03) |
| A into B | `dialogue` | 80% | 1.355 | 1.239 | 10% | 0.358 (0.334 to 0.386) | 0.27 (0.24 to 0.29) |
| A into B | `french` | 60% | 2.033 | 1.825 | 13% | 0.716 (0.667 to 0.763) | 0.29 (0.27 to 0.31) |
| A into B | `structured` | 70% | 2.194 | 2.032 | 11% | 0.304 (0.271 to 0.339) | 0.43 (0.38 to 0.47) |
| A into B | `poetry` | 63% | 3.575 | 3.194 | 21% | 0.496 (0.446 to 0.550) | 0.60 (0.55 to 0.65) |
| A into B | `punct` | 73% | 4.104 | 4.071 | 12% | -0.070 (-0.080 to -0.060) | not reported |
| B into A | `web` | 82% | 2.140 | 2.185 | 6% | 0.292 (0.253 to 0.339) | 0.25 (0.21 to 0.30) |
| B into A | `wiki_en` | 81% | 1.848 | 1.980 | 6% | 0.253 (0.233 to 0.274) | 0.22 (0.20 to 0.25) |
| B into A | `code` | 64% | 1.883 | 1.868 | 6% | 0.349 (0.315 to 0.387) | 0.28 (0.24 to 0.32) |
| B into A | `math` | 91% | 0.638 | 0.474 | 8% | 0.526 (0.493 to 0.562) | 0.32 (0.29 to 0.35) |
| B into A | `dialogue` | 89% | 1.239 | 1.355 | 5% | 0.078 (0.060 to 0.096) | 0.32 (0.26 to 0.41) |
| B into A | `french` | 74% | 1.825 | 2.033 | 6% | 0.294 (0.263 to 0.330) | 0.17 (0.14 to 0.19) |
| B into A | `structured` | 81% | 2.032 | 2.194 | 5% | 0.124 (0.103 to 0.147) | 0.27 (0.21 to 0.32) |
| B into A | `poetry` | 76% | 3.194 | 3.575 | 7% | 0.079 (0.053 to 0.107) | 0.60 (0.46 to 0.87) |
| B into A | `punct` | 74% | 4.071 | 4.104 | 12% | -0.051 (-0.060 to -0.043) | not reported |

## The anatomy

One ridge model per direction predicts `log(1 + kl_global)` for every eval token from its class, token class, frequency bin, pairing and context band. A coefficient is a level's distance from the average token of its feature, other features equal. The three largest whose intervals exclude zero:

- **A into B**: `exact` = `inexact` at +1.291 (+1.279 to +1.302, 44,887 tokens); `class` = `punct` at +0.278 (+0.261 to +0.294, 30,874 tokens); `class` = `web` at -0.201 (-0.217 to -0.183, 36,748 tokens).
- **B into A**: `exact` = `inexact` at +1.042 (+1.019 to +1.065, 10,160 tokens); `class` = `french` at +0.694 (+0.664 to +0.725, 30,513 tokens); `class` = `web` at -0.289 (-0.308 to -0.267, 31,131 tokens).

By token class, under `global`:

| Token class | A into B: excess_global | A into B: kl_global | B into A: excess_global | B into A: kl_global |
| --- | --- | --- | --- | --- |
| `whitespace` | 2.273 (2.195 to 2.358) | 2.329 (2.259 to 2.408) | 1.451 (1.351 to 1.560) | 1.348 (1.284 to 1.416) |
| `digit` | 1.054 (0.969 to 1.141) | 1.110 (1.031 to 1.193) | 1.090 (1.005 to 1.195) | 1.146 (1.066 to 1.241) |
| `symbol` | 2.219 (2.179 to 2.260) | 2.311 (2.272 to 2.350) | 1.600 (1.558 to 1.647) | 1.754 (1.715 to 1.796) |
| `cap_word` | 3.823 (3.712 to 3.938) | 3.818 (3.712 to 3.925) | 1.439 (1.373 to 1.505) | 1.569 (1.508 to 1.629) |
| `word` | 2.959 (2.885 to 3.043) | 2.994 (2.924 to 3.074) | 1.598 (1.539 to 1.659) | 1.739 (1.690 to 1.791) |
| `piece` | 2.817 (2.746 to 2.888) | 2.856 (2.791 to 2.927) | 1.934 (1.869 to 1.995) | 2.057 (1.998 to 2.118) |
| `other` | 0.977 (0.850 to 1.110) | 0.996 (0.902 to 1.100) | 2.302 (2.152 to 2.454) | 2.501 (2.360 to 2.635) |

By context band, under `global`:

| Context band | A into B: excess_global | A into B: kl_global | B into A: excess_global | B into A: kl_global |
| --- | --- | --- | --- | --- |
| `1-7` | 1.967 (1.886 to 2.047) | 2.194 (2.127 to 2.265) | 1.121 (1.070 to 1.170) | 1.392 (1.350 to 1.433) |
| `8-31` | 2.561 (2.507 to 2.615) | 2.591 (2.540 to 2.641) | 1.579 (1.539 to 1.624) | 1.692 (1.655 to 1.732) |
| `32-127` | 2.652 (2.621 to 2.692) | 2.682 (2.651 to 2.719) | 1.603 (1.573 to 1.636) | 1.684 (1.657 to 1.714) |
| `128+` | 2.681 (2.633 to 2.733) | 2.711 (2.665 to 2.762) | 1.602 (1.557 to 1.646) | 1.664 (1.624 to 1.705) |

By frequency bin, under `global`:

| Frequency bin | A into B: excess_global | A into B: kl_global | B into A: excess_global | B into A: kl_global |
| --- | --- | --- | --- | --- |
| `0` | 2.858 (2.794 to 2.928) | 2.897 (2.832 to 2.964) | 1.801 (1.767 to 1.837) | 1.913 (1.883 to 1.946) |
| `1` | 3.153 (3.094 to 3.221) | 3.132 (3.076 to 3.201) | 1.690 (1.640 to 1.743) | 1.760 (1.717 to 1.804) |
| `2` | 2.866 (2.797 to 2.938) | 2.915 (2.849 to 2.981) | 1.552 (1.491 to 1.613) | 1.660 (1.609 to 1.714) |
| `3` | 3.405 (3.332 to 3.487) | 3.422 (3.349 to 3.501) | 1.511 (1.453 to 1.568) | 1.620 (1.571 to 1.670) |
| `4` | 2.110 (2.052 to 2.168) | 2.133 (2.076 to 2.190) | 1.292 (1.241 to 1.348) | 1.306 (1.264 to 1.350) |
| `5` | 2.044 (1.985 to 2.102) | 2.218 (2.167 to 2.271) | 1.388 (1.338 to 1.439) | 1.435 (1.396 to 1.475) |

By pairing, under `global`:

| Pairing | A into B: excess_global | A into B: kl_global | B into A: excess_global | B into A: kl_global |
| --- | --- | --- | --- | --- |
| `exact` | 1.255 (1.233 to 1.280) | 1.324 (1.304 to 1.347) | 1.300 (1.276 to 1.327) | 1.401 (1.378 to 1.425) |
| `inexact` | 9.514 (9.438 to 9.590) | 9.372 (9.297 to 9.446) | 9.037 (8.864 to 9.208) | 8.898 (8.733 to 9.055) |

### Where the pairing is inexact

A receiver position is paired with the last source token that ends at or before it. Where the two tokenizers do not end together, that source token ends earlier, so its state was computed before the source had read all of the receiver's token. No map can restore what the state never held. The table gives the excess under `global` on each kind of position, and the share of `excess_global` and of the residual (`excess_flex`) that falls on the inexactly paired ones.

| Direction | Class | exact | excess_global, exact | excess_global, inexact | share of excess_global on inexact | share of residual on inexact |
| --- | --- | --- | --- | --- | --- | --- |
| A into B | `web` | 84% | 0.56 (0.52 to 0.61) | 12.71 (12.42 to 12.98) | 82% | 79% |
| A into B | `wiki_en` | 81% | 0.91 (0.85 to 0.98) | 12.17 (11.98 to 12.38) | 75% | 75% |
| A into B | `code` | 80% | 1.86 (1.78 to 1.95) | 7.05 (6.86 to 7.23) | 49% | 69% |
| A into B | `math` | 90% | 1.24 (1.20 to 1.27) | 11.83 (11.54 to 12.13) | 51% | 65% |
| A into B | `dialogue` | 89% | 0.84 (0.81 to 0.86) | 10.49 (10.16 to 10.80) | 60% | 75% |
| A into B | `french` | 78% | 1.82 (1.75 to 1.89) | 10.72 (10.54 to 10.89) | 62% | 81% |
| A into B | `structured` | 82% | 1.71 (1.59 to 1.85) | 7.46 (7.34 to 7.60) | 48% | 81% |
| A into B | `poetry` | 80% | 0.77 (0.72 to 0.84) | 9.51 (9.28 to 9.75) | 75% | 82% |
| A into B | `punct` | 87% | 1.59 (1.56 to 1.62) | 3.69 (3.58 to 3.80) | 25% | 107% |
| B into A | `web` | 99% | 0.47 (0.41 to 0.55) | 10.29 (9.58 to 11.03) | 24% | 30% |
| B into A | `wiki_en` | 98% | 0.62 (0.59 to 0.65) | 10.79 (10.11 to 11.43) | 25% | 38% |
| B into A | `code` | 88% | 1.27 (1.19 to 1.35) | 9.59 (9.36 to 9.82) | 51% | 54% |
| B into A | `math` | 100% | 1.38 (1.34 to 1.42) | 11.71 (10.04 to 13.23) | 3% | 7% |
| B into A | `dialogue` | 99% | 0.48 (0.46 to 0.51) | 10.34 (9.03 to 11.77) | 14% | 35% |
| B into A | `french` | 95% | 4.15 (3.99 to 4.32) | 10.30 (9.91 to 10.66) | 11% | 60% |
| B into A | `structured` | 96% | 1.52 (1.45 to 1.58) | 8.64 (8.25 to 9.03) | 18% | 73% |
| B into A | `poetry` | 98% | 0.30 (0.27 to 0.33) | 9.93 (9.42 to 10.46) | 43% | 77% |
| B into A | `punct` | 89% | 1.51 (1.48 to 1.54) | 2.90 (2.80 to 3.01) | 20% | 105% |

The isolated swap patches one position and leaves the rest native. On `web` under `global`, at the same positions: A into B, 2.547 nats of KL with one state swapped against 2.783 with every state swapped; B into A, 0.389 nats of KL with one state swapped against 0.655 with every state swapped. `results/tables/isolated.csv` has every class.

## Limits

- The result covers one model pair and one layer pair, with both models under 3B parameters. [Plato's Imprint](https://divergentlabs.xyz/blog/platos-imprint) (Divergent Labs, November 30, 2026) reports that transfer into a receiver rose from 49% at 0.5B to 86% at 32B, so a small pair may overstate what larger models lose. That figure counts single-token fact swaps that succeed, from one donor model into six sizes of one receiver family. It is not a loss on running text.
- The ledger is sequential and depends on fit size. The size check above says by how much.
- Token positions line up only approximately across tokenizers. A into B, 84% of eval tokens pair exactly; B into A, 96% of eval tokens pair exactly.
- Alignment in one pair says nothing about convergence across models. Those are separate questions.
- Recovery is measured from the `mean` floor, and that floor is not equally neutral in the two models (see Controls).
- `dialogue` text is machine-generated (SODA), so its numbers describe model-written dialogue.
- [TransLatent](https://arxiv.org/abs/2612.09098) (a preprint of December 5, 2026), whose pairing rule and recovery measure this run uses, reports a recovery of 0.888 on held-out web text and 0.748 on Python code from one source model: the mean over 30 directed pairs of six models of 7B to 12B parameters (its Table A23). The nearest numbers here are those of `global`: A into B, 0.608 (0.591 to 0.625) on `web` and 0.665 (0.656 to 0.674) on `code`; B into A, 0.952 (0.945 to 0.957) on `web` and 0.824 (0.817 to 0.829) on `code`. They are not like for like. The models, their sizes and the map differ, and the `mean` floor is not equally neutral in the two models here.
- The two works quoted above are a blog post and a preprint, not peer-reviewed papers. Their figures were read at the sources on December 12, 2026.
- The nearest prior work appeared within two weeks of this project's design. `README.md` dates the latest prior-work search and lists what it found.

## Reproduction

```bash
lir corpus
lir sweep
lir extract --model A
lir extract --model B
lir fit
lir evaluate --direction A2B
lir evaluate --direction B2A
lir evaluate --direction A2B --size-check
lir evaluate --direction B2A --size-check
lir analyze
```

The run behind these numbers: macOS-26.2-arm64-arm-64bit, Python 3.12.15, torch 2.15.0, on `mps` in `float16`. `lir evaluate --direction A2B` took 60 minutes. `lir evaluate --direction B2A` took 35 minutes. Config hash `d2a3d1d3671f`, seed 0. The decision rule was committed as `d3e1c4d` on 2026-12-10, before the eval run. `config.yaml` has changed since that run and now hashes to `53ca8bb7b2f6`. `DECISIONS.md` records each change.

`lir analyze` needs only the files under `results/`. It reuses the ladder table when the stored states are not on disk.
