---
title: "Mechanics-informed reinforcement learning for fixed-volume two-material topology optimization"
subtitle: "Sequential material reallocation under changes in structural loading"
author: "Research manuscript for author review"
date: "2 December 2026"
---

## Abstract

We study reinforcement learning as an operator that directly changes the material topology of a load-bearing structure. The learner selects paired interface edits that replace an equal area of the stiff and compliant phases. A fine-grid finite-element solution after each move supplies the compliance reward and the mechanical state for the next action. The two material systems use published Young's moduli and Poisson ratios for VeroWhite with Shore95 or TangoPlus. Feature vectors describe the existing load path through elastic energies, finite material-change bounds, and a local measure of coarse-to-fine discretization error. In 36 independent-start comparisons under unchanged loading, fitted Q iteration reduced fine-grid compliance by 12.90% on average with six additional fine solves, compared with 10.28% for a finite-variation mechanics baseline and 14.45% for one-step supervised action selection. In a load-change study of 32 starts, a restricted policy trained on simulated multi-step returns achieved a mean reduction of 56.70%, compared with 55.98% for the one-step learner and 55.19% for the finite-variation baseline. The results identify cases where reallocation moves with weaker immediate gains yield stronger subsequent designs. Grouped comparisons and feature ablations constrain claims of an average long-horizon or mesh-feature advantage.

**Keywords** reinforcement learning, two-material topology optimization, binary material redistribution, finite-element reanalysis, structural compliance

## 1. Introduction

For an existing two-phase design, a change in the load direction or point of application can render the original stiff-material path inefficient. A useful optimization policy must decide where to remove stiff material and where to transfer it as the elastic field changes. The design problem in this work is a sequence of fixed-volume material reallocations in a deformable, perfectly bonded two-phase continuum.

Prior studies have established structural topology optimization by reinforcement learning. Brown et al. trained a policy to remove material and demonstrated progressive refinement. Sun et al. combined evolutionary material updates with an element value function. Gongora et al. directly changed two-material composite layouts to target effective moduli. Oh et al. used continuous reinforcement learning with exact volume projection. These are direct precedents for learned topology edits, material selection, and volume control. [Brown et al.](https://doi.org/10.1016/j.matdes.2022.110672) · [Sun et al.](https://hit.alljournals.cn/html/jhit_cn/2021/1/20210109.html) · [Gongora et al.](https://arxiv.org/abs/2110.05260) · [Oh et al.](https://doi.org/10.1016/j.cma.2026.119446)

The question addressed here is how much value sequential learning adds to mechanically informed, binary material exchanges on fixed-volume structures. We evaluate unchanged loading and a change from the original service load. We derive features from measurable constituent properties and the actual finite-element response. We compare learners sharing the same action candidates and paid fine-grid solves to separate improvements due to learning immediate exchange effects from improvements due to using multiple future steps.

## 2. Two-material structural model

Let $x_e\in\{0,1\}$ designate the phase on cell $e$ of a regular design lattice. The stiff-cell budget is $\sum_e x_e=\operatorname{round}(0.42N)$, where $N$ is the number of active design cells. Since each cell has the same area and thickness, the constraint fixes both phase volumes. The equilibrium and objective are

$$
K_h(x)u_h(x)=f_h,\qquad
C_h(x)=f_h^\mathsf{T}u_h(x).
$$

The plane-stress constitutive matrices use the initial tangent elastic parameters listed below. The two phases are modeled as perfectly bonded and isotropic. Model loading is applied as a traction distributed over a prescribed edge interval. Refining only the analysis mesh inherits the same material map and preserves the integrated traction and boundary constraints. The quoted material properties are measured in the source study and used here in simulated structures. [Ubaid et al., Supplementary Table S1](https://bpb-us-e1.wpmucdn.com/sites.mit.edu/dist/1/746/files/2024/09/Shanmugan__Wardle-ScientificReports2018-adherend-grading-AM-joint-tailoring-w-SI.pdf#page=13)

| Phase | Young's modulus (MPa) | Poisson ratio |
|---|---:|---:|
| VeroWhite | 2085 | 0.340 |
| Shore95 | 46.0 | 0.440 |
| TangoPlus | 0.63 | 0.495 |

The analysis uses fully integrated bilinear quadrilaterals. The design grids are 18 by 10 for cantilever and half MBB beams, 18 by 14 with inactive exterior cells for an L-shaped bracket, and 20 by 10 for a three-point bending geometry. The learner is trained on analyses with two subdivisions per design-cell coordinate and is evaluated on four subdivisions. Selected fixed-layout results are recomputed with eight subdivisions.

For initialization, a filtered SIMP formulation interpolates the full constitutive tensor between the two materials with $\rho^3$ and rounds the resulting field to the common stiff-phase count. In the unchanged-load study, the simulation and edit reward use the same load as initialization. In the load-change study, the policy starts from an existing topology generated for the original load and receives all further finite-element feedback under the new load.

## 3. Reinforcement-learning topology updates

### 3.1 Actions and mechanical observations

At each step, the action exchanges equally sized patches of the two materials. A patch contains one design cell or two face-adjacent cells. The action converts a soft patch touching the stiff phase into stiff material and changes an equal-sized stiff patch at an interface into soft material. The implementation checks the hard-phase count after each edit. The complete state includes the material map, prescribed load and support, and the remaining budget. The policy acts on fixed-length candidate features extracted from this state. Each edit changes the current topology and therefore changes the mechanical response and the available later actions.

The action generator pools a small number of candidates under coarse and fine sensitivities, their discrepancy, local elastic error energy, and complementary-energy scores. Every learned and deterministic exchange policy uses this candidate generator, so policy comparisons probe the ordering within the same state-dependent action set. Coverage of the full combinatorial set of swaps is outside this restricted formulation.

For a proposed material update from A to B, let $g_A=Gu_A$ be the reference strain coordinates, $K_B=G^\mathsf{T}H_BG$ the candidate stiffness, and $t_A=H_Ag_A$ the verified equilibrium stress in the discrete energy coordinates. The primal lower bound and complementary upper bound are

$$
L_A(B)=2f^\mathsf{T}u_A-g_A^\mathsf{T}H_Bg_A,\qquad
U_A(B)=t_A^\mathsf{T}H_B^{-1}t_A.
$$

Only the exchanged cells change their material contributions. The interval width increases with the stiffness jump and strain energy in those cells. It supplies a different description of a binary exchange from a first derivative. The local mesh indicator sums $g^\mathsf{T}H_e g$ on the fine cells within a candidate patch, using $g=G(u_f-Pu_c)$ on the current layout. Both stresses and displacements used to score an action come from the already evaluated current layout. A fine solve on the chosen modified layout supplies the actual observation and reward.

### 3.2 Learning and same-budget baselines

The first study fits finite-horizon tree-based Q functions through Bellman recursion. A normalized fine-compliance change supplies the reward, with clipping to bound the influence of large changes during training. The one-step baseline uses the same model class, observed transitions, features, and feasible actions. It selects an action by immediate reward. The load-change study collects action branches of one to three steps followed by a preliminary greedy policy. A fitted action-value model uses the best fine-grid compliance reached within each branch. A restricted variant ranks a shortlist of moves close to the greatest estimated immediate gain. Earlier work introduced batch fitted Q learning. [Ernst et al.](https://www.jmlr.org/papers/v6/ernst05a.html)

The deterministic baselines include coarse and fine first-order sensitivities, a random admissible exchange, fine-grid SIMP, and finite-variation reanalysis. The reanalysis baseline ranks each exchange with a one-direction relaxation of its primal energy. It sets $r_B=f-K_Bu_A$, applies a diagonal inverse of $K_B$ to obtain $p$, and adds $(r_B^\mathsf{T}p)^2/(p^\mathsf{T}K_Bp)$ to the trial lower bound. The baseline enumerates the same action candidates and performs one full fine analysis after an exchange. This comparison is motivated by finite-variation sensitivity and conjugate-gradient reanalysis for discrete topology optimization. [Cunha et al.](https://doi.org/10.1007/s00158-021-03066-z)

All methods share the initial cost and receive an additional budget of 2, 4, or 6 fine solves. The comparison returns the best actually verified layout reached in the budget. A fine-grid SIMP update consumes one solve on the relaxed density and one solve to verify its binary candidate. Counts and elapsed times are recorded separately. The offline fine evaluations used for learning are additional to deployment cost and are disclosed independently.

## 4. Results

### 4.1 Same-load optimization

The training phase generated 2,880 transitions from 1,795 distinct, cached fine solves. The test contains 36 initial layouts in 18 geometry–load–material groups, with new load cases and a held-out structural family. After six extra solves, Fitted Q reduced compliance by 12.90% on average, compared with 9.16% for fine first-order sensitivity and 10.28% for the finite-variation baseline. The stronger one-step learner achieved 14.45%.

| Procedure | 2 solves | 4 solves | 6 solves |
|---|---:|---:|---:|
| Fine sensitivity | 8.92% | 9.11% | 9.16% |
| Finite variation | 8.53% | 10.12% | 10.28% |
| Fine-grid SIMP | 4.68% | 5.13% | 5.66% |
| One-step supervised | 10.51% | 12.74% | 14.45% |
| Fitted Q | 10.32% | 12.11% | 12.90% |
| Fitted Q with explicit mesh-error features removed | 10.80% | 11.84% | 13.15% |

The six-solve difference of fitted Q relative to the supervised learner was −1.55 percentage points. An exploratory 95% percentile interval from resampling complete geometry–load–material groups was [−3.07, −0.06] percentage points. The analogous difference versus finite variation was +2.62 points with an interval [−0.06, 7.00]. Large gains relative to poor high-contrast starts drive part of the mean. The corresponding medians at six solves were 2.75% for Fitted Q, 5.16% for one-step learning, and 1.53% for finite variation.

### 4.2 Redesign after a load change

The branch training used 841 first-action branches. The pilot and branch generation consumed 543 and 2,024 fine solves, respectively. The holdout uses 32 starting layouts in 16 geometry–load–material groups. Both layouts within a group share the same physical conditions. A short multi-step policy reaches an average reduction of 56.70% after six extra solves. The one-step and finite-variation baselines reach 55.98% and 55.19%. The differences are substantially smaller than the reductions relative to the initial designs.

| Procedure | 2 solves | 4 solves | 6 solves |
|---|---:|---:|---:|
| Fine sensitivity | 51.19% | 52.22% | 52.71% |
| Finite variation | 51.68% | 53.97% | 55.19% |
| Fine-grid SIMP | 3.47% | 16.32% | 34.78% |
| One-step supervised | 52.50% | 55.22% | 55.98% |
| Multi-step action values | 52.32% | 55.01% | 56.19% |
| Restricted multi-step policy | 52.23% | 55.72% | 56.70% |

Relative to the one-step learner, the restricted multi-step policy has a six-solve mean gain of 0.73 percentage points. It wins 22 comparisons and loses nine, with one tie. The exploratory grouped interval [−0.15, 1.97] percentage points includes zero. Consequently, these results locate a promising use of multi-step learning in structural redesign and leave the size of its average improvement uncertain.

![Half MBB beam under an unseen load shift. The upper panels show the old measured-property material design and the redesign under the changed traction. Deep blue is the stiff phase. The lower panels show the net exchange and the best verified compliance history. The restricted multi-step policy lowers compliance by 13.01% in this illustrative start, while the shared-input one-step learner retains its initial design.](results/rl_redesign_mechanics.png)

To isolate the consequence of the selected first move, we reproduced the first exchanges from the multi-step and one-step learners and continued both branches for two further moves with the same finite-variation rule. The methods selected different first moves in 27 starts. In six starts, the multi-step learner's first move achieved a smaller measured one-step gain but led to a better best-verified design after the common continuation. The counterfactual shows that action choice can have delayed structural consequences. It is an existence result within the simulated layout set.

Using a preselected subset of eight load-change cases, we recomputed material maps with eight subdivisions per coordinate. The unrestricted multi-step and one-step policies averaged 58.14% and 57.24% compliance reductions on this subset. Finite-element grid refinement therefore preserved the overall direction of that subset difference. It also changed some individual rankings, as expected when two binary load paths have small differences in compliance.

<!-- TRANSFER_RESULTS -->

## 5. Discussion

Sequential reinforcement learning directly forms a new topology in this framework. Its effect is separable from coarse or fine verification scheduling because the selected action changes both the material assignment and the mechanics of the next state. The unchanged-load experiment shows that immediate reward prediction can account for much of the advantage over local mechanics rules. Load movement creates more opportunities for a sequence to redirect a structural load path. The observations under the common two-step continuation locate such opportunities in the current data. The average performance difference remains small relative to the variability across independent load and material groups.

The explicit elastic mesh-error features have a plausible mechanical interpretation. In these runs, removing them from the learned feature vector gave similar results. The shared candidate generator still uses coarse and fine information. A full causal claim for mesh awareness requires an action-generator ablation as well as a feature ablation.

The scope is two-dimensional plane-stress computational optimization with fixed design resolution, prescribed tractions, ideal bonding, and SIMP initialization. Exact hard-phase volume does not by itself enforce a minimum feature size, stress constraints, or physical printability. A manufactured test would additionally quantify interface compliance and printer-induced anisotropy. Related multimaterial topology optimization experiments use three-point bending and independently characterized polymers. [Montemurro et al.](https://doi.org/10.1016/j.compstruct.2023.117838)

## 6. Conclusions

A finite-horizon policy can directly reallocate stiff and compliant material while preserving both phase volumes and can improve the verified structural compliance under tight fine-analysis budgets. Under unchanged loading, the common-data one-step learner is the strongest tested learned comparator. After a load change, the multi-step policy gives a higher mean in one experiment and yields physically identifiable delayed gains on several individual layouts. These results support load-path redesign as a setting for further investigation of multi-step reinforcement learning. The grouped comparisons define the present evidence on generalization and average benefit.

## Data and reproducibility

The project contains the finite-element code, exact phase maps, learning and action logs, materials, and holdout results. All results were generated locally from the provided scripts with deterministic seed assignments. AI assistance was used for literature organization, experimental code and manuscript preparation. Author information and venue-specific declarations are pending.

