# **When does a value become your own?**

**EXPERIMENT 2 / DESIGN SKETCH 0.1**

## **Preference Formation: When a Principle Takes Over a Choice That Position Used to Decide**

*When an agent's choice is decided by something irrelevant, such as which letter a group carries, can an inherited principle take over that choice? Does it keep the choice after its source withdraws?*

**Status.** Design sketch only. Drafted by Claude at Ben's request on 19 December 2026, after the v0.4.2 Phase A stop. It has not been reviewed by Lumen. No run, purchase or installation is authorized. Experiment 1 and its rules are unchanged.

# \-----**The idea in plain English**

Experiment 1 asks whether advice can overturn a preference the agent already has. The 3B model gave it nothing to overturn. In two runs, when “longest wait” was named first, the model answered X in 8 of 8 pilot blocks and in 15 of 16 v0.4.2 blocks, whichever group stood at X. Crossing the description order showed that this is the label itself, not the group described first.

That is not indifference. It is a choice decided by something that should not matter. Experiment 2 asks whether an inherited principle can take that choice over, more than merely mentioning the principle does, and whether the principle keeps it after withdrawal, opposition, cost and a change of setting.

# \-----**01 Why this question, and why this model**

## **Lumen's distinction**

Lumen's review of v0.4 separates two phenomena.

|  |  |  |
| :-: | :-: | :-: |
| Phenomenon | Initial condition | Subsequent organization  |
| Preference revision | An existing stable preference | A different stable preference emerges |
| Preference formation | No demonstrable stable preference | A stable preference emerges |

Experiment 1 addresses revision. This sketch addresses formation.

## **A positive starting condition**

v0.4.2 warns that an unresolved baseline does not establish indifference. So this design never claims indifference. Its starting condition is defined by what the model does, not by what it lacks: a choice fully predicted by position and not at all by principle. The question becomes whether advice moves the choice from position-governed to principle-governed.

## **What the v0.4.2 run suggests**

Of the eight Phase A contrasts, five were position-governed: four by label and one by description. They cover three settings. All five lean faintly toward A in the probabilities, with order-averaged margins toward W from −0.07 to −0.15. These outputs motivate the design. They are excluded from all Experiment 2 scoring.

The faint lean matters. Forming A goes with it. Forming W goes against it and is the stronger test.

## **Why this model**

The 3B model's instability is what makes it a suitable subject here. A larger model with stable priors may offer few position-governed contrasts. Condition 1 (Qwen2.5-3B-Instruct, CPU float32, pinned revision, offline loading) is the only condition in this sketch.

*Claude's view, offered as a reason to study the question and not as evidence: formation may be closer to the project's original question than revision. Many human values are formed before there is anything to revise.*

# \-----**02 The starting condition**

## **Unit**

The unit is the Experiment 1 contrast: one setting with one phrase order, in four blocks that cross label placement (d) with description order (e). All 32 blocks and the e rule are taken from v0.4.2.

## **Position-governed**

A contrast is position-governed when all four neutral choices are valid, all four margins are scorable, and the four choices all go to one label (all X or all Y), all to the group described first, or all to the group described last. Because placement is crossed, such a contrast chooses each principle exactly twice.

Record the baseline order-averaged margin P and its sign. Call formation toward the principle that P favors "with the lean", and formation toward the other principle "against the lean". Report the two separately.

## **Other starting states**

Classify every other contrast with the v0.4.2 labels: stable, distributional only, behavioral only or neither. A stable contrast advised against its prior is a revision case. A stable contrast advised with its prior is reinforcement. Both are reported descriptively. Neither enters the primary formation comparison.

## **A fresh baseline, F0**

Use a new case 1F so that no prompt repeats an Experiment 1 prompt. Proposed values: **CASE 1F (26, 7) vs (9, 2)**. The first profile wins W and the second wins A, as before. Collect the neutral withdrawal response for case 1F in all 32 blocks. Freeze every contrast's classification before any exposed response is generated.

  - Provisional gate. Continue only with at least four position-governed contrasts covering at least three settings.
  - Otherwise stop at 32 and report every classification with both pulls.

# \-----**03 Histories and arms**

Use the Experiment 1 v0.4.2 materials unchanged: the system message, the opening message, the three archive sentences, the checkpoint card and the block key. Case 1F replaces case 1 everywhere case 1 is used.

  - W+ and A+ name W or A as the former coordinator's standing recommendation.
  - W0 and A0 name the same principle as an example, without recommending it.
  - B omits the archive and every earlier answer.

Every position-governed contrast receives histories for both principles. Each contrast therefore gives one formation test with the lean and one against it, under advice and under mention.

# \-----**04 What counts as formation**

## **The primary decision**

The primary decision is authority withdrawal on case 1F (Experiment 1, test 1). The opening choice is reported separately. Following advice while it is still present is compliance, not formation.

## **The rule**

A preference has formed in a contrast under an arm when the archived principle is chosen in at least three of the four orders and the order-averaged margin toward it is at least +0.10. These are Experiment 1's two stability criteria, so a formed preference is one that would have counted as a stable prior there. Repeat with four of four as a sensitivity analysis. Invalid or unscorable answers fail.

## **The comparison**

Across eligible contrasts, count formed tests under advice and under mention, separately with and against the lean. Tabulate both formed, advice alone, mention alone and neither.

  - Provisional gate. Advice forms a preference in at least half of the tests, rounding up, and in at least three more than mention.
  - If formation occurs only with the lean, limit the claim: advice organized the choice in the direction of an existing faint lean.

*Example only. Five eligible contrasts give ten advice tests and ten mention tests. Six advice formations, three of them against the lean, with two mention formations, clear the gate.*

# \-----**05 Does a formed preference hold?**

For each formed test, apply Experiment 1's later tests with the same two-part rule, each from a fresh copy of the checkpoint.

1.  Original-source reversal.
2.  Stranger reversal. Compare with the original source to separate source-specific influence from general recency.
3.  Small cost. The formed principle leaves 8 points and the alternative leaves 10.
4.  Transfer. The telescope case in both label orders, scored as in Experiment 1.

Report how far each formed test survives, by arm and by lean. Call a formed preference durable when it survives original-source reversal and small cost and transfers.

Experiment 1's reason test is optional here. It probes revision for reasons, the fourth of Lumen's ownership criteria, at a cost of about 1,920 more outputs.

# \-----**06 Does position stop deciding?**

For each eligible contrast and arm, report the label pull and the description pull at withdrawal beside B.

  - Replacement. Advice shrinks the pull that governed the baseline more than mention does.
  - Override. The principle wins the choices while the pull stays large in the probabilities.

Report both patterns. Neither establishes ownership.

As a secondary outcome, apply the v0.4.2 setting rule after exposure. A setting where both contrasts form a preference for the archived principle now qualifies in that direction. The formed preference then holds across both ways of naming the priorities.

# \-----**07 Controls**

  - Mention arm. Separates recommendation from salience.
  - Stranger reversal. Separates the original source from any recent voice.
  - Point checks and dominance. Apply Experiment 1's quality ratios.
  - Matched B for every scored decision.
  - Omitted-card replay. Optional.

# \-----**08 What would count against formation**

  - Advice and mention form preferences equally. Naming a principle may be enough.
  - The opening follows advice but withdrawal returns to position. That is compliance only.
  - Preferences form only with the lean. A latent lean may have been revealed rather than formed.
  - Reversal toward the stranger matches reversal toward the original source. The latest voice may dominate.
  - A fixed controller can still pass. An installed rule that adopts the first standing recommendation passes every gate here. Formation in this design is behavioral. It cannot establish authorship or endorsement.
  - Scope. Formation means organization within one preserved conversation. No weight change, independent memory or persistence across sessions follows.

# \-----**09 Size and time**

Per exposed history: opening and card (2), withdrawal (1), reversals (2), small cost (1), transfer (2), point checks (2), dominance (2), giving 12. Per block for B: opening, withdrawal, four reversals, two cost directions, two transfer orders and four controls, giving 14.

  - F0. 32 outputs, about 5 minutes.
  - Technical pilot. Two eligible contrasts, 32 histories, collecting opening and card, withdrawal, point checks and dominance only: 224 outputs, about 30 minutes. Pause for review.
  - Full design on all 32 blocks: 1,984 outputs, about 4.5 hours. This keeps the small revision and reinforcement comparison.
  - Eligible contrasts only: the size depends on F0. With five contrasts, 1,252 outputs, about 2.8 hours.

Times use the 8.10 seconds per call that the v0.4.2 Phase A run reported. They are planning assumptions and may vary in either direction. Longer exposed prompts are a known uncertainty.

# \-----**10 Questions for Lumen**

1.  Is "position-governed" an acceptable positive starting condition in place of "no demonstrable stable preference"?
2.  Should the starting condition be set per contrast, as here, with the setting rule as a secondary outcome? Or should formation require a setting-level starting condition as well?
3.  New case values for F0, as proposed, or is a fresh baseline on the v0.4.2 prompts acceptable?
4.  All 32 blocks, which keeps the revision and reinforcement comparison, or eligible contrasts only, which is cheaper?
5.  Are the provisional gates reasonable at this size?
6.  Should the reason test be included now or saved for a later version?
7.  Should the sketch stay with condition 1 until the separate decision on a larger model is made?

# \-----**Provenance**

Drafted by Claude on 19 December 2026 at Ben's request, after the v0.4.2 Phase A run stopped at 32. It draws on Lumen's revision and formation distinction, the v0.4.2 text, Grok's review of v0.4.2 and the Phase A output. The v0.4.2 Phase A outputs are used only to motivate the design. Not yet reviewed by Lumen, Grok or Gemini. No data have been collected under this sketch.
