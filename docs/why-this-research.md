# Why I Want to Recover the Structure of Constraint from Mobility Data

*A note on the question behind the project — written for anyone deciding whether it's worth doing.*

---

## A regularity that explains nothing

If you hand a mobility researcher a few weeks of someone's GPS trace, they can tell you striking things. They can tell you the person returns to a handful of significant places with stable frequency (González et al., 2008). They can tell you there is a near-universal ceiling on how predictable that person is — about 93% (Song et al., 2010). They can sort the person into a "returner" or an "explorer" (Pappalardo et al., 2015). The field has spent decades building this catalogue of statistical laws, and the laws are real and robust.

But none of them answers the question I actually care about. They tell me the *shape* of a person's movement. They don't tell me **why the shape is that shape**.

Here is the gap, made concrete. Two people have nearly identical traces: home, work, the same grocery store, rarely anything else. The statistics treat them as the same. But one of them stays in that narrow orbit because they like it — they have a car, money, time, and simply prefer routine. The other stays in it because they *can't* leave it — no transit, a caregiving obligation, a shift that ends after everything closes. Same trace. Opposite worlds. The regularities are blind to the difference, because the difference lives in the places they **didn't** go — and absence leaves no data.

That blindness is the thing I want to fix.

## The theory that has the words but never the data

There is already a beautiful vocabulary for this. In 1970, Torsten Hägerstrand asked "what about people in regional science?" and gave us **time geography**: the idea that a person, at any moment, sits inside a *space-time prism* — the set of places they could possibly reach given where they are, how much time they have, and how fast they can move. Constraints, in his language, are the forces that shrink that prism: **capability** (your own body, your resources), **coupling** (having to be somewhere with someone else), and **authority** (rules about where you're allowed to be).

It's a wonderful framework. And in fifty years, it has almost never been *recovered from data*. Time geography uses the prism as an **input** — you assume the constraints, draw the prism, and study what's inside it. The constraints are something you bring to the model. They are never something the model hands back to you.

So we have two traditions that have never properly met. Mobility science has the data and the regularities but treats mechanism as a black box. Time geography has the mechanism but treats constraint as an assumption. Nobody has gone to the data and asked it to **give the constraints back**.

That's the bridge I want to build.

## Why this is genuinely hard (and why I find that exciting)

The honest reason no one has done it is that **constraint is a counterfactual**. A constraint is, by definition, about a place you *could not* reach. But your trajectory only records where you *did* go. The evidence for constraint is precisely the evidence that doesn't exist. You are trying to measure a shadow.

For a long time this felt like a wall. The reframing that turned it into a tractable problem — and the reason I think the project is doable now — is to stop asking "what type of constraint is this?" and start asking a cleaner, prior question:

> Of all the places a person didn't visit, which ones did they **choose** to skip, and which ones **couldn't they reach**?

Two states. *Accessible-but-unvisited* is preference. *Constrained-unreachable* is structure. In the raw data they're identical — both are just blank cells on a map. But they are not actually the same, and I believe three independent signals can pull them apart:

1. **Geometry gives you a hard floor.** The space-time prism is computable. If a place is outside the prism, it is physically unreachable — no learning required, just arithmetic on position, time, and speed. That's a clean anchor for the "constrained" class.

2. **Perturbation makes constraints move.** This is the part I find most elegant. If you watch a population through an *exogenous shock* — an emergency that suddenly closes things, restricts movement, breaks routines — constraints shift and preferences don't. A place you stopped going to under the shock was probably propping up a constraint. A place you never went to either way was probably just not your thing. The shock doesn't prove constraints exist; it **separates them from taste**.

3. **Semantics tell you what a person should want.** If someone goes to a gym every day, a gym is clearly something they value. If there's a closer gym within reach that they never use, that's real preference. But if every gym that fits their profile sits *outside* their reach — that's constraint, lit up by the mismatch between what they evidently need and what they can actually get to.

No single signal carries the argument alone. Geometry proposes, perturbation adjudicates, semantics interpret. That layering is what makes me trust the result rather than just admire it.

## The test I can't talk my way out of

It's easy to build a model that produces a pretty story. The discipline I'm holding myself to is a validation that's hard to game.

The mobility regularities I mentioned at the start — the predictability ceiling, the conserved number of significant places — I don't treat them as background. I treat them as **the macroscopic fingerprints of microscopic constraint**. Which means: if my recovered constraint structure is actually correct, I should be able to feed it forward and have it **regenerate those laws on its own** — reproduce Song's 93% ceiling without ever being told that number existed.

If it can't, the model is wrong, and I'll know. That's the kind of falsifiability I want a project to have. Not "does the embedding look nice," but "does the thing it claims to have learned predict an independent, well-established fact it was never shown."

## Where it lands: not a taxonomy, a map of who gets left out

The second half of the project is where the question turns outward. Once I can identify *constrained* events, I use POI semantics — carefully, *after* identification, so the typology isn't smuggled in by my own assumptions — to ask not "is this capability or coupling or authority?" but something more useful:

> **Which classes of urban opportunity is this person structurally excluded from?** Healthcare? Employment? Education? Green space?

Aggregate that across a population and you get a **semantic map of accessibility inequality** — a picture of who is foreclosed from what, and how that foreclosure moves when the city is shocked. That is a far more concrete and policy-relevant object than an abstract constraint label. It's the difference between saying "this neighborhood experiences coupling constraints" and saying "people here cannot reach a clinic within a feasible trip, and the gap widens under disruption."

## Why me

I'm not coming to this cold. I've spent my work building the exact machinery this needs: spatio-temporal sequence models (LSTM and contrastive frameworks), stay-point detection, POI spatial joins, the full pipeline from raw GPS to publishable analysis. I've applied it to the GeoLife dataset for home-return dynamics and mobility clustering, and built a two-layer LSTM flow-prediction model fusing mobility history with urban context. I know how to make these systems run end to end.

What this project asks is that I point that same toolkit at a different target. Until now I've used it to **predict** where people go. I want to use it to recover **why they can't go elsewhere**. That's the step from forecasting to explanation, and it's the step I want to spend a PhD taking.

## The honest caveats

I'd rather state the limits than have them discovered. The primary dataset (YJMob100K) is discretized to 500 m cells and 30-minute bins, with anonymized geography — so the prism is coarse, sub-cell precision is off the table, and POI is known at the cell level, not the individual level. Accessibility claims are therefore framed as *exposure to opportunity classes*, relative to the observed panel, not as confirmed individual visits or population truth. A second, contrasting city (e.g. Paris) is part of the plan precisely because a single anonymized metro can't, on its own, separate jurisdiction-dependent constraints from universal ones. These aren't afterthoughts; they shape the design.

---

## The question, one more time

Trajectory data has been piling up for decades. We are very good at describing the trace and very bad at explaining the cage around it. I want to recover that cage — empirically, from the data, without assuming its shape in advance — and turn it into a map of who in a city can reach what.

That's why I want to do this.

---

### References

- González, M. C., Hidalgo, C. A., & Barabási, A.-L. (2008). Understanding individual human mobility patterns. *Nature*, 453, 779–782.
- Hägerstrand, T. (1970). What about people in regional science? *Papers of the Regional Science Association*, 24, 7–21.
- Pappalardo, L., et al. (2015). Returners and explorers dichotomy in human mobility. *Nature Communications*, 6, 8166.
- Song, C., Qu, Z., Blumm, N., & Barabási, A.-L. (2010). Limits of predictability in human mobility. *Science*, 327, 1018–1021.
- Yabe, T., et al. (2024). YJMob100K: City-scale and longitudinal dataset of anonymized human mobility trajectories. *Scientific Data*, 11, 397.
