# Fix 3: where the 1% and 4% timing errors come from

One model time unit = 12.9 ms, so 1% of the healthy total activation time (16.86 units = 217.5 ms) is 2.175 ms
and 4% is 8.7 ms.

## What the two cited papers actually give

| Paper | Read? | What it says about LAT timing error |
| --- | --- | --- |
| Gaeta, Bahnson, Henriquez 2021, Front. Physiol. 12:653645, doi 10.3389/fphys.2021.653645 | Partly: abstract, introduction, methods and the start of Results verbatim. Later Results and Discussion only through a summary. | Standard annotation at 1 kHz sampling resolves **1 ms**. The abstract also gives annotation error for LAT differences under 4 ms as a **percentage** (22.9% standard vs 3.8% for their method) from a simulation. It states **no millisecond annotation error for clinical recordings** in the text read. |
| Cantwell et al. 2015, Comput. Biol. Med., doi 10.1016/j.compbiomed.2015.04.027 | **No.** The publisher page returned 403, so only the DOI was confirmed. | Not known. Nothing from this paper may be quoted until someone reads the full text. |

So neither source, as read, gives a typical clinical LAT error in milliseconds.

## Sentence to use in the Methods (no invented value)

> One model time unit corresponds to 12.9 ms, so timing errors of 1% and 4% of the healthy total activation time are
> about 2.2 ms and 8.7 ms. We chose these to span the 1 ms sampling resolution of standard clinical annotation
> (Gaeta et al., 2021) up to several times that resolution; we did not take them from a measured clinical error.

## Do not write

- "Reported annotation errors are X ms" with any number for X.
- Any statement attributed to Cantwell et al. 2015 until its full text has been read.
- That 1% is "clinically realistic". Say only that it is about twice the 1 ms sampling resolution.

## To close this fix properly (the user's job)

Get the Cantwell 2015 full text (institutional access or the authors' PDF), find any statement on annotation or
timing uncertainty in ms, and either cite it here with the page, or leave the wording above as it stands.
Also read the Gaeta Discussion and Limitations (only a summary was available) before citing more than the 1 ms resolution.
