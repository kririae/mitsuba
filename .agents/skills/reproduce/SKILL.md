---
name: reproduce
description: Use when bringing a published rendering method into Mitsuba for someone to learn by reading and rendering.
---

# Reproduce

Judge the implementation by the scenes it can render. Write it as a chapter the reader can execute. They should be able to follow one sample from the first random choice to its contribution on film, and work out the weight on paper.

## Read

- Start with the paper, its supplement and the authors' implementation. Identify the integral, sampling measure and assumptions. Cite the section or equation where it matters.
- Give independent chapters to separate agents. Ask a fresh reader to explain the estimator from the code. Give reviewers the user's own words. Opus Medium and Astra Medium are good choices for independent supervision.
- Keep the work within the user's budget, normally about two hours. Favor a scene that teaches something new over another hypothetical corner case. Skip reproducibility infrastructure.

## Write

- Keep the proposal, PDF, contribution, MIS weights and stopping rule visible in execution order. Use the paper's notation where it helps. Explain a change of measure beside the operation that performs it.
- Share a mechanism when its name lets the reader skip the body. Keep two similar passages if combining them would obscure either estimator.
- Use single precision throughout. No `double`, including intermediate arithmetic. No numerical defenses. Never use `isnan`, `isinf`, `isfinite` or equivalent tests. Do not add floors, clamps, cutoffs or fallback values to rescue arithmetic.
- A zero contribution outside the support of a BSDF follows from the integral. Replacing a small PDF with an arbitrary positive number changes it. Make that distinction in the code.

## Render

- Choose a scene that makes the new capability visible. Look at the image. Use a matching reference or turn off one mechanism to see which part accounts for the result.
- A fix needs a scene where the problem occurs. Show the defect, change the responsible operation and inspect the same scene again. A hypothetical light intensity is no reason to complicate the estimator.
- State which parts of the paper work, which were adapted and which remain outside the implementation. Keep claims about cost separate from comparisons at fixed camera sample counts.

## Deliver

- Keep research under `.scratch/`. Put generated files in a separate disposable directory, using `/srv/expm/KFR` for large runs. Keep source, scenes and reading notes out of that directory. Delete this run's artifacts when finished.
- Keep derivations and reading guides with the research notes. Do not add a README beside the implementation or advertise the method in the project README.
- Put renderer changes and teaching scenes on a branch based on the main line. When a pull request is requested, open a new one. Keep skill changes in their own commit.
