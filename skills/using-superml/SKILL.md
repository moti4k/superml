---
name: using-superml
description: Route ML research, planning, verification, debugging, iteration, and experiment logging to the appropriate SuperML skill.
---

# Use SuperML

Read the relevant skill for the current task. Start by checking the repository's existing evaluator, experiment history, and constraints.

| Task | Skill |
| --- | --- |
| Review a paper, write-up, or technique | `ml-research` |
| Extract methods and test transfer from a contest solution | `ml-competition` |
| Design a training or deployment workflow | `ml-plan` |
| Review code, math, data flow, or configuration | `ml-verify` |
| Diagnose a failure | `ml-debug` |
| Choose the next experiment | `ml-iterate` |
| Record a hypothesis and observed result | `ml-experiment` |

Ground claims in primary sources, installed version information, and local measurements when available. Put citations next to the claims they support. Mark assumptions and missing evidence explicitly. Prefer a small controlled check when a missing fact changes the decision. Follow the user's constraints on network access, compute, and deployment.

## From a brief to a decision

For a new project, summarize the prediction or decision unit, the metric and its direction, the inputs available at decision time, the evaluation population and the resource limit. State any unresolved assumption that could change the split or model choice. For an existing project, recover these from code and run records first.

When the SuperML checkout is available, run its tools from that directory using absolute paths to the project’s inputs. Keep experiment outputs in the target project or a separate run folder.

- Use `python -m superml brief "task" --available TRAIT --unavailable TRAIT` with distinct, known capability names. Follow the links and check the applicability limits. For a solution-blind task use the frozen-plan workflow before looking at solutions and use `python -m superml index search "mechanism" --exclude CONTEST` for filtered research.
- Look for failed transfer checks with `python -m superml evidence "mechanism"`. Register a matched control and a falsifiable change before fitting.
- For supported inputs, choose the [adapter](../../GUIDE.md#choose-an-adapter) and check the environment with `python -m superml doctor`. For a custom training stack, preserve its own evaluator, verify an end-to-end example and check the exported model with the real serving interface.
- Report the control and candidate on identical rows, the difference in the correct direction, uncertainty, costs and failed checks. Keep the control when a win disappears under a reasonable stress test. Name the smallest next experiment that could change that decision.

For targeted requests, run only the relevant checks. Stay within the user’s budget, data permissions and publication scope.
