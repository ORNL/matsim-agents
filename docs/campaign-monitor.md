# Reporting to a campaign monitor

A launcher can ask a run to report what it is doing to an external monitor by setting
`MATSIM_MONITOR_URL` to the monitor's base URL. Unset or empty: nothing is sent, no thread is
started and nothing changes.

| Variable | Meaning |
|---|---|
| `MATSIM_MONITOR_URL` | Base URL; events are posted to `<url>/api/events`. |
| `MATSIM_MONITOR_CAMPAIGN` | Campaign name the events are filed under (default `default`). |
| `MATSIM_MONITOR_STAGE` | Stage id of the launcher, copied into every event. |
| `MATSIM_MONITOR_TOKEN` | Sent as `X-Campaign-Token` when the monitor requires one. |

Events are queued and posted from one daemon thread in requests of at most 1 MiB, each with a 5 s
timeout. An unreachable monitor is logged once and its events are dropped; it never fails a run, and
the only wait is the flush at exit, bounded at 5 s in total. A request the monitor refuses (4xx) is
dropped so that later events still go out. A forked child process reports through its own thread.

## What is reported

| Event | Sent by | Data |
|---|---|---|
| `run.state` | every write of `run-record.json` | `run_id`, `run_kind`, `state`, number of blockers, whether a failure reason is set |
| `agent.step.start`, `agent.step.end` | each node of the objective graph (`matsim-agents objective`) | `agent`, `step`, `status`, `error` |
| `agent.reasoning` | each LLM reply inside the objective graph | first 2000 characters of the reply, token counts, seconds |
| `workflow.phase.start`, `workflow.phase.end` | active-learning iterations: `sampling`, `acquisition`, `dft`, `append_dataset`, `retrain` | `phase`, `iteration`, `status` |

Each event is one JSON object: `campaign`, `ts` (epoch seconds), `source`, `kind`, `job`
(`SLURM_JOB_ID` or `local`), `stage` and `data`. A request body is a JSON list of events.

Objectives, inputs, energies and other scientific values are not sent. LLM reply text is; leave the
variable unset where that text must not leave the node.

## Reporting from other code

```python
from matsim_agents.core import monitor

with monitor.phase("relaxation", structure_count=12):
    ...
```

`monitor.emit(kind, **data)` sends a single event. Both do nothing when no monitor is configured.
