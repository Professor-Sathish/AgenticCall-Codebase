# Split manifest

The evaluation protocol (main paper Table 1) uses five splits:

| split | human calls | AI-agent calls | relation |
|---|---:|---:|---|
| `train` | 480 | 480 | independent |
| `validation` | 120 | 120 | independent |
| `clean_test` | 120 | 120 | independent |
| `rtc_test` | 120 | 120 | RTC-degraded copy of `clean_test` |
| `unseen_agent_test` | 100 | 100 | independent; unseen voice, avatar and LLM persona |

All splits are participant-, agent-persona- and generator-disjoint.

`split_manifest_template.csv` gives the manifest columns:

| column | meaning |
|---|---|
| `call_id` | unique identifier of the call |
| `split` | one of the split names above |
| `label` | 1 = AI agent, 0 = human |
| `participant_id` | identifier of the human participant |
| `agent_persona_id` | identifier of the agent persona (empty for human calls) |
| `voice_generator` / `avatar_generator` / `llm_persona` | agent generator stack (empty for human calls) |
| `conversation_id` | identifier of the underlying conversation |
| `source_file` | path of the call in the DeepSpeak-Agentic release |

Place the completed manifest at `data/splits/split_manifest.csv` and run

```bash
python scripts/leakage_audit.py data/splits/split_manifest.csv
```

The RTC conditions applied to `rtc_test` are listed in `configs/rtc_degradations.yaml`.
