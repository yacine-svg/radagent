---
title: RadAgent
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Agentic decision support for chest X-rays (MSc prototype)
---

# RadAgent

MSc prototype (Thème 3): agentic **decision support** for chest X-rays, not a diagnostic tool.
DenseNet-121 fine-tuned on Indiana chest X-rays + clinical text + 3 MCP servers (vision, patient, knowledge),
log-odds fusion, a critic that can abstain, and a grounded report.

Code: https://github.com/yacine-svg/radagent · Secret to set in this Space: `GROQ_API_KEY` (optional: the
report falls back to a template without it).
