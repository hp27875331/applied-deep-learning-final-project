# Poster / Presentation

Final deck: `multi_agent_rag_security_presentation_v3.pptx`, with a PDF export
(`multi_agent_rag_security_presentation_v3.pdf`) for submission.

The 16 slides tell one story for a 10-minute talk. They open with a question
(does a team of agents act as a barrier to poisoned evidence, or a carrier?),
then cover background, the research gap, three research questions, the system,
the attacks and defenses, the two frozen experiments, four findings, a cached
live demo, limitations and future work, and takeaways with references. Every
slide has an English speaker-note script.

Figures come from `results/day5/figures/`. The first-experiment funnel is a
native chart built from `results/day3/attack_funnel.csv`. The demo slide shows
the cached page (`python3 -m http.server 8501 -d demo`), which makes no API calls.

`multi_agent_rag_security_presentation_v2.pptx` is the earlier 12-slide draft.
