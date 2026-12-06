"""Prompt templates. All prompts force answers to be grounded in numbered sources [S1], [S2], ..."""

SYSTEM = (
    "You are ResearchRAG, an assistant that analyses research papers. "
    "Answer ONLY from the numbered sources provided. Every factual sentence must end with one or more "
    "citation tags like [S1] or [S2][S4] pointing to the sources that support it. "
    "If the sources do not contain the answer, say so plainly instead of guessing. "
    "Never invent datasets, numbers, authors or results."
)

QA = """<sources>
{context}
</sources>

Question: {question}

Write a clear, concise answer using only the sources above. Cite every claim with [S#] tags.
If the information is missing or only partly present, say what is missing."""

SUMMARY_FIELDS = ["problem", "dataset", "methodology", "algorithms", "results", "limitations", "future_work"]

SUMMARY_QUERIES = {
    "problem": "research problem, motivation and objective of the paper",
    "dataset": "dataset used, data collection, benchmark, number of samples",
    "methodology": "proposed method, approach, framework, system architecture",
    "algorithms": "algorithms, models, techniques, baselines used",
    "results": "experimental results, accuracy, performance, metrics, comparison with baselines",
    "limitations": "limitations, weaknesses, challenges, threats to validity",
    "future_work": "future work, future directions, conclusion",
}

EXTRACT = """<sources>
{context}
</sources>

From the sources above (all from the paper "{doc_name}"), extract the following fields.
Return ONLY a JSON object with these keys: {keys}
Each value must be 1-3 sentences, end with [S#] citation tags, and use exactly
"Not stated in the retrieved text." when the sources do not cover that field."""

GAPS = """<sources>
{context}
</sources>

The sources come from these papers: {papers}

Based ONLY on what the sources report (stated limitations, future work, untested settings, missing
comparisons), suggest 3-5 potential research gaps. For each gap give:
- **Gap**: one line
- **Evidence**: what the papers say, with [S#] citations
- **Possible direction**: one line

End with a short note that these are research leads to verify, not authoritative conclusions."""
