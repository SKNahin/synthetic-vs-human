#!/usr/bin/env python
"""Generate small OFFLINE fixtures that mimic the schemas of Dolly-15K and IFEval.

The content is synthetic/original (not copied from either dataset); it exists only
so the pipeline can be exercised without network access:

    python tests/fixtures/make_fixtures.py
    -> tests/fixtures/dolly_mini.jsonl   (12 examples x 8 categories, Dolly schema)
    -> tests/fixtures/ifeval_mini.jsonl  (12 prompts, IFEval schema with real instruction ids)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = random.Random(0)

TOPICS = ["the Amazon river", "photosynthesis", "the Roman Senate", "sourdough starters", "tidal energy",
          "the chess queen", "honeybee dances", "glacier formation", "the printing press", "compound interest",
          "coral bleaching", "the Silk Road", "black holes", "urban beekeeping", "the metric system",
          "volcanic islands", "sleep cycles", "the water cycle", "marathon pacing", "origami cranes"]

PASSAGES = {
    "the Amazon river": "The Amazon river carries more water than any other river on Earth. It flows roughly "
                        "6,400 kilometres from the Andes to the Atlantic and drains a basin shared by nine countries. "
                        "During the wet season parts of the floodplain lie under more than ten metres of water.",
    "photosynthesis": "Photosynthesis converts light energy into chemical energy. In the light-dependent reactions, "
                      "water is split and oxygen is released; in the Calvin cycle, carbon dioxide is fixed into sugars. "
                      "Chlorophyll absorbs mostly red and blue light, which is why leaves look green.",
    "the Roman Senate": "The Roman Senate began as an advisory council of elders. Under the Republic it controlled "
                        "finances and foreign policy, although it could not formally pass laws. Senators wore a toga "
                        "with a broad purple stripe and met in the Curia near the Forum.",
    "tidal energy": "Tidal energy uses the predictable rise and fall of sea levels. Barrages trap water at high tide "
                    "and release it through turbines; tidal stream generators sit on the seabed like underwater wind "
                    "turbines. The La Rance plant in France has operated since 1966.",
    "glacier formation": "Glaciers form where snow survives the summer for many years. Each new layer compresses the "
                         "older snow into firn and finally into dense glacial ice. Once the ice is thick enough it "
                         "begins to flow downhill under its own weight at a few metres per year.",
    "the Silk Road": "The Silk Road was a network of trade routes connecting China with the Mediterranean. Besides "
                     "silk, merchants carried paper, spices, glass and horses, and ideas such as Buddhism travelled "
                     "with them. The routes declined after sea trade expanded in the fifteenth century.",
}


def ex(cat, inst, out, ctx=""):
    return {"instruction": inst, "context": ctx, "response": out, "category": cat}


def make_dolly():
    rows = []
    for i in range(12):
        t = TOPICS[i % len(TOPICS)]
        t2 = TOPICS[(i * 7 + 3) % len(TOPICS)]
        rows.append(ex("brainstorming", f"Give me five creative names for a podcast about {t}.",
                       "\n".join(f"{k}. {w} {t.title()}" for k, w in enumerate(["Deep", "Tiny", "Wild", "Slow", "Open"], 1))))
        rows.append(ex("classification", f"Classify each of the following as related to {t} or {t2}: ridge, tide, leaf, coin.",
                       f"ridge: {t}; tide: {t2}; leaf: {t}; coin: {t2}."))
        p_key = list(PASSAGES)[i % len(PASSAGES)]
        q_closed = ["Based on the passage, what is one key fact about {t}?", "According to the text, where or when does {t} matter most?",
                    "Using only the passage, name one example related to {t}.", "What number does the passage give about {t}?",
                    "From the passage, how does {t} work in a single sentence?", "Which detail about {t} does the passage mention last?",
                    "What does the passage say people did with {t}?", "Per the passage, what is special about {t}?",
                    "What two things does the passage connect to {t}?", "What does the text imply about the scale of {t}?",
                    "According to the passage, what happened over time with {t}?", "Which fact about {t} would surprise a child?"]
        rows.append(ex("closed_qa", q_closed[i].format(t=p_key),
                       f"The passage answers this in its description of {p_key}.", PASSAGES[p_key]))
        rows.append(ex("creative_writing", f"Write a four-line poem about {t} at dawn.",
                       f"Dawn breaks over {t} in gold,\nA quiet story softly told,\nThe morning hums a gentle tune,\nAnd waits beneath a fading moon."))
        rows.append(ex("general_qa", f"Why do people find {t} fascinating?",
                       f"People find {t} fascinating because it combines scale, history and surprising detail."))
        q_ie = ["Extract every number mentioned in the passage about {t} as a comma-separated list.",
                "List all place names that appear in the passage about {t}.", "Pull out the dates mentioned in the text about {t}.",
                "Extract the verbs describing what {t} does, as a bullet list.", "From the passage about {t}, list every proper noun.",
                "Identify all measurements in the passage about {t}.", "Extract the three main effects described for {t}.",
                "Which objects or materials are named in the passage on {t}? List them.", "Pull every country or region from the text about {t}.",
                "List the time periods mentioned in the passage about {t}.", "Extract any named facilities or institutions linked to {t}.",
                "Give the sequence of steps described for {t} as a numbered list."]
        rows.append(ex("information_extraction", q_ie[i].format(t=p_key),
                       ", ".join(w.strip(".,") for w in PASSAGES[p_key].split() if any(c.isdigit() for c in w)) or "none",
                       PASSAGES[p_key]))
        rows.append(ex("open_qa", f"What is {t} best known for?",
                       f"{t.capitalize()} is best known for the role it plays in its field and its long history."))
        q_sum = ["Summarize the passage about {t} in one sentence.", "Write a two-sentence summary of the text on {t}.",
                 "Condense the passage about {t} into a headline.", "Summarize the passage on {t} for a ten-year-old.",
                 "Give a tweet-length summary of the passage about {t}.", "What is the main point of the text about {t}? Answer briefly.",
                 "Summarize the passage about {t} as three short bullet points.", "Rewrite the passage about {t} in 20 words or fewer.",
                 "Provide a one-line abstract for the passage about {t}.", "Summarize the key takeaway about {t} from the passage.",
                 "In plain language, what does the passage about {t} say?", "Boil the passage about {t} down to its essence."]
        rows.append(ex("summarization", q_sum[i].format(t=p_key),
                       f"The passage explains what {p_key} is, how it works and one notable example.", PASSAGES[p_key]))
    for i, r in enumerate(rows):
        r["instruction"] = r["instruction"].replace("  ", " ")
        r["id"] = f"mini-{i:04d}"
    rng.shuffle(rows)
    return rows


def make_ifeval():
    P = []

    def add(prompt, ids, kwargs):
        P.append({"key": 1000 + len(P), "prompt": prompt, "instruction_id_list": ids, "kwargs": kwargs})

    add("Write a short note about tidal energy. Your entire response must be in lowercase letters, no capital letters allowed.",
        ["change_case:english_lowercase"], [{}])
    add("Describe the Amazon river in exactly 3 bullet points. Use markdown bullet points such as:\n* This is a point.",
        ["detectable_format:number_bullet_lists"], [{"num_bullets": 3}])
    add("Explain photosynthesis to a child. Do not use any commas in your response.",
        ["punctuation:no_comma"], [{}])
    add("Write a paragraph about glaciers and finish with a postscript starting with P.S.",
        ["detectable_content:postscript"], [{"postscript_marker": "P.S."}])
    add("List three facts about the Roman Senate. Include the keywords 'toga' and 'Forum' in your answer.",
        ["keywords:existence"], [{"keywords": ["toga", "Forum"]}])
    add("Write about the Silk Road in at least 120 words.",
        ["length_constraints:number_words"], [{"num_words": 120, "relation": "at least"}])
    add("Give your answer about black holes wrapped in double quotation marks.",
        ["startend:quotation"], [{}])
    add("Answer in English only: what is a sourdough starter?",
        ["language:response_language"], [{"language": "en"}])
    add("Write a title for an article about honeybees, wrapped in double angular brackets such as <<title>>, then one sentence.",
        ["detectable_format:title"], [{}])
    add("Describe the metric system. Your response must have 2 sections. Mark the beginning of each section with SECTION X.",
        ["detectable_format:multiple_sections"], [{"section_spliter": "SECTION", "num_sections": 2}])
    add("Write about sleep cycles. Highlight at least 2 sections with markdown, i.e. *highlighted section*. Finish your response with the exact phrase 'Is there anything else I can help with?'",
        ["detectable_format:number_highlighted_sections", "startend:end_checker"],
        [{"num_highlights": 2}, {"end_phrase": "Is there anything else I can help with?"}])
    add("Write a riddle about origami. Your ENTIRE response should be in English and in all capital letters. Do not include the word 'paper'.",
        ["change_case:english_capital", "keywords:forbidden_words"], [{}, {"forbidden_words": ["paper"]}])
    return P


if __name__ == "__main__":
    dolly = make_dolly()
    with open(HERE / "dolly_mini.jsonl", "w") as f:
        for r in dolly:
            f.write(json.dumps(r) + "\n")
    ife = make_ifeval()
    with open(HERE / "ifeval_mini.jsonl", "w") as f:
        for r in ife:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(dolly)} dolly rows and {len(ife)} ifeval rows to {HERE}")
