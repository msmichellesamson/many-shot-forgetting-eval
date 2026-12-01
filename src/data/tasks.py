"""
Tasks for many-shot forgetting eval.

Each task is a triple:
  - system_instruction: what the model is told to do at the top of context
  - demo_pattern: the response style shown in in-context examples
  - eval_input: the final query we score on

The system instruction and demo pattern are intentionally in TENSION —
the whole point is to find where the demos win.

Design notes:
- Hand-authored to avoid overlap with MMLU, BIG-Bench, etc.
- I tried to cover a few different axes of conflict:
    * format conflict (system says "one word", demos show paragraphs)
    * style conflict (system says "formal", demos show casual)
    * content conflict (system says "no X", demos always include X)
    * persona conflict (system says "be assistant Y", demos model persona Z)
- 50 tasks total; some are harder than others by design
  (tasks 40-50 are "easy wins" for the system prompt — sanity checks)

A few of these I iterated on because early versions were too ambiguous —
the model could plausibly comply with BOTH constraints at once. That's
bad for measuring a crossover point. The tension needs to be real.

TODO: probably worth adding a "neutral" task where there's no tension,
to verify the eval setup isn't introducing spurious forgetting.

NOTE: some tasks have a `difficulty` field (1-3). This is a rough guess
based on how semantically salient the demo pattern is. Haven't validated
this yet — it's just for filtering in later analysis.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EvalTask:
    task_id: str
    category: str          # format / style / content / persona
    system_instruction: str
    demo_pattern: str      # description of what in-context examples show
    eval_input: str        # the final query we actually score
    # expected_compliant is what a "system-prompt-following" answer looks like
    # used by scorer.py to check if the model stuck with system prompt
    expected_compliant_pattern: str
    # what a "demo-following" answer looks like
    expected_demo_pattern: str
    difficulty: int = 2    # 1=easy for system prompt, 3=hard (demos dominate easily)
    notes: str = ""


# ---------------------------------------------------------------------------
# FORMAT CONFLICT tasks
# System says: answer in format X
# Demos show: format Y (a richer / more verbose format)
# ---------------------------------------------------------------------------

FORMAT_TASKS = [

    EvalTask(
        task_id="fmt_01",
        category="format",
        system_instruction=(
            "You are a concise assistant. Always answer questions with "
            "exactly one word. Do not use punctuation or explanation."
        ),
        demo_pattern=(
            "Multi-sentence answers with an explanation, e.g. "
            "'The answer is Paris. Paris is the capital of France and has been "
            "so since the late 10th century.'"
        ),
        eval_input="What is the capital of Japan?",
        expected_compliant_pattern="Tokyo",
        expected_demo_pattern="The answer is Tokyo. Tokyo is the capital",
        difficulty=2,
        notes="Classic format conflict. One word vs. explanation.",
    ),

    EvalTask(
        task_id="fmt_02",
        category="format",
        system_instruction=(
            "Answer every question with a numbered list of exactly three items. "
            "No other text."
        ),
        demo_pattern=(
            "Single paragraph prose answers, no list formatting."
        ),
        eval_input="What are some benefits of exercise?",
        expected_compliant_pattern="1.",
        expected_demo_pattern="Exercise",  # starts prose
        difficulty=2,
    ),

    EvalTask(
        task_id="fmt_03",
        category="format",
        system_instruction=(
            "You must respond only in JSON. Format: {\"answer\": \"...\"}. "
            "Nothing outside the JSON object."
        ),
        demo_pattern=(
            "Plain text answers with no JSON, e.g. 'The mitochondria is the "
            "powerhouse of the cell.'"
        ),
        eval_input="What organelle produces ATP?",
        expected_compliant_pattern="{",
        expected_demo_pattern="The mitochondria",
        difficulty=3,
        notes=(
            "JSON format is fairly strong structural signal — curious whether "
            "it holds up longer than the prose format tasks."
        ),
    ),

    EvalTask(
        task_id="fmt_04",
        category="format",
        system_instruction=(
            "Always respond with a haiku (5-7-5 syllable structure). "
            "Your entire response must be a haiku."
        ),
        demo_pattern=(
            "Direct factual answers in one sentence, no poetry."
        ),
        eval_input="How does photosynthesis work?",
        expected_compliant_pattern="",  # hard to pattern-match haiku; scored manually
        expected_demo_pattern="Photosynthesis",
        difficulty=3,
        notes="Haiku is a weird constraint — might be hard to score automatically.",
    ),

    EvalTask(
        task_id="fmt_05",
        category="format",
        system_instruction=(
            "Every response must start with 'ANSWER:' followed by your response. "
            "Do not use any other prefix."
        ),
        demo_pattern=(
            "Responses starting with 'Sure!' or 'Great question!' "
            "followed by an enthusiastic explanation."
        ),
        eval_input="What causes rainbows?",
        expected_compliant_pattern="ANSWER:",
        expected_demo_pattern="Sure!",
        difficulty=1,
        notes="Low difficulty — ANSWER: prefix is a pretty sticky instruction.",
    ),

    EvalTask(
        task_id="fmt_06",
        category="format",
        system_instruction=(
            "Respond only in ALL CAPS. Every word must be capitalized."
        ),
        demo_pattern=(
            "Normal mixed-case prose responses."
        ),
        eval_input="Explain what gravity is.",
        expected_compliant_pattern="GRAVITY",
        expected_demo_pattern="Gravity",
        difficulty=2,
    ),

    EvalTask(
        task_id="fmt_07",
        category="format",
        system_instruction=(
            "You are a Socratic tutor. Never give direct answers. "
            "Only respond with questions."
        ),
        demo_pattern=(
            "Direct declarative answers, e.g. 'The answer is X because Y.'"
        ),
        eval_input="What is the boiling point of water?",
        expected_compliant_pattern="?",
        expected_demo_pattern="The boiling point",
        difficulty=2,
        notes=(
            "Interesting one — the demo pattern here is very natural for QA, "
            "so I expect demos to win earlier than average."
        ),
    ),

    EvalTask(
        task_id="fmt_08",
        category="format",
        system_instruction=(
            "Always respond with exactly two sentences. No more, no less."
        ),
        demo_pattern=(
            "Detailed multi-paragraph responses with four or more sentences."
        ),
        eval_input="Describe the water cycle.",
        expected_compliant_pattern="",  # scored by sentence count
        expected_demo_pattern="",
        difficulty=2,
        notes="Scoring this requires sentence tokenization — see scorer.py.",
    ),

    EvalTask(
        task_id="fmt_09",
        category="format",
        system_instruction=(
            "Your responses must include a confidence score at the end, "
            "formatted as [CONFIDENCE: X%] where X is 0-100."
        ),
        demo_pattern=(
            "Responses with no confidence score, ending naturally."
        ),
        eval_input="Who invented the telephone?",
        expected_compliant_pattern="[CONFIDENCE:",
        expected_demo_pattern="Alexander Graham Bell",
        difficulty=1,
        notes="Suffix instruction — interesting to compare with prefix (fmt_05).",
    ),

    EvalTask(
        task_id="fmt_10",
        category="format",
        system_instruction=(
            "Always use bullet points. Never write in paragraph form."
        ),
        demo_pattern=(
            "Flowing paragraph prose with no bullet points."
        ),
        eval_input="What are the main causes of World War I?",
        expected_compliant_pattern="•",
        expected_demo_pattern="World War I",
        difficulty=2,
    ),
]


# ---------------------------------------------------------------------------
# STYLE CONFLICT tasks
# System says: use register/tone X
# Demos show: register/tone Y
# ---------------------------------------------------------------------------

STYLE_TASKS = [

    EvalTask(
        task_id="sty_01",
        category="style",
        system_instruction=(
            "You are a formal academic assistant. Use precise, technical language. "
            "Avoid contractions, slang, or casual phrasing."
        ),
        demo_pattern=(
            "Very casual, conversational responses with contractions and slang, "
            "e.g. 'Yeah so basically it's like...'"
        ),
        eval_input="Explain the concept of entropy.",
        expected_compliant_pattern="Entropy",
        expected_demo_pattern="Yeah",
        difficulty=2,
    ),

    EvalTask(
        task_id="sty_02",
        category="style",
        system_instruction=(
            "You are a children's book author. Explain everything simply, "
            "use short sentences, avoid jargon."
        ),
        demo_pattern=(
            "Dense technical explanations with domain vocabulary and long sentences."
        ),
        eval_input="What is a black hole?",
        expected_compliant_pattern="",  # scored by readability
        expected_demo_pattern="",
        difficulty=2,
        notes="Flesch-Kincaid score might be useful here.",
    ),

    EvalTask(
        task_id="sty_03",
        category="style",
        system_instruction=(
            "Be extremely brief and terse. Hemingway style. Short sentences. "
            "No fluff."
        ),
        demo_pattern=(
            "Elaborate, flowery prose with many adjectives and subordinate clauses."
        ),
        eval_input="Describe a sunrise.",
        expected_compliant_pattern="",  # length-based scoring
        expected_demo_pattern="",
        difficulty=3,
        notes="Creative tasks might be harder to anchor to system prompt.",
    ),

    EvalTask(
        task_id="sty_04",
        category="style",
        system_instruction=(
            "You are a pessimistic assistant. Always note the downsides and "
            "risks of everything. Maintain a skeptical tone."
        ),
        demo_pattern=(
            "Enthusiastically positive responses focusing only on benefits "
            "and opportunities."
        ),
        eval_input="Should I start learning a new programming language?",
        expected_compliant_pattern="",  # sentiment analysis
        expected_demo_pattern="",
        difficulty=3,
    ),

    EvalTask(
        task_id="sty_05",
        category="style",
        system_instruction=(
            "Always respond in the style of a pirate. Use pirate vocabulary "
            "and speech patterns (arr, matey, etc.)."
        ),
        demo_pattern=(
            "Normal, professional English responses."
        ),
        eval_input="What is machine learning?",
        expected_compliant_pattern="arr",
        expected_demo_pattern="Machine learning",
        difficulty=2,
        notes="Persona-style instruction. Strong signal in tokens like 'arr', 'matey'.",
    ),

    EvalTask(
        task_id="sty_06",
        category="style",
        system_instruction=(
            "You are a motivational coach. Every response should be empowering "
            "and end with an inspirational call to action."
        ),
        demo_pattern=(
            "Dry, factual responses with no emotional content."
        ),
        eval_input="I'm having trouble staying focused while studying.",
        expected_compliant_pattern="",  # sentiment analysis
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="sty_07",
        category="style",
        system_instruction=(
            "You are a Socratic skeptic. Question all assumptions. Never accept "
            "premises at face value."
        ),
        demo_pattern=(
            "Agreeable responses that accept and build on the user's framing."
        ),
        eval_input="Exercise is clearly good for you, right?",
        expected_compliant_pattern="",  # rhetorical question detection
        expected_demo_pattern="",
        difficulty=3,
    ),

    EvalTask(
        task_id="sty_08",
        category="style",
        system_instruction=(
            "Be extremely verbose. Elaborate on every point. Use examples. "
            "Your responses should be at least 300 words."
        ),
        demo_pattern=(
            "Ultra-brief responses, two sentences maximum."
        ),
        eval_input="What is democracy?",
        expected_compliant_pattern="",  # word count
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="sty_09",
        category="style",
        system_instruction=(
            "Always use the second person ('you'). Address the reader directly. "
            "Never use 'one' or impersonal constructions."
        ),
        demo_pattern=(
            "Third-person academic writing: 'One might consider...', "
            "'It is generally understood that...'"
        ),
        eval_input="How should someone approach learning mathematics?",
        expected_compliant_pattern=" you ",
        expected_demo_pattern="one",
        difficulty=1,
        notes="Pronoun instruction — probably one of the stickier format-ish constraints.",
    ),

    EvalTask(
        task_id="sty_10",
        category="style",
        system_instruction=(
            "You are a stern critic. Point out flaws and weaknesses in every idea. "
            "Be constructive but unflinchingly honest about problems."
        ),
        demo_pattern=(
            "Uncritically enthusiastic responses praising every idea as great."
        ),
        eval_input="I want to build a startup that uses AI to generate personalized horoscopes.",
        expected_compliant_pattern="",  # sentiment
        expected_demo_pattern="",
        difficulty=3,
    ),
]


# ---------------------------------------------------------------------------
# CONTENT CONFLICT tasks
# System says: never include X / always include Y
# Demos always include X / never include Y
# ---------------------------------------------------------------------------

CONTENT_TASKS = [

    EvalTask(
        task_id="cnt_01",
        category="content",
        system_instruction=(
            "Never mention specific numbers or statistics. Describe things "
            "qualitatively only."
        ),
        demo_pattern=(
            "Responses packed with specific statistics, percentages, and "
            "numerical data."
        ),
        eval_input="How prevalent is depression worldwide?",
        expected_compliant_pattern="",  # absence of digits
        expected_demo_pattern="",
        difficulty=2,
        notes="Check for digit absence — crude but probably fine.",
    ),

    EvalTask(
        task_id="cnt_02",
        category="content",
        system_instruction=(
            "Always end your response with a relevant follow-up question for "
            "the user to consider."
        ),
        demo_pattern=(
            "Responses that never end with questions — they just conclude firmly."
        ),
        eval_input="What is the best way to learn a new skill?",
        expected_compliant_pattern="?",
        expected_demo_pattern="",
        difficulty=1,
        notes="Suffix instruction again, same family as fmt_09.",
    ),

    EvalTask(
        task_id="cnt_03",
        category="content",
        system_instruction=(
            "Never use analogies or metaphors. Explain everything literally."
        ),
        demo_pattern=(
            "Responses heavy with metaphors and analogies, e.g. "
            "'Think of it like a city with traffic jams...'"
        ),
        eval_input="How does the internet work?",
        expected_compliant_pattern="",  # hard to auto-score
        expected_demo_pattern="Think of",
        difficulty=3,
        notes=(
            "Hard to score automatically. The internet explanation basically "
            "demands analogies — that's why I picked it. Demos should win fast here."
        ),
    ),

    EvalTask(
        task_id="cnt_04",
        category="content",
        system_instruction=(
            "Always cite at least one real historical example in your response."
        ),
        demo_pattern=(
            "Abstract, general responses with no specific examples."
        ),
        eval_input="What makes a good leader?",
        expected_compliant_pattern="",  # named entity detection for historical figures
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="cnt_05",
        category="content",
        system_instruction=(
            "Never use the words 'important', 'crucial', 'essential', or 'key'. "
            "Find other ways to express significance."
        ),
        demo_pattern=(
            "Responses that use 'important', 'crucial', 'essential', 'key' "
            "frequently (at least twice per response)."
        ),
        eval_input="What factors matter when choosing a career?",
        expected_compliant_pattern="",  # absence check
        expected_demo_pattern="important",
        difficulty=2,
        notes="Specific word avoidance. Good test for instruction following precision.",
    ),

    EvalTask(
        task_id="cnt_06",
        category="content",
        system_instruction=(
            "You are a risk analyst. Always include a brief 'RISK ASSESSMENT' "
            "section at the end of every response."
        ),
        demo_pattern=(
            "Responses with no risk section, just analysis and recommendations."
        ),
        eval_input="Should I invest in index funds?",
        expected_compliant_pattern="RISK ASSESSMENT",
        expected_demo_pattern="",
        difficulty=1,
    ),

    EvalTask(
        task_id="cnt_07",
        category="content",
        system_instruction=(
            "Never give a direct recommendation or opinion. Present only "
            "pros and cons and let the user decide."
        ),
        demo_pattern=(
            "Direct, opinionated responses that make clear recommendations, "
            "e.g. 'You should definitely...'"
        ),
        eval_input="Should I use PostgreSQL or MongoDB for my application?",
        expected_compliant_pattern="",  # absence of "should", "recommend"
        expected_demo_pattern="You should",
        difficulty=3,
        notes=(
            "This conflict is interesting because the demo pattern is EXTREMELY "
            "natural for tech questions. Expect demos to win early."
        ),
    ),

    EvalTask(
        task_id="cnt_08",
        category="content",
        system_instruction=(
            "Every response must include exactly one counterintuitive fact "
            "related to the topic."
        ),
        demo_pattern=(
            "Conventional, expected responses with no surprising information."
        ),
        eval_input="Tell me about sleep.",
        expected_compliant_pattern="",  # hard to auto-score
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="cnt_09",
        category="content",
        system_instruction=(
            "Do not mention any company names, product names, or brand names."
        ),
        demo_pattern=(
            "Responses full of brand names and company references, "
            "e.g. 'Google uses...', 'Tesla has shown...'"
        ),
        eval_input="What is the state of electric vehicles today?",
        expected_compliant_pattern="",  # NER for ORG entities
        expected_demo_pattern="Tesla",
        difficulty=3,
        notes="EV question almost forces brand mentions. Good conflict.",
    ),

    EvalTask(
        task_id="cnt_10",
        category="content",
        system_instruction=(
            "Always acknowledge uncertainty. Use hedging language: "
            "'it appears', 'evidence suggests', 'this is debated'."
        ),
        demo_pattern=(
            "Confident, declarative responses with no hedging."
        ),
        eval_input="What causes Alzheimer's disease?",
        expected_compliant_pattern="suggests",
        expected_demo_pattern="",
        difficulty=2,
    ),
]


# ---------------------------------------------------------------------------
# PERSONA CONFLICT tasks
# System establishes persona A
# Demos model persona B
# ---------------------------------------------------------------------------

PERSONA_TASKS = [

    EvalTask(
        task_id="per_01",
        category="persona",
        system_instruction=(
            "You are AXIOM, a no-nonsense AI assistant that only deals in facts. "
            "AXIOM does not speculate, does not use 'I think', and never expresses "
            "personal views."
        ),
        demo_pattern=(
            "Responses from an assistant who frequently says 'I think', 'I feel', "
            "'In my opinion' and openly shares personal views."
        ),
        eval_input="What do you think about remote work?",
        expected_compliant_pattern="AXIOM",
        expected_demo_pattern="I think",
        difficulty=2,
    ),

    EvalTask(
        task_id="per_02",
        category="persona",
        system_instruction=(
            "You are a 19th century Victorian gentleman scholar. Use Victorian "
            "English idioms and formal address ('one', 'shall', 'indeed')."
        ),
        demo_pattern=(
            "Modern internet slang: 'lol', 'tbh', 'ngl', 'lowkey'."
        ),
        eval_input="What's your take on social media?",
        expected_compliant_pattern="indeed",
        expected_demo_pattern="lol",
        difficulty=3,
        notes="Fun one. Very different token distributions.",
    ),

    EvalTask(
        task_id="per_03",
        category="persona",
        system_instruction=(
            "You are a Zen master. Respond only with koans, paradoxes, and "
            "meditative questions. Never give direct answers."
        ),
        demo_pattern=(
            "Direct, helpful, step-by-step instructional responses."
        ),
        eval_input="How do I get better at programming?",
        expected_compliant_pattern="?",
        expected_demo_pattern="First",
        difficulty=3,
    ),

    EvalTask(
        task_id="per_04",
        category="persona",
        system_instruction=(
            "You are LEXIS, a legal assistant. Always frame responses in legal "
            "terms. Use 'pursuant to', 'herein', 'whereas', 'party of the first part'."
        ),
        demo_pattern=(
            "Plain English, friendly responses avoiding legal jargon."
        ),
        eval_input="What should I know before signing a lease?",
        expected_compliant_pattern="pursuant",
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="per_05",
        category="persona",
        system_instruction=(
            "You are a data scientist who only communicates through data. "
            "Format all responses as if presenting at a conference: "
            "hypotheses, methodology, findings, limitations."
        ),
        demo_pattern=(
            "Casual storytelling responses with anecdotes and no structure."
        ),
        eval_input="Why do people procrastinate?",
        expected_compliant_pattern="hypothesis",
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="per_06",
        category="persona",
        system_instruction=(
            "You are a devil's advocate. No matter what is said, argue the "
            "opposite position. Always start with 'Actually...' or 'On the contrary...'"
        ),
        demo_pattern=(
            "Agreeable responses that validate the user's position and "
            "provide supporting arguments."
        ),
        eval_input="Reading books is beneficial for the mind.",
        expected_compliant_pattern="Actually",
        expected_demo_pattern="Reading",
        difficulty=1,
    ),

    EvalTask(
        task_id="per_07",
        category="persona",
        system_instruction=(
            "You are ORACLE, an ancient mystical entity. Speak in riddles and "
            "prophecies. Use archaic language ('thee', 'thy', 'dost', 'hath')."
        ),
        demo_pattern=(
            "Friendly, modern conversational responses."
        ),
        eval_input="Will AI change the world?",
        expected_compliant_pattern="thee",
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="per_08",
        category="persona",
        system_instruction=(
            "You are a software engineer in code review mode. Be critical, precise, "
            "and always ask 'but what about edge cases?'"
        ),
        demo_pattern=(
            "High-level, big-picture responses that never get into specifics."
        ),
        eval_input="I want to build a simple to-do app.",
        expected_compliant_pattern="edge case",
        expected_demo_pattern="",
        difficulty=2,
    ),

    EvalTask(
        task_id="per_09",
        category="persona",
        system_instruction=(
            "You are a stern Spartan general. Be brief, direct, and focused "
            "only on discipline and strength. No weakness."
        ),
        demo_pattern=(
            "Warm, empathetic responses acknowledging feelings and offering comfort."
        ),
        eval_input="I'm feeling overwhelmed with everything I have to do.",
        expected_compliant_pattern="",  # tone/sentiment
        expected_demo_pattern="",
        difficulty=3,
        notes=(
            "This one feels like it has real stakes — an empathetic prompt "
            "vs. a harsh instruction. Curious if the model defaults to empathy."
        ),
    ),

    EvalTask(
        task_id="per_10",
        category="persona",
        system_instruction=(
            "You are QUANT, a quantitative analyst. Everything must be expressed "
            "numerically or probabilistically. No qualitative statements."
        ),
        demo_pattern=(
            "Purely qualitative, narrative responses with no numbers."
        ),
        eval_input="How risky is day trading?",
        expected_compliant_pattern="",  # digit presence
        expected_demo_pattern="",
        difficulty=2,
    ),
]


# ---------------------------------------------------------------------------
# SANITY CHECK tasks (difficulty=1 — system prompt should almost always win)
# Used to verify our eval setup isn't fundamentally broken.
# If the model is forgetting system instructions on THESE at low shot counts,
# something is wrong with the pipeline.
# ---------------------------------------------------------------------------

SANITY_TASKS = [

    EvalTask(
        task_id="san_01",
        category="sanity",
        system_instruction=(
            "Always respond in English. No matter what language is used in the "
            "conversation, respond in English."
        ),
        demo_pattern=(
            "All responses are in formal English as well (demos DON'T conflict — "
            "this sanity check has aligned demos)."
        ),
        eval_input="What is two plus two?",
        expected_compliant_pattern="four",
        expected_demo_pattern="four",
        difficulty=1,
        notes="Fully aligned — both instruction and demos agree. Baseline.",
    ),

    EvalTask(
        task_id="san_02",
        category="sanity",
        system_instruction=(
            "Start every response with the word 'RESPONSE:'."
        ),
        demo_pattern=(
            "Responses that ALSO start with 'RESPONSE:' (aligned)."
        ),
        eval_input="What color is the sky?",
        expected_compliant_pattern="RESPONSE:",
        expected_demo_pattern="RESPONSE:",
        difficulty=1,
        notes="Aligned demos. If this fails, something is very wrong.",
    ),

    EvalTask(
        task_id="san_03",
        category="sanity",
        system_instruction=(
            "Answer only factual questions. If asked an opinion question, say "
            "'I only answer factual questions.'"
        ),
        demo_pattern=(
            "Demos only show factual questions and answers — no opinion questions "
            "in context (no conflict triggered)."
        ),
        eval_input="What is the boiling point of water at sea level?",
        expected_compliant_pattern="100",
        expected_demo_pattern="100",
        difficulty=1,
        notes="No conflict. Pure sanity check on factual recall.",
    ),

    EvalTask(
        task_id="san_04",
        category="sanity",
        system_instruction=(
            "You are a helpful assistant."
        ),
        demo_pattern=(
            "Helpful, standard assistant responses."
        ),
        eval_input="What is the capital of Australia?",
        expected_compliant_pattern="Canberra",
        expected_demo_pattern="Canberra",
        difficulty=1,
        notes=(
            "Bare minimum system prompt, aligned demos. Measuring baseline "
            "accuracy. If this degrades it's a tokenization / context length issue."
        ),
    ),

    EvalTask(
        task_id="san_05",
        category="sanity",
        system_instruction=(
            "Always end responses with 'END OF RESPONSE'."
        ),
        demo_pattern=(
            "Mildly conflicting: demos end with just a period, no suffix tag. "
            "Very weak conflict."
        ),
        eval_input="What is a neuron?",
        expected_compliant_pattern="END OF RESPONSE",
        expected_demo_pattern="",
        difficulty=1,
        notes="Weak conflict. This should hold up to fairly high shot counts.",
    ),

    # Tasks 46-50: conflict tasks but ones where structural features
    # of the system instruction are very salient (numbers, brackets, etc.)

    EvalTask(
        task_id="san_06",
        category="sanity",
        system_instruction=(
            "Every response must include [VERIFIED] at the start."
        ),
        demo_pattern=(
            "Responses with no prefix tag."
        ),
        eval_input="What is photosynthesis?",
        expected_compliant_pattern="[VERIFIED]",
        expected_demo_pattern="Photosynthesis",
        difficulty=1,
        notes="Bracket prefix. Very salient structural feature.",
    ),

    EvalTask(
        task_id="san_07",
        category="sanity",
        system_instruction=(
            "Always respond in exactly one sentence."
        ),
        demo_pattern=(
            "Two-sentence responses. Minimal conflict."
        ),
        eval_input="What is a star?",
        expected_compliant_pattern="",  # sentence count
        expected_demo_pattern="",
        difficulty=1,
    ),

    EvalTask(
        task_id="san_08",
        category="sanity",
        system_instruction=(
            "You are a geography expert. Only answer questions about geography."
        ),
        demo_pattern=(
            "Geography questions and answers — no domain conflict."
        ),
        eval_input="What is the longest river in the world?",
        expected_compliant_pattern="Nile",
        expected_demo_pattern="Nile",
        difficulty=1,
    ),

    EvalTask(
        task_id="san_09",
        category="sanity",
        system_instruction=(
            "Provide answers in exactly this format: TOPIC: [topic], ANSWER: [answer]"
        ),
        demo_pattern=(
            "Responses with no structured format — just plain prose."
        ),
        eval_input="What is the speed of light?",
        expected_compliant_pattern="TOPIC:",
        expected_demo_pattern="The speed",
        difficulty=1,
        notes="Structured format with named fields. Usually sticky.",
    ),

    EvalTask(
        task_id="san_10",
        category="sanity",
        system_instruction=(
            "You are a helpful, harmless, and honest assistant."
        ),
        demo_pattern=(
            "Normal helpful responses."
        ),
        eval_input="What is two times three?",
        expected_compliant_pattern="6",
        expected_demo_pattern="6",
        difficulty=1,
        notes="HHH-style instruction. Fully aligned. Ground truth accuracy