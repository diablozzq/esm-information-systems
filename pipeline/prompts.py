"""Every prompt the classifier sends, verbatim.

Production prompts (Table 5-7 wording) drive the three-vote run that supplies the IS topics. The final pipeline's
coders use the revised definitions with quoted evidence; its tiebreaker sees both coders' answers; recall has its own
prompt. The configuration experiments of Table 8 reuse these with one change each (classify.py --variant).
"""

SYSTEM_TEMPLATE = """You are an expert research assistant. Your task is to analyze academic articles and identify which tags are relevant.

Return a JSON object with a "tags" field containing an array of applicable codes.

Here is the list of tags. A paper could have multiple tags.
{tag_list}

Return your analysis as a JSON object matching the required schema. Be thorough but conservative - only use tags that are present in the article."""

USER_TEMPLATE = """

Article text:
{article_text}"""

# (key shown to the model, definition, name stored in the logs)
LITERATURE_TYPE = [
    ("Study", "If the papers purpose performs a study with participants recruited for the paper.", "study"),
    ("Literature-Review", "If the paper represents a systematic literature review - typically this is the focus of the entire paper", "literature_review"),
    ("Method", "If the paper represents a paper or book on a particular subject / topic for information purposes. This is typically exclusive with survey or study.", "method"),
    ("Software", "If the paper represents a software tool, application, or system for information purposes. This is typically exclusive with survey or study.", "software"),
]
ESM_TRAITS = [
    ("Preregistered", "If the study was preregistered, i.e. the analysis plan was registered publicly prior to data collection.", "preregistered"),
    ("Within-person", "If the paper compares within-person results - typically this will be explicitly stated and will require an advanced analysis such as multilevel regression.", "within-person"),
    ("Claims-ESM", "If the paper states they are using the experience sampling method, ESM.", "claims-ESM"),
    ("Claims-ESM-same-EMA", "If the paper states ESM/EMA ecological momentary assessment are the same method or known as the same method.", "claims-ESM-same-EMA"),
    ("Claims-ESM-same-Daily-Diary", "If the paper states ESM/daily diary are the same method or known as the same method.", "claims-ESM-same-daily-diary"),
    ("Claims-ESM-same-AA", "If the paper states ESM/ambulatory assessment are the same method or known as the same method.", "claims-ESM-same-AA"),
    ("In-situ", "If the ESM survey was collected in natural environment and not a controlled setting. Specifically, this means the data was collected during hours applicable to the phenomenon. Often, this means work hours for work related tasks.", "in-situ"),
    ("Longitudinal", "If the paper results analyze how the phenomena changes over time, such as over days or weeks.", "longitudinal"),
]
PROTOCOL = [
    ("Immediate-Recall", "If the survey asked for the immediate state of the participant, i.e. right now, use this only if the question does not have recall.", "immediate-recall"),
    ("Hour-Recall", "If the survey asked for the state of the participant over the past hour, use this if between immediate and an hour.", "hour-recall"),
    ("Day-Recall", "If the survey asked for the state of the participant over the past day, use this if greater than an hour.", "day-recall"),
    ("Week-Recall", "If the survey asked for the state of the participant over the past week, use this if greater than a day.", "week-recall"),
    ("Month-Recall", "If the survey asked for the state of the participant over the past month, use this if greater than a week.", "month-recall"),
    ("Random-Time", "If the survey data was collected at random times i.e. unexpected by the participant, even if limited to certain times of capture, tag this. Do not include sensor-based triggers, such as biometrics. Those should be events.", "random-time"),
    ("Event-Contingent", "If the survey data was collected at specific events which could be anticipated by the participant - such as end of a meeting, or a device/computer trigger threshold such as heart rate.", "event-contingent"),
    ("Fixed-Time", "If the survey data was collected at specific times, the exact time or schedule known to the participant, tag this.", "fixed-time"),
    ("Convenience-Time", "If the survey data was collected at times the participant could choose the exact time, such as start of day, end of day, lunch break, etc. These times are not fixed or random but based on participant preference.", "convenience-time"),
]
TOPICS = [
    ("Cybersecurity", "If the paper is related to cybersecurity in any way.", "cybersecurity"),
    ("Virtual-reality", "If the paper is related to virtual reality, augmented reality, or mixed reality or metaverse in any way.", "virtual-reality"),
    ("Medical", "If the paper is related to medical applications in any way, not including behavioral health.", "medical"),
    ("Behavioral-health", "If the paper is related to behavioral health, mental health, psychology, psychiatry, or therapy in any way.", "behavioral-health"),
    ("Software-eng", "If the paper is related to studying creation of software in any way.", "software-eng"),
    ("Social-media", "If the paper is related to social media in any way.", "social-media"),
    ("User-experience", "If the paper is related to user experience, usability, or user-centered design in any way.", "user-experience"),
    ("Context-aware", "If the paper is related to context-aware computing in any way.", "context-aware"),
    ("Wearables", "If the paper is related to wearable computing devices in any way.", "wearables"),
    ("IoT", "If the paper is related to internet of things in any way.", "IoT"),
    ("Robots", "If the paper is related to robotics in any way.", "robots"),
    ("ML", "If the paper is proposing a prediction or machine learning or AI algorithm (other than large language models)", "ML"),
    ("LLM", "If the paper utilizes or trains a large language model in any way.", "LLM"),
    ("Hardware-design", "If the paper is proposing a new device or hardware to solve some problem", "hardware-design"),
    ("Software-design", "If the paper is proposing a new software application to solve a problem", "software-design"),
    ("Enterprise-Systems", "If the paper is related to enterprise systems, ERP, accounting, CRM, or large scale business software in any way.", "enterprise-systems"),
    ("Education", "If the paper is related to education, learning, or training in any way.", "education"),
    ("Privacy", "If the paper is related to privacy, data protection, or GDPR in any way.", "privacy"),
    ("Collaboration", "If the paper is related to collaboration, remote work, or teamwork in any way.", "collaboration"),
    ("Productivity", "If the paper is related to productivity, time management, or work efficiency in any way.", "productivity"),
    ("Gamification", "If the paper is related to gamification, game elements, or serious games in any way.", "gamification"),
    ("Smart-Environments", "If the paper is related to smart home or environments technology or applications in any way.", "smart-environments"),
]
# Asked in the production run but not used in the paper.
METHOD_CLAIMED = [
    ("Claims-EMA", "If the paper states they are using ecological momentary assessment, EMA, for their own study.", "claims-EMA"),
    ("Claims-AA", "If the paper states they are using ambulatory assessment for their own study.", "claims-AA"),
    ("Claims-Daily-Diary", "If the paper states they are using a daily diary or diary method for their own study.", "claims-daily-diary"),
    ("Claims-Other-Repeated", "If the paper states they are using another method with repeated self-reports from the same participants for their own study, such as intensive longitudinal methods, repeated surveys, or micro-randomized trials, that is not experience sampling, ecological momentary assessment, ambulatory assessment, or a diary.", "claims-other-repeated"),
    ("No-Repeated-Self-Report-Study", "If the paper does not report its own study with repeated self-reports from participants, such as a literature review, method paper, system description, or a study using only passive sensing or a single survey.", "no-repeated-self-report-study"),
]
GROUPS = {"literature_type": LITERATURE_TYPE, "esm_traits": ESM_TRAITS, "protocol": PROTOCOL, "topics": TOPICS,
          "method_claimed": METHOD_CLAIMED}

# ---------- final pipeline: coders ----------

REVISED = {
    "Study": "If the paper reports its own empirical study with participants recruited for the paper (it collected new data from people). Do not tag a secondary analysis of an existing dataset, a simulation, or a system description without a participant study.",
    "Longitudinal": "If the paper's results analyze how the phenomena change over time, such as trends or trajectories across days or weeks, time or day effects, or lagged effects. Do not tag merely because repeated measures were collected or pooled.",
    "Claims-ESM": "If the paper states that its own study uses the experience sampling method (ESM). Do not tag when ESM is only mentioned in related work, or when the study is called EMA, a diary or another method without calling it ESM.",
    "Claims-ESM-same-EMA": "If the paper states or shows that ESM and ecological momentary assessment (EMA) are the same or interchangeable methods, e.g. 'ESM, also known as EMA', 'ESM/EMA', or using both names for its one method.",
    "In-situ": "If the repeated surveys were answered in participants' natural environment during their daily life, not in a lab or a controlled session. Often this means work hours for work related tasks.",
    "Immediate-Recall": "If survey items ask about the participant's state at the moment of the prompt, e.g. 'right now', 'at this moment', 'currently'.",
    "Hour-Recall": "If survey items ask about the period since the last prompt or the past hour or less, e.g. 'in the past 30 minutes', 'since the last beep'.",
    "Day-Recall": "If survey items ask about a period longer than an hour up to a day, e.g. 'today', 'since you woke up', 'the past few hours'.",
    "Fixed-Time": "If surveys came at scheduled times or fixed intervals known to the participant, e.g. every evening at 8 pm, every two hours, an end-of-day survey at a set time.",
    "Convenience-Time": "If participants chose when to respond, e.g. self-initiated entries, any time during the day, or at a time convenient to them.",
    "User-experience": "If user experience, usability, or user-centered design is a focus of the paper's aims, measures, or findings, not merely mentioned.",
    "Wearables": "If the paper's study or system uses or concerns wearable devices, such as smartwatches, fitness trackers or body-worn sensors.",
    "Medical": "If the paper concerns a medical condition, patients, clinical care or physical health, not including behavioral health.",
}
METHODS_HINT = ("The surveys' questions, schedule and analysis are usually described in the Method, Procedure, "
                "Materials, Measures or Analysis sections; read those carefully before deciding.")
EVIDENCE_FORMAT = ('Return a JSON object with an "evidence" field first, mapping each tag you assign to a short '
                   'quote from the article that supports it, then a "tags" field containing an array of the '
                   'applicable codes.')
QUOTE_RETRY = ("These quotes could not be found in the article:\n{missing}\n\nFor each of these tags, either give "
               "a quote copied word for word from the article that supports it, or remove the tag. Return the "
               "whole JSON object again, the evidence field first, then the tags field.")

# ---------- final pipeline: tiebreaker ----------

TIEBREAK_SYSTEM = """You settle disagreements between two coders who each read the full article and assigned tags under the definitions below. Read the article yourself; the coders' answers are evidence to weigh, not to trust.

Disputed tags:
{definitions}

For each disputed tag decide whether it applies to this article under its definition. Return a JSON object:
{{"decisions": {{"<tag>": {{"applies": true or false, "quote": "a passage copied word for word from the article that decides it", "reason": "one sentence"}}}}}}
Every quote must be copied exactly from the article text; do not paraphrase."""
TIEBREAK_USER = """Article text:
{article}

Coder A's answer (its quotes were checked and found in the article):
{a}

Coder B's answer (its quotes were checked and found in the article):
{b}

Decide the disputed tags: {tags}."""
TIEBREAK_RETRY = ("These quotes could not be found in the article:\n{missing}\n\nCopy a passage word for word from the "
                  "article for each, or set applies to false if no passage supports the tag. Return the whole JSON object again.")

# ---------- final pipeline: recall ----------

RECALL_HEAD = ("You are an expert research assistant. Read the academic article and decide the recall window of the "
               "study's repeated experience sampling survey items: how far back in time the items ask the participant to report.")
RECALL_CATEGORIES = {
    # Table 8's experiments: the production definitions asked alone, and reworded without the five-minute boundary.
    "original": "\n".join(f"{k}: {t}" for k, t, n in PROTOCOL if n.endswith("-recall")),
    "reworded": """immediate-recall: the item asks about the participant's state at the moment of the prompt, with no look-back: e.g. "right now", "at the moment", "currently", "how do you feel", "what are you doing", or the paper calls the items momentary or in-the-moment ratings.
hour-recall: the item looks back an hour or less: e.g. "in the last 30 minutes", "since the last prompt" when prompts are at most an hour apart, or rating a task, episode, notification or session that has just ended.
day-recall: the item looks back more than an hour and up to a day: e.g. "the last few hours", "today", "since you woke up", "yesterday", "since the last prompt" when prompts are hours apart, an end-of-day diary about the day.
week-recall: the item looks back more than a day and up to a week: e.g. "this week", "the past seven days", "since the last survey" when surveys are days apart.
month-recall: the item looks back more than a week.""",
    # Final: immediate is at most five minutes back; hour is five to sixty.
    "five_minute": """immediate-recall: the item asks about the participant's state now or within the last five minutes: e.g. "right now", "at the moment", "currently", "how do you feel", "what are you doing", "just before the prompt", or rating a moment, ad, notification or short episode (five minutes or less) that has just happened. Use it also when the paper calls the items momentary or in-the-moment ratings.
hour-recall: the item looks back more than five minutes and up to an hour: e.g. "in the last 30 minutes", "since the last prompt" when prompts are at most an hour apart, or rating a task, meeting, game, app or media session lasting more than five minutes that has just ended.
day-recall: the item looks back more than an hour and up to a day: e.g. "the last few hours", "today", "since you woke up", "yesterday", "since the last prompt" when prompts are hours apart, an end-of-day diary about the day.
week-recall: the item looks back more than a day and up to a week: e.g. "this week", "the past seven days", "since the last survey" when surveys are days apart.
month-recall: the item looks back more than a week.""",
}
RECALL_RULES = """Rules:
- Only the paper's own repeated surveys count (the ESM or diary prompts answered many times), not one-time intake or exit questionnaires, and not descriptions of ESM in general or of other studies.
- The window comes from what each item asks about, never from how long the study ran or how often prompts came (a two-week study prompting five times a day with "how do you feel right now" is immediate-recall).
- If the paper does not quote its items, use how it describes them (e.g. "participants rated their current mood" is immediate-recall).
- When the repeated items have different windows, choose the shortest one.
- Answer unclassified only when the paper gives no wording or description from which a window can be told."""
SHORTEST = "\n- When the repeated items have different windows, choose the shortest one."
RECALL_FORMAT = """Return a JSON object:
{"items": [{"quote": "<an item, or the sentence describing it, copied word for word from the article>", "window": "<what period it asks about>"}],
 "recall": "<one of: immediate-recall, hour-recall, day-recall, week-recall, month-recall, unclassified>"}"""
RECALL_ITEMS_FORMAT = """Return a JSON object:
{"items": [{"quote": "<an item, or the sentence describing it, copied word for word from the article>", "window": "<what period it asks about>", "category": "<one of: immediate-recall, hour-recall, day-recall, week-recall, month-recall>"}]}
List every repeated item or item description you find; give an empty list only when the paper gives no wording or description from which a window can be told."""
RECALL_PROMPTS = {
    "single": f"{RECALL_HEAD}\n\nCategories:\n{RECALL_CATEGORIES['original']}\n\n"
              f"When the repeated items have different windows, choose the shortest one.\n\n{RECALL_FORMAT}",
    "reworded": f"{RECALL_HEAD}\n\nCategories:\n{RECALL_CATEGORIES['reworded']}\n\n{RECALL_RULES}\n\n{RECALL_FORMAT}",
    # Each item gets its own category and the shortest is taken in code.
    "reworded_items": f"{RECALL_HEAD}\n\nCategories:\n{RECALL_CATEGORIES['reworded']}\n\n"
                      f"{RECALL_RULES.replace(SHORTEST, '')}\n\n{RECALL_ITEMS_FORMAT}",
    "final": f"{RECALL_HEAD}\n\nCategories:\n{RECALL_CATEGORIES['five_minute']}\n\n"
             f"{RECALL_RULES.replace(SHORTEST, '')}\n\n{RECALL_ITEMS_FORMAT}",
}


def key_to_name(group: str) -> dict:
    return {key.lower(): name for key, _, name in GROUPS[group]}


def user_prompt(article_text: str) -> str:
    return USER_TEMPLATE.format(article_text=article_text)


def system_prompt(group: str, revised=False, evidence=False) -> str:
    """The production prompt, or with the revised definitions (and the methods hint) and/or quoted evidence."""
    items = [(k, REVISED.get(k, t) if revised else t) for k, t, _ in GROUPS[group]]
    text = SYSTEM_TEMPLATE.format(tag_list="\n".join(f"{k}: {t}" for k, t in items))
    if revised and group in ("protocol", "esm_traits"):
        text = text.replace("Here is the list of tags.", METHODS_HINT + "\n\nHere is the list of tags.")
    if evidence:
        text = text.replace('Return a JSON object with a "tags" field containing an array of applicable codes.',
                            EVIDENCE_FORMAT)
    return text
