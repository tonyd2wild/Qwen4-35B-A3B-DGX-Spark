#!/usr/bin/env python3
"""Writes ~/tf-speedrun/prompts/suite.json ONCE (refuses to overwrite). 9 types, 2 prompts each (+ needle in perf.py)."""
import json, os, hashlib, sys

OUT = os.path.expanduser("~/tf-speedrun/prompts/suite.json")
if os.path.exists(OUT):
    sys.exit("suite.json exists; the suite is frozen for the day")

# ~2K-token passage for the summarize prompt: a deterministic operations report.
regions = ["Northeast", "Southeast", "Midwest", "Mountain", "Pacific", "Gulf"]
items = ["cold-chain trucks", "warehouse robots", "returns desk", "night shift", "supplier audits",
         "forklift fleet", "customer hotline", "packaging line"]
paras = []
for i in range(26):
    r, it = regions[i % 6], items[i % 8]
    paras.append(
        f"In week {i + 1}, the {r} hub reported that its {it} handled {1200 + 37 * i} orders with an on-time rate of "
        f"{88 + (i * 7) % 11}.{i % 10} percent. Managers noted that {['staffing gaps', 'a software update', 'heavy rain', 'a supplier delay', 'a new training program', 'equipment repairs'][i % 6]} "
        f"was the main factor, and they estimated the cost impact at ${(i + 3) * 1450:,}. The team proposed "
        f"{['adding a second shift', 'renegotiating the carrier contract', 'moving inventory closer to demand', 'automating label printing', 'cross-training pickers', 'scheduling preventive maintenance'][i % 6]} "
        f"and expects results within {2 + i % 5} weeks. A follow-up review is set for the end of the quarter.")
PASSAGE = "\n\n".join(paras)

GPU_ESSAY = ("Write a detailed, multi-section technical essay (at least 1500 words) on the history of the GPU, from "
             "fixed-function graphics pipelines to modern AI accelerators. Use headings.")

TOOLS_WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit"}},
        "required": ["city", "unit"]}}}]
TOOLS_FLIGHTS = [{"type": "function", "function": {
    "name": "search_flights", "description": "Search one-way flights between two airports on a date.",
    "parameters": {"type": "object", "properties": {
        "origin": {"type": "string", "description": "IATA code of the departure airport"},
        "destination": {"type": "string", "description": "IATA code of the arrival airport"},
        "date": {"type": "string", "description": "Departure date, YYYY-MM-DD"},
        "passengers": {"type": "integer", "description": "Number of adult passengers"}},
        "required": ["origin", "destination", "date", "passengers"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

JSON_SCHEMA_1 = {"type": "object", "properties": {
    "name": {"type": "string"}, "email": {"type": "string"}, "company": {"type": "string"},
    "order_id": {"type": "string"}, "quantity": {"type": "integer"}, "total_usd": {"type": "number"},
    "expedited": {"type": "boolean"}}, "required": ["name", "email", "company", "order_id", "quantity", "total_usd", "expedited"],
    "additionalProperties": False}
JSON_SCHEMA_2 = {"type": "object", "properties": {
    "title": {"type": "string"}, "date": {"type": "string"}, "location": {"type": "string"},
    "attendees": {"type": "array", "items": {"type": "string"}}, "budget_usd": {"type": "integer"},
    "action_items": {"type": "array", "items": {"type": "object", "properties": {
        "owner": {"type": "string"}, "task": {"type": "string"}}, "required": ["owner", "task"]}}},
    "required": ["title", "date", "location", "attendees", "budget_usd", "action_items"], "additionalProperties": False}

P = []
def add(id_, type_, content, check, **kw):
    P.append(dict(id=id_, type=type_, messages=[{"role": "user", "content": content}], check=check, **kw))

add("code_py", "CODE",
    "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] integer pairs (in any order, "
    "possibly empty, possibly touching or nested) and returns a new list of merged, non-overlapping intervals sorted by "
    "start. Intervals that touch, such as [1, 3] and [3, 5], must be merged into [1, 5]. Do not modify the input list. "
    "Then write at least five tests as plain functions named test_* that use assert (no pytest imports, no classes), "
    "covering empty input, a single interval, unsorted input, nested intervals and touching intervals. "
    "Reply with exactly one ```python code block containing the function and the tests, and nothing else.",
    {"kind": "python_tests", "func": "merge_intervals"})
add("code_rs", "CODE",
    "Write a Rust function `pub fn is_balanced(s: &str) -> bool` that returns true when every bracket in the string "
    "is properly matched and nested, considering the three bracket kinds (), [] and {}, and ignoring every other "
    "character. An empty string is balanced. Use a Vec<char> as a stack and no external crates. Then add a "
    "#[cfg(test)] mod tests with at least six #[test] functions covering the empty string, simple pairs, nesting, "
    "wrong order such as \"(]\", an unmatched closer and an unmatched opener. Reply with exactly one ```rust code block "
    "containing the function and the tests, and nothing else.",
    {"kind": "rust_shape", "func": "is_balanced"})
add("math_shop", "MATH",
    "Solve this step by step and show your work. A store sells pencils at 3 for $0.75 and notebooks at $2.40 each. "
    "Maria buys 18 pencils and 7 notebooks. She has a coupon for 15% off the notebooks only. After the coupon, an 8% "
    "sales tax is added to her whole purchase. How much does she pay in total, rounded to the nearest cent? "
    "End your answer with a last line of the form FINAL: <amount in dollars, digits only, e.g. 12.34>.",
    {"kind": "final", "answer": ["20.28"]})
add("math_train", "MATH",
    "Solve this step by step and show your work. Train A leaves a station at 9:15 AM traveling at a constant 72 km/h. "
    "Train B leaves the same station 40 minutes later on a parallel track in the same direction at a constant 96 km/h. "
    "At what clock time does Train B catch up with Train A, and how far from the station are they at that moment? "
    "End your answer with a last line of the form FINAL: <HH:MM AM/PM>, <distance in km>.",
    {"kind": "final", "answer": ["11:55", "192"]})
add("prose_gpu", "PROSE", GPU_ESSAY, {"kind": "min_words", "n": 250})
add("prose_um", "PROSE",
    "Write an explanatory essay of four or five paragraphs for a technically curious reader about how unified memory "
    "works on systems where the CPU and GPU share one pool of physical memory. Explain what changes compared with a "
    "discrete GPU that has its own VRAM, why memory bandwidth matters so much for running large language models, what "
    "page caches and memory pressure do on such a machine, and what trade-offs a system designer makes. Use plain "
    "language, concrete examples and no bullet points.", {"kind": "min_words", "n": 250})
add("struct_table", "STRUCTURED",
    "Create a markdown table comparing six programming languages: Python, Rust, Go, JavaScript, Java and C. Use these "
    "columns: Language, Year first released, Typing discipline, Memory management, Typical use, One notable strength. "
    "After the table, add a numbered list of five tips for choosing a language for a new backend service, and finish "
    "with a short two-level outline (using - and indented -) titled 'Decision checklist'.",
    {"kind": "markdown_table", "rows": 6})
add("struct_plan", "STRUCTURED",
    "Produce a project plan for migrating a small company's email and file storage to a new cloud provider over eight "
    "weeks. Format it as: (1) a markdown table with columns Week, Milestone, Owner role, Risk, Mitigation, one row per "
    "week; (2) a numbered list of the ten most important tasks in order; (3) a nested outline of the communication "
    "plan with at least three top-level items, each with two or more sub-items.",
    {"kind": "markdown_table", "rows": 8})
add("narr_lighthouse", "NARRATIVE",
    "Write a story scene of about 400 words: a retired lighthouse keeper and her teenage grandson are stuck in the "
    "lighthouse during a storm when the power fails. Tell it mostly through dialogue between the two of them, with "
    "short action beats in between. Give the grandson a secret he finally admits, and end the scene on a quiet, "
    "hopeful image. Use quotation marks for dialogue.", {"kind": "dialogue"})
add("narr_market", "NARRATIVE",
    "Write a story scene of about 400 words set in a crowded night market in a futuristic city. A street-food vendor "
    "and a courier robot argue about a delivery that went wrong, and a child who saw what happened interrupts them. "
    "Tell the scene mostly through dialogue with vivid sensory details, give each of the three characters a "
    "distinct voice, and end with a small twist. Use quotation marks for dialogue.", {"kind": "dialogue"})
add("json_order", "JSON",
    "Extract the fields from the message below into a JSON object that matches this JSON Schema exactly:\n"
    + json.dumps(JSON_SCHEMA_1) + "\n\nMessage:\n\"Hi, this is Dana Whitfield from Larkspur Analytics. Please "
    "expedite order LA-55821: we need 14 units of the 27-inch monitor arm, and our invoice total came to $1,189.50. "
    "You can reach me at dana.whitfield@larkspur.io if anything changes. Thanks!\"\n\nReply with only the JSON "
    "object, no code fence and no other text.",
    {"kind": "json", "schema": JSON_SCHEMA_1, "expect": {"name": "Dana Whitfield", "email": "dana.whitfield@larkspur.io",
     "company": "Larkspur Analytics", "order_id": "LA-55821", "quantity": 14, "total_usd": 1189.5, "expedited": True}},
    response_format={"type": "json_schema", "json_schema": {"name": "order", "schema": JSON_SCHEMA_1, "strict": True}})
add("json_meeting", "JSON",
    "Extract the fields from the meeting note below into a JSON object that matches this JSON Schema exactly:\n"
    + json.dumps(JSON_SCHEMA_2) + "\n\nMeeting note:\n\"Kickoff for Project Halyard, held on 2026-03-17 in the "
    "Denver office (room 4B). Present: Priya Nair, Tom Becker, Luis Ortega and Mei Chen. The approved budget is $85,000. "
    "Actions: Priya will draft the vendor shortlist; Tom will set up the test environment; Mei will schedule the "
    "customer interviews.\"\n\nReply with only the JSON object, no code fence and no other text.",
    {"kind": "json", "schema": JSON_SCHEMA_2, "expect": {"date": "2026-03-17", "budget_usd": 85000}},
    response_format={"type": "json_schema", "json_schema": {"name": "meeting", "schema": JSON_SCHEMA_2, "strict": True}})
add("chat_short", "CHAT",
    "In one to three sentences: why does a cup of coffee cool faster when you blow on it?", {"kind": "short", "max_sentences": 4})
add("chat_summary", "CHAT",
    "Summarize the operations report below in five bullet points for a busy executive, then give one sentence on the "
    "biggest risk.\n\n" + PASSAGE, {"kind": "min_words", "n": 60})
add("tool_weather", "TOOL", "What's the weather like in Atlanta right now? Use fahrenheit.",
    {"kind": "tool", "name": "get_weather", "args": {"city": "Atlanta", "unit": "f"}}, tools=TOOLS_WEATHER, tool_choice="auto")
add("tool_flights", "TOOL",
    "Find me one-way flights from Boston Logan to San Francisco on 2026-02-14 for 2 adults.",
    {"kind": "tool", "name": "search_flights", "args": {"origin": "BOS", "destination": "SFO", "date": "2026-02-14", "passengers": 2}},
    tools=TOOLS_FLIGHTS, tool_choice="auto")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
blob = json.dumps({"version": "2026-12-04", "prompts": P}, indent=1)
open(OUT, "w").write(blob)
open(OUT + ".sha256", "w").write(hashlib.sha256(blob.encode()).hexdigest() + "\n")
print(len(P), "prompts ->", OUT, hashlib.sha256(blob.encode()).hexdigest()[:16])
