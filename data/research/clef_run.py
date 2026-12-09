"""Label every block with Clef; cache responses; usage logged. args: units.json model out_dir"""
import json, sys, os, subprocess, hashlib
from concurrent.futures import ThreadPoolExecutor
units, model, out = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
LABELS = {
 "program_description": "overview prose describing what a specific degree, option, minor or certificate is, who it serves, what it covers",
 "college_description": "overview of a college or school as a whole",
 "department_description": "overview of a department as a whole, or of all programs a department offers",
 "major_description": "text stated to apply to a major as a whole (all its options)",
 "concentration_description": "text about one concentration, option or track",
 "mission": "a stated mission",
 "educational_objectives": "stated objectives or goals of a program",
 "learning_outcomes": "what graduates will be able to do or demonstrate",
 "career_outcomes": "careers, occupations or employers students are prepared for",
 "pedagogy": "how the program is taught (hands-on, studio, cohort, lessons, labs)",
 "experiential_learning": "internships, co-ops, practicums, study abroad, research or production opportunities, required or optional",
 "curriculum_structure": "prose on how the curriculum is organised: total hours and parts, core then electives, fields of study, phases or years",
 "admission_requirements": "requirements to be admitted to or enter the program",
 "graduation_requirements": "program rules to graduate: minimum GPA or grades, credit totals as rules, final reviews",
 "noncredit_requirements": "required items with no credit: exams, candidacy, language reading knowledge, zero-credit courses",
 "thesis_requirement": "thesis or dissertation requirements and thesis vs non-thesis alternatives",
 "research_project_requirement": "a required research, field or applied project other than a thesis",
 "clinical_requirement": "required clinical practice, clinical residency or clinical hours",
 "portfolio_requirement": "a required portfolio, recital, exhibition, presentation of work",
 "capstone_requirement": "a required capstone, senior project or culminating experience",
 "professional_certification": "preparation for or eligibility for a certification or licensure",
 "accreditation": "statement that programs are accredited or approved by a body or state board",
 "residency_requirement": "hours that must be taken at this institution or in residence, including transfer student rules",
 "delivery_format": "online, on-campus, hybrid, evening, accelerated or distance format",
 "catalog_rights_policy": "which catalog edition governs students",
 "duration": "a stated length of the program (four-year, two-year, within six years)",
 "requirement_table_row": "a curriculum table, plan-of-study row, course list line, total hours line or footnote marker row",
 "course_description_entry": "a course catalog entry: code, title, credits, prerequisites, description",
 "heading_or_title": "a heading or title only",
 "other": "none of the above",
}
DEFS = "\n".join(f"- {k}: {v}" for k, v in LABELS.items())
CHUNK = 40
def call(job):
    key, body = job
    path = os.path.join(out, key + ".json")
    if os.path.exists(path): return json.load(open(path))
    bp = os.path.join(out, key + ".req.json"); json.dump(body, open(bp, "w"), ensure_ascii=False)
    r = subprocess.run(["cf", "ai", "run", f"@cf/cloudflare/{model}", "--profile", "strolls", "--body", "@" + bp],
                       capture_output=True, text=True, timeout=300)
    if r.returncode: raise RuntimeError(f"{key}: {r.stderr[:500]} {r.stdout[:500]}")
    d = json.loads(r.stdout); json.dump(d, open(path, "w")); return d
jobs = []
for u in units:
    bl = u["blocks"]
    for c in range(0, len(bl), CHUNK):
        part = bl[c:c + CHUNK]
        state = (f"Text blocks from a university catalog, near the program: {u['program']}.\n"
                 f"Label each block by what it states (whatever program or unit it is about). Kinds:\n{DEFS}\n\nBlocks:\n" +
                 "\n".join(f"[{i+1}] (p.{b['page']}) {b['text']}" for i, b in enumerate(part)))
        qs = {f"b{i+1}": {"type": "choice", "instructions": f"What kind of catalog text is block [{i+1}]?",
                          "criteria": {k: None for k in LABELS}} for i in range(len(part))}
        key = hashlib.sha1((model + u["program"] + str(c)).encode()).hexdigest()[:12]
        jobs.append((u["program"], [b["id"] for b in part], key, {"model": model, "state": state, "questions": qs}))
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(call, [(k, b) for _, _, k, b in jobs]))
labels, tok = {}, 0
for (prog, ids, _, _), d in zip(jobs, res):
    tok += d["usage"]["input_tokens"]
    for i, bid in enumerate(ids):
        labels.setdefault(prog, {})[bid] = d["answers"][f"b{i+1}"]["probabilities"]
json.dump(labels, open(os.path.join(out, "labels.json"), "w"))
print(f"{model}: {len(jobs)} calls, {tok} input tokens")
