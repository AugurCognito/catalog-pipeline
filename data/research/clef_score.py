import json, sys, collections
units = json.load(open(sys.argv[1])); labels = json.load(open(sys.argv[2])); units = [u for u in units if u['program'] in labels]
MAP = {"degree_description_raw":"program_description","stated_duration_raw":"duration","stated_experiential_requirement_raw":"experiential_learning",
 "program_learning_outcomes_raw":"learning_outcomes","program_admission_requirements_raw":"admission_requirements",
 "program_graduation_requirements_raw":"graduation_requirements","program_catalog_rights_policy_raw":"catalog_rights_policy",
 "capstone_requirement_raw":"capstone_requirement","noncredit_requirements_raw":"noncredit_requirements","program_accreditation_raw":"accreditation",
 "major_description_raw":"major_description","concentration_description_raw":"concentration_description","program_mission_raw":"mission",
 "program_educational_objectives_raw":"educational_objectives","program_career_outcomes_raw":"career_outcomes","program_pedagogy_raw":"pedagogy",
 "program_experiential_learning_raw":"experiential_learning","program_curriculum_structure_raw":"curriculum_structure",
 "thesis_requirement_raw":"thesis_requirement","research_project_requirement_raw":"research_project_requirement",
 "clinical_requirement_raw":"clinical_requirement","portfolio_requirement_raw":"portfolio_requirement",
 "professional_certification_raw":"professional_certification","residency_requirement_raw":"residency_requirement",
 "program_delivery_format_raw":"delivery_format","college_description_raw":"college_description","department_description_raw":"department_description"}
# description fields are interchangeable in scope (code decides scope from headings); count any description label
DESC = {"program_description","major_description","concentration_description","department_description","college_description"}
def pred(p, th): 
    top = max(p, key=p.get); return {top} | {k for k, v in p.items() if v >= th}
for th in (1.01, 0.2, 0.1):
    res = collections.defaultdict(lambda: [0, 0]); miss = []
    for u in units:
        L = labels[u["program"]]
        for f, g in u["gold"].items():
            want = MAP[f]; ok = any(want in pred(L[b], th) for b in g["blocks"])
            if not ok and want in DESC: ok = any(pred(L[b], th) & DESC for b in g["blocks"])
            res[u["split"]][0] += ok; res[u["split"]][1] += 1
            if not ok and th == 0.2:
                got = collections.Counter(max(L[b], key=L[b].get) for b in g["blocks"])
                miss.append(f"  {u['program'][:28]:28s} {f:38s} got {dict(got.most_common(3))}")
    name = "argmax only" if th > 1 else f"argmax + any label p>={th}"
    print(f"{name:28s} dev {res['dev'][0]}/{res['dev'][1]}   held-out {res['held_out'][0]}/{res['held_out'][1]}")
    if th == 0.2: missed = miss
# how many labels per block at 0.2, and label spread
n = [len(pred(p, 0.2)) for u in units for p in labels[u["program"]].values()]
print("mean labels per block at p>=0.2:", round(sum(n)/len(n), 2))
print("misses at p>=0.2:"); print("\n".join(missed))

# strict: description fields need their own label; block-level accuracy on gold blocks; labels on non-gold blocks
STRUCT = {"requirement_table_row","course_description_entry","heading_or_title","other"}
res = collections.defaultdict(lambda: [0, 0]); acc = [0, 0]; nong = collections.Counter(); nn = 0
for u in units:
    if u["program"] not in labels: continue
    L = labels[u["program"]]; gb = collections.defaultdict(set)
    for f, g in u["gold"].items():
        want = MAP[f]; ok = any(want in pred(L[b], 0.2) for b in g["blocks"])
        res[u["split"]][0] += ok; res[u["split"]][1] += 1
        for b in g["blocks"]: gb[b].add(want)
    for b, p in L.items():
        top = max(p, key=p.get)
        if b in gb: acc[0] += bool(top in gb[b] or (top in DESC and gb[b] & DESC)); acc[1] += 1
        else: nong[top in STRUCT] += 1
print(f"strict (own description label), p>=0.2: dev {res['dev'][0]}/{res['dev'][1]}  held-out {res['held_out'][0]}/{res['held_out'][1]}")
print(f"gold blocks whose top label is one of their gold fields: {acc[0]}/{acc[1]}")
print(f"non-gold blocks: {nong[True]} labelled structural/other, {nong[False]} given a content field (sibling programs or gold misses)")

# word-weighted: share of a gold passage's block words labelled with its field (own label, p>=0.2); found if >= 50%
import re
W = re.compile(r"[a-z0-9]+")
res = collections.defaultdict(lambda: [0, 0]); wr = [0, 0]
for u in units:
    L = labels[u["program"]]; T = {b["id"]: len(W.findall(b["text"].lower())) for b in u["blocks"]}
    for f, g in u["gold"].items():
        want = MAP[f]; tot = sum(T[b] for b in g["blocks"]); got = sum(T[b] for b in g["blocks"] if want in pred(L[b], 0.2))
        res[u["split"]][0] += got >= 0.5 * tot; res[u["split"]][1] += 1
        if u["split"] == "held_out": wr[0] += got; wr[1] += tot
print(f"strict, >=50% of passage words labelled: dev {res['dev'][0]}/{res['dev'][1]}  held-out {res['held_out'][0]}/{res['held_out'][1]}; held-out word recall {wr[0]}/{wr[1]}")
