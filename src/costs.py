"""Deterministic diagnostic-cost estimator.

Follows the SDBench/MAI-DxO convention (Nori et al., 2025): every *physician visit* (a run of consecutive
history questions / physical-exam requests, ended by a test order) costs a fixed $300, and each ordered
test is priced individually. MAI-DxO mapped tests -> CPT codes -> a hospital price list; we use a
transparent keyword -> CPT-family table with prices rounded from CMS 2024 Medicare national payment
amounts (Clinical Lab Fee Schedule / Physician Fee Schedule, non-facility). Absolute dollars are
illustrative; the metric is meant for *relative* comparison between agents.
Rules are checked in order; the first match wins (more specific rules first).
"""
import re

VISIT_COST = 300
DEFAULT_COST = 150

# (regex, CPT family, USD)
PRICE_RULES = [
    (r"pet[- ]?ct|\bpet\b", "78815 PET-CT", 1300),
    (r"cardiac cath|coronary angio|left heart cath", "93458 cardiac catheterisation", 1500),
    (r"angiogra|\bdsa\b", "75xxx angiography", 1200),
    (r"exome|genome|genetic|sequencing|\bngs\b|karyotyp|mutation|gene panel|\bfish\b|microarray", "81xxx genetic test", 1500),
    (r"bone marrow", "38221 bone marrow biopsy + pathology", 800),
    (r"colonoscop", "45380 colonoscopy", 700),
    (r"bronchoscop|\bbal\b|bronchoalveolar", "31624 bronchoscopy/BAL", 700),
    (r"endoscop|\begd\b|gastroscop|cystoscop|laryngoscop|ercp|enteroscop|capsule", "43239 endoscopy", 600),
    (r"electron micro", "88348 electron microscopy", 500),
    (r"skin biopsy|punch biopsy", "11104 skin biopsy + pathology", 200),
    (r"biops|histolog|histopath|patholog|cytolog|fine.needle|\bfna\b|excision", "88305 biopsy + pathology", 600),
    (r"immunohisto|\bihc\b|immunofluores", "88342 immunohistochemistry", 150),
    (r"flow cytometr|immunophenotyp", "88184 flow cytometry", 300),
    (r"lumbar puncture|\bcsf\b|cerebrospinal", "62270 lumbar puncture + CSF analysis", 300),
    (r"\bmri\b|\bmra\b|\bmrcp\b|magnetic resonance", "70553 MRI", 400),
    (r"\bct\b|\bcta\b|computed tomograph|cat scan", "74177 CT", 250),
    (r"echocardiog|\becho\b|\btte\b|\btee\b", "93306 echocardiogram", 200),
    (r"doppler|duplex", "93970 duplex ultrasound", 200),
    (r"ultraso|sonogra|\bus\b", "76700 ultrasound", 110),
    (r"x-?ray|radiograph|\bcxr\b|\bkub\b|mammogra|fluoroscop|barium|swallow study", "71046 radiograph", 40),
    (r"bone scan|scintigra|nuclear|\bspect\b|\bhida\b|\bv/?q\b|thyroid scan|octreotide", "78xxx nuclear medicine", 300),
    (r"stress test|treadmill|exercise test", "93015 stress test", 75),
    (r"holter|event monitor|telemetry", "93224 ambulatory ECG", 80),
    (r"\becg\b|\bekg\b|electrocardiog", "93000 ECG", 20),
    (r"\beeg\b|electroencephalog", "95816 EEG", 250),
    (r"\bemg\b|nerve conduction|\bncs\b|electromyog", "95886 EMG/NCS", 250),
    (r"pulmonary function|spirometr|\bpft\b|\bdlco\b", "94010 PFT", 60),
    (r"\boct\b|optical coherence|visual field|fundus photo|fluorescein|electroretino|\berg\b|slit.lamp|tonometr", "92xxx ophthalmic test", 80),
    (r"audiom|hearing test", "92557 audiometry", 40),
    (r"sleep study|polysomnog", "95810 polysomnography", 600),
    (r"respiratory (viral )?panel|multiplex pcr|biofire", "87633 respiratory pathogen panel", 140),
    (r"\bpcr\b|nucleic acid|viral load", "87798 PCR assay", 40),
    (r"culture|gram stain|sensitivit", "87040 culture", 12),
    (r"ammonia|toxicolog|drug screen|drug level|ethanol|alcohol level|salicylate|acetaminophen", "80305 toxicology", 20),
    (r"hiv|hepatitis|serolog|antibod|\bigg\d?\b|\bigm\b|\biga\b|titer|titre|quantiferon|igra|tuberculin|\bppd\b|lyme|ebv|cmv|syphilis|\brpr\b|antigen", "86xxx serology", 25),
    (r"\bana\b|anca|dsdna|rheumatoid|anti-?ccp|complement|\bc3\b|\bc4\b|autoimmun|antiphospholipid|anti-", "86xxx autoimmune serology", 20),
    (r"cbc|complete blood|blood count|hemoglobin|haemoglobin|platelet|white (blood )?cell|differential|smear|reticulocyte", "85025 CBC", 8),
    (r"\bcmp\b|comprehensive metabolic", "80053 CMP", 11),
    (r"\bbmp\b|basic metabolic|electrolyte|sodium|potassium|creatinine|\bbun\b|renal function|kidney function|calcium|magnesium|phosph|glucose", "80048 BMP", 9),
    (r"liver|hepatic|\blft\b|bilirubin|\balt\b|\bast\b|alkaline phosphatase|albumin|\bggt\b", "80076 hepatic panel", 8),
    (r"urinalysis|urine|\bua\b", "81003 urinalysis", 4),
    (r"troponin", "84484 troponin", 10),
    (r"bnp|natriuretic", "83880 BNP", 36),
    (r"d-?dimer", "85379 D-dimer", 10),
    (r"\bpt\b|\binr\b|aptt|\bptt\b|coagul|fibrinogen", "85610 coagulation", 6),
    (r"crp|c-reactive|\besr\b|sedimentation|procalcitonin", "86140 inflammatory marker", 8),
    (r"lactate|lactic|blood gas|\babg\b|\bvbg\b", "83605 lactate/blood gas", 15),
    (r"lipase|amylase", "83690 lipase", 7),
    (r"lipid|cholesterol|triglycer", "80061 lipid panel", 13),
    (r"ferritin|iron|transferrin|b12|folate|vitamin", "82728 iron/vitamin", 15),
    (r"tsh|thyroid|\bt3\b|\bt4\b", "84443 thyroid function", 16),
    (r"hba1c|a1c", "83036 HbA1c", 10),
    (r"cortisol|acth|aldosterone|renin|prolactin|hormone|testosterone|estradiol|\blh\b|\bfsh\b|\bpth\b|metanephrine|catecholamine|igf|insulin|c-peptide", "82xxx endocrine assay", 20),
    (r"cea|ca-?125|ca 19|afp|alpha.fetoprotein|psa|tumou?r marker|beta.?hcg|\bhcg\b|ldh|lactate dehydrogenase", "86xxx tumour marker / LDH", 20),
    (r"protein electrophoresis|\bspep\b|\bupep\b|free light chain|immunofixation|immunoglobulin", "84165 protein electrophoresis", 25),
    (r"\bck\b|creatine kinase|aldolase|myoglobin", "82550 CK", 9),
    (r"stool|fecal|faecal|ova and parasite|occult blood", "87xxx stool test", 15),
    (r"skin test|patch test|allergy|ige", "95xxx allergy testing", 80),
    (r"physical exam|examination|inspect|palpat|ausculta|vital|blood pressure|temperature|neurolog.*exam", "visit exam", 0),
    (r"serum|plasma|level|blood test|assay|\bace\b|enzyme|panel", "8xxxx chemistry assay", 20),
]
_COMPILED = [(re.compile(p, re.I), c, usd) for p, c, usd in PRICE_RULES]


def price_test(name: str):
    for rx, cpt, usd in _COMPILED:
        if rx.search(name):
            return cpt, usd
    return "unmatched", DEFAULT_COST


def episode_cost(actions: list[dict]) -> dict:
    """actions: list of {"action": ask|exam|test|diagnose, "items": [...]}. Returns cost breakdown."""
    visits, tests_usd, in_visit, unmatched, n_tests = 1, 0, True, 0, 0
    for a in actions:
        if a["action"] in ("ask", "exam"):
            if not in_visit:
                visits += 1
                in_visit = True
        elif a["action"] == "test":
            in_visit = False
            for t in a.get("items", []):
                cpt, usd = price_test(t)
                tests_usd += usd
                n_tests += 1
                unmatched += cpt == "unmatched"
    return {"visits": visits, "visit_usd": visits * VISIT_COST, "tests_usd": tests_usd,
            "total_usd": visits * VISIT_COST + tests_usd, "n_tests": n_tests, "unmatched_tests": unmatched}
