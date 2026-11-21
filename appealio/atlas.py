"""Wrongful-Denial Atlas: the frozen extraction taxonomy (see ATLAS.md section 2).

One structured record per IMR decision, extracted by an LLM from the reviewer's Findings text.
The Findings are written after the decision, so every field here is descriptive (what the reviewer
said), never an input to a predictor.
"""
from typing import Literal

from pydantic import BaseModel, Field

TAXONOMY_VERSION = "v1-frozen"

AREAS = (
    "glp1_weight_loss",        # GLP-1/GIP agonists (semaglutide, tirzepatide, liraglutide) for weight
    "glp1_diabetes",           # GLP-1/GIP agonists for type 2 diabetes
    "other_weight_loss",       # bariatric surgery, other anti-obesity drugs, weight programs
    "mh_level_of_care",        # residential, inpatient, PHP, IOP for mental health, eating disorders or SUD
    "mh_outpatient",           # psychotherapy, outpatient psychiatric visits, psych testing
    "mh_neuromodulation",      # TMS, ECT, esketamine/ketamine
    "psychiatric_drug",        # antidepressants, antipsychotics, ADHD drugs, etc.
    "autism_aba",              # ABA and other autism behavioural therapy
    "gender_affirming",        # hormones, surgery, hair removal, etc. for gender dysphoria
    "oncology_drug",           # chemo, immunotherapy, targeted cancer drugs
    "oncology_radiation",      # proton, IMRT, SBRT, brachytherapy
    "oncology_other",          # cancer surgery, transplant for cancer, tumour testing
    "genetic_testing",         # germline/genomic tests (not tumour profiling)
    "imaging_diagnostics",     # MRI, CT, PET, labs, sleep studies, other diagnostics
    "immunology_biologic",     # biologics/JAK etc. for RA, psoriasis, IBD, asthma, atopic dermatitis
    "neurology_drug",          # MS, migraine (CGRP), epilepsy, SMA, Botox for neuro indications
    "other_specialty_drug",    # hep C, HIV, rare-disease, growth hormone, IVIG, other expensive drugs
    "other_drug",              # any other drug
    "infertility",
    "dme_devices",             # DME, prosthetics, CGM, insulin pumps, hearing aids, devices
    "orthopedic_spine_surgery",
    "pain_procedures",         # injections, nerve ablation, spinal cord stimulators, pain programs
    "reconstructive_cosmetic", # breast reduction/reconstruction, panniculectomy, skin, plastic surgery
    "other_surgery",
    "rehab_therapy",           # PT, OT, speech, cardiac/pulmonary rehab, chiropractic, acupuncture
    "post_acute_care",         # SNF, home health, inpatient rehab, long-term care, custodial
    "acute_emergency_care",    # ER, acute inpatient stays, ambulance/transport
    "dental_vision",
    "other",
)

PLAN_RATIONALES = (
    "not_medically_necessary",         # generic: plan said not medically necessary, no specific basis given
    "experimental_investigational",
    "step_therapy_not_met",            # must try/fail formulary or alternative treatments first
    "wrong_level_of_care",             # lower level of care/setting appropriate, or continued stay not needed
    "insufficient_documentation",      # records do not show criteria/need
    "plan_criteria_not_met",           # named plan/medical-policy criteria (e.g. BMI, frequency) not met
    "cosmetic",
    "out_of_network_or_provider",      # in-network provider available / provider choice
    "quantity_dose_frequency",         # dose, quantity, number of sessions/visits exceeds limits
    "not_stated",                      # Findings do not say why the plan denied
    "other",
)

REASONS = (
    # reasons that favour the patient
    "standard_of_care",                # treatment is standard / accepted care for this condition
    "fda_approved_for_indication",     # FDA-approved for this indication
    "guideline_supports",              # a named guideline or professional society supports it
    "literature_supports",             # peer-reviewed studies support efficacy for this patient
    "failed_prior_treatments",         # patient tried/failed or cannot take the alternatives
    "clinical_severity",               # symptoms/severity/risk meet the need for this service or level of care
    "safety_risk_of_delay",            # deterioration, relapse, hospitalization or harm if not provided
    "no_alternative",                  # no equally effective or available alternative
    # reasons that favour the plan
    "insufficient_evidence",           # unproven, investigational, evidence inadequate
    "guideline_does_not_support",
    "documentation_missing",           # records do not document the need/criteria
    "alternatives_not_tried",          # less intensive or standard alternatives not tried first
    "lower_level_appropriate",         # a lower level of care / less costly setting is adequate
    "not_indicated_for_patient",       # condition/findings do not warrant the service
    "treatment_risk",                  # risks outweigh benefits
    "cosmetic_or_custodial",
    # neither
    "other",
    "none_stated",                     # the Findings give no reasoning beyond the verdict
)

Area = Literal[AREAS]  # type: ignore[valid-type]
PlanRationale = Literal[PLAN_RATIONALES]  # type: ignore[valid-type]
Reason = Literal[REASONS]  # type: ignore[valid-type]


class AtlasRecord(BaseModel):
    reasoning_present: bool = Field(description="true if the reviewer gives any clinical reasoning beyond restating the request and verdict")
    verdict: Literal["overturned", "upheld", "partial", "unclear"]
    treatment: str = Field(description="requested service, normalized: generic drug name in lowercase (e.g. 'semaglutide'), or a short service name ('residential treatment', 'proton beam therapy', 'applied behavior analysis')")
    indication: str = Field(description="the condition it is for, short lowercase (e.g. 'obesity', 'anorexia nervosa')")
    area: Area
    plan_rationale: PlanRationale
    plan_rationale_explicit: bool = Field(description="true only if the Findings themselves state why the plan denied")
    decisive_reason: Reason = Field(description="the single reason that most directly drives the reviewer's verdict")
    other_reasons: list[Reason] = Field(description="other reasons the reviewer relies on (0-4, excluding decisive_reason; never none_stated)")
    guideline_bodies: list[str] = Field(description="guideline-issuing organizations or named criteria sets cited (NOT study authors), as short acronyms (e.g. 'NCCN','APA','AAP','ACMG','WPATH','ADA','ASAM','LOCUS','InterQual','MCG'); [] if none")
    fda_status: Literal["approved_for_indication", "off_label", "not_approved", "not_mentioned"]
    n_studies_cited: int = Field(description="number of distinct studies/papers/authors cited (e.g. 'Smith, et al.'); 0 if none")
    panel_split: bool = Field(description="true if multiple reviewers disagreed (e.g. 'two of the three reviewers')")
    cc_fda: bool = Field(description="OVERTURNED only: the reviewer explicitly says the treatment is FDA-approved for this patient's indication")
    cc_guideline: bool = Field(description="OVERTURNED only: the reviewer explicitly says a NAMED guideline or professional society recommends this treatment for this patient's situation")
    cc_step: bool = Field(description="OVERTURNED only: the reviewer explicitly says the patient already tried and failed (or cannot use) the standard alternative treatments")


SYSTEM = """You code California Independent Medical Review (IMR) decisions for a research dataset.
You get the decision's metadata and the physician reviewer's written Findings. Fill every field from
what the Findings say. Do not guess beyond the text; prefer 'not_stated', 'none_stated', 'other' or
false over inventing.

Field rules
- verdict: from the Findings (overturned = plan's denial reversed / service medically necessary or
  likely more beneficial; upheld = denial stands). 'partial' if some services approved and others not.
- treatment: the requested service, normalized. Drugs: generic name, lowercase, no dose ('Ozempic 1mg'
  -> 'semaglutide'). Services: short common name.
- area: pick the closest. GLP-1 class = semaglutide, tirzepatide, liraglutide, dulaglutide, exenatide:
  use glp1_weight_loss when the indication is obesity/weight, glp1_diabetes when diabetes.
  mh_level_of_care covers residential, inpatient psychiatric, partial hospitalization and intensive
  outpatient for mental health, eating disorders or substance use. Tumour genomic profiling is
  oncology_other; germline/genetic tests are genetic_testing.
- plan_rationale: the plan's stated reason for denying. Use the specific value only if the text says it
  (e.g. 'the plan denied ... stating a lower level of care was appropriate' -> wrong_level_of_care).
  If the text says only that the plan found it not medically necessary, use not_medically_necessary;
  if only that it was experimental/investigational, use experimental_investigational. If the Findings
  never mention the plan's reason, use not_stated and set plan_rationale_explicit=false.
- decisive_reason / other_reasons: the reviewer's reasons. Pro-patient values for overturns,
  pro-plan values for upholds (mixed only if the text truly mixes). clinical_severity = the patient's
  condition or symptoms require this service or level of care (including 'meets criteria for this
  level of care'). failed_prior_treatments = documented failure, intolerance or contraindication of
  alternatives. literature_supports = cites studies/literature showing benefit. guideline_supports
  requires a named guideline or society. none_stated if the text contains only the verdict.
  decisive_reason is the reason the reviewer's conclusion rests on (the sentence(s) just before
  'Therefore'/'Accordingly'/'Given these findings'). Prefer the most specific value: failed
  alternatives -> failed_prior_treatments; a named guideline -> guideline_supports; FDA approval ->
  fda_approved_for_indication; studies -> literature_supports. Use clinical_severity only when the
  argument is the patient's symptoms, risk or functional impairment (typical for level-of-care
  disputes), and insufficient_evidence for 'not likely more beneficial / unproven'.
- guideline_bodies: only named guidelines/societies/criteria sets the reviewer cites, as acronyms
  (American Psychiatric Association -> APA, National Comprehensive Cancer Network -> NCCN, American
  Society of Addiction Medicine -> ASAM, World Professional Association for Transgender Health ->
  WPATH, American Diabetes Association -> ADA, American Academy of Pediatrics -> AAP). Not the FDA.
- fda_status: what the reviewer says about FDA status for this use.
- cc_fda / cc_guideline / cc_step ("clear-cut error" flags): only for overturned (or partial)
  decisions, and only when the reviewer states it EXPLICITLY. cc_fda: FDA-approved for this
  patient's indication. cc_guideline: a NAMED guideline or professional society recommends it for this
  patient's situation (a generic 'the literature supports' is not enough). cc_step: the patient has
  already tried and failed, or cannot tolerate/has contraindications to, at least one standard
  alternative (prior success with the requested treatment itself does not count). Level-of-care
  criteria sets (ASAM, LOCUS, CALOCUS-CASII) count as named guidelines. For upheld decisions all
  three are false.
- cosmetic_or_custodial: only when the reviewer says the service is cosmetic, custodial, for
  convenience, or not a medical treatment. A plain 'not medically necessary' verdict with no reason is
  none_stated.
- Brand names must be converted: Wegovy/Ozempic/Rybelsus -> semaglutide; Zepbound/Mounjaro ->
  tirzepatide; Saxenda/Victoza -> liraglutide; Humira -> adalimumab; Keytruda -> pembrolizumab."""


def user_msg(row) -> str:
    return (f"Metadata: year={row['ReportYear']}; IMR type={row['Type']}; treatment category="
            f"{row['TreatmentCategory']} / {row['TreatmentSubCategory']}; diagnosis category="
            f"{row['DiagnosisCategory']} / {row['DiagnosisSubCategory']}\n\nFindings:\n{str(row['Findings'])[:7000]}")


PRO_PATIENT = {"standard_of_care", "fda_approved_for_indication", "guideline_supports", "literature_supports",
               "failed_prior_treatments", "clinical_severity", "safety_risk_of_delay", "no_alternative"}
PRO_PLAN = {"insufficient_evidence", "guideline_does_not_support", "documentation_missing",
            "alternatives_not_tried", "lower_level_appropriate", "not_indicated_for_patient",
            "treatment_risk", "cosmetic_or_custodial"}
