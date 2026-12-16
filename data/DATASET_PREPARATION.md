# Documented Dataset Preparation — KRR-A02: Hospital Service Knowledge Base

## 1. Data Source Overview
- **Primary External Ontology / Linked Data Source:** Wikidata Query Service (`https://query.wikidata.org/sparql`)
- **Domain:** Healthcare entities, medical specialties (departments), clinical services/procedures, and hospital care facilities.
- **Query Specification:** Stored in [wikidata_sparql_queries.rq](wikidata_sparql_queries.rq)
- **ETL & Preparation Script:** [prepare_dataset.py](prepare_dataset.py)

## 2. Extraction Methodology (SPARQL over Wikidata)
To ground our Hospital Service Knowledge Base in globally recognized, Linked Open Data identifiers (URI / QID), we execute parameterized SPARQL `VALUES` queries against the public Wikidata Query Service endpoint requesting English labels (`itemLabel`) and definitions (`itemDescription`) via `wikibase:label`:

1. **Medical Specialties / Hospital Departments (12 entities):**
   Cardiology (`Q10379`), Pediatrics (`Q123028`), Orthopedics (`Q216728`), Neurology (`Q83042`), Oncology (`Q162555`), Radiology (`Q77604`), Emergency Medicine (`Q2861470`), Dermatology (`Q171171`), Ophthalmology (`Q161437`), Otorhinolaryngology (`Q189553`), Internal Medicine (`Q177719`), and Obstetrics & Gynaecology (`Q1221899`).
2. **Healthcare Services & Procedures (16 entities):**
   ECG (`Q79785`), Echocardiography (`Q216933`), MRI (`Q161238`), CT Scan (`Q32566`), Ultrasound (`Q234904`), X-ray Radiography (`Q34777`), Vaccination (`Q192995`), Physiotherapy (`Q186005`), EEG (`Q179661`), Chemotherapy (`Q180762`), Radiotherapy (`Q180507`), Blood Test (`Q886837`), Endoscopy (`Q165328`), Eye Examination (`Q170933`), Audiometry (`Q1054718`), and Prenatal Consultation (`Q1221899`).
3. **Hospital Care & Support Facilities (10 entities):**
   Emergency Bay (`Q1295316`), ICU (`Q5094647`), NICU (`Q15211908`), Operating Theater (`Q1060822`), Hospital Pharmacy (`Q13107184`), Central Medical Laboratory (`Q483242`), Diagnostic Imaging Suite (`Q77604`), Outpatient Clinic (`Q3196867`), Rehabilitation Center (`Q2142903`), and Blood Bank (`Q651208`).

## 3. Data Cleaning, Normalization & Operational Enrichment
Raw Wikidata records provide authoritative conceptual definitions, but do not contain local hospital floorplans, doctor rosters, or appointment slots. Our ETL pipeline (`prepare_dataset.py`) performs five structured transformation stages:
1. **Whitespace & Text Normalization:** Strips redundant whitespace and ensures every entity carries a canonical English `label` and `description`.
2. **Offline Resilience / Caching:** Saves raw SPARQL JSON responses to `data/raw_wikidata_healthcare.json` and maintains verified fallback descriptions if run in an air-gapped environment.
3. **Canonical Entity ID Assignment:** Assigns typed prefixes (`DEPT_*`, `SVC_*`, `FAC_*`, `SPEC_*`, `SLOT_*`, `LOC_*`, `INS_*`) to eliminate URI ambiguity during graph traversal and rule matching.
4. **Operational Schema Enrichment:** Maps Wikidata concepts onto local hospital floorplan hubs (8 locations with walking distances in meters), 16 medical specialists (with room numbers and spoken languages), 27 appointment slots (`AVAILABLE`, `LIMITED`, `BOOKED`), and 4 accepted insurance panels.
5. **Relational Triple Extraction & Deduplication:** Generates deduplicated directed triples (`subject, predicate, object, weight, source`) across 10 semantic edge types (`LOCATED_IN`, `OFFERS_SERVICE`, `USES_FACILITY`, `PERFORMED_BY`, `BELONGS_TO_DEPT`, `HAS_APPOINTMENT_SLOT`, `ADJACENT_TO`, `CONNECTED_BY_ELEVATOR`, `REFERS_TO_SUPPORT`, `COLLABORATES_WITH`, `ACCEPTS_INSURANCE`).

## 4. Resulting Prepared Artifacts
| File | Format | Contents |
|---|---|---|
| `data/raw_wikidata_healthcare.json` | JSON | Raw Wikidata SPARQL endpoint response & QID resolution log |
| `data/hospital_kb_prepared.json` | JSON | Complete unified knowledge dataset ingested by `HospitalServiceKB` |
| `data/hospital_entities.csv` | CSV | 93 entities with IDs, types, class frames, Wikidata QIDs, and attributes |
| `data/hospital_relationships.csv` | CSV | 200 deduplicated labelled relationships with weights and provenance |
| `outputs/logs/dataset_preparation_log.txt` | TXT | Reproducible ETL execution audit log |
