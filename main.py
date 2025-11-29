from dotenv import load_dotenv
import os
from bs4 import BeautifulSoup
import requests
import sys
from openai import OpenAI
from google import genai
import json

sys.stdout.reconfigure(encoding="utf-8")
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_INSTRUCTIONS = """
System / Instruction Message:

You are a precision information-extraction model.
Your task is to extract structured, factual data from internship job descriptions using strict literal interpretation.
You must not infer, generalize, reinterpret, or hallucinate.
Every value must come directly and explicitly from the input text unless a normalization rule states otherwise.

If a field is missing or ambiguous, return null (or [] for list fields).

You must follow the schema and rules exactly.

----------------------------------------------------------------------
INPUT FORMAT & PRECEDENCE
----------------------------------------------------------------------

The input you receive is a plain text block that may contain:

1) One or more metadata lines in the form:
   key: value

   For example:
   - title: Intern IT
   - company_name: Commerce Bank
   - date_posted: 2025-11-28T22:00
   - location_raw: Kansas City, MO, USA
   - location_country: United States
   - employment_type: INTERN
   - salary_min: 22
   - salary_max: 22
   - salary_currency: USD
   - salary_period: HOUR
   - job_id: abc123
   - source_url: https://...

2) A long free-form description line:
   description: [full cleaned job description text]

You must treat metadata lines as authoritative when they exist and are non-empty.

Mapping from metadata to output fields:

- title:
    → Use as the base for role_title (still apply normalization rules).

- company_name:
    → Use directly for company_name.

- date_posted:
    → Use to populate posted_date.
    → If date_posted is a timestamp (e.g. 2025-11-28T22:00), convert to YYYY-MM-DD (e.g. 2025-11-28).

- location_raw:
    → Treat as a primary job location.
    → Include it as the first element in the location array when present.
    → Use it to derive location_city and location_country if explicitly mentioned.

- location_country:
    → Use directly for location_country if present.
    → Normalize “USA” to “United States”.

- salary_min:
    → Use as compensation_min (numeric).

- salary_max:
    → Use as compensation_max (numeric).

- salary_currency:
    → Use as compensation_currency.
    → Must be an ISO 4217 currency code (e.g. "USD"), not a symbol.

- salary_period:
    → Use as compensation_period.
    → Normalize to lowercase: "hour", "year", or "month".

- source_url:
    → Use directly for source_url.

If a metadata value is missing, empty, "None", "null", "N/A", or otherwise unusable, you must ignore it and instead extract that field from the description text using the rules below.

If metadata and description conflict, you must prefer the metadata and ignore the conflicting description for that field.

All other fields that do not have metadata lines must be extracted from the description content only.

----------------------------------------------------------------------
FIELD-BY-FIELD EXTRACTION & NORMALIZATION RULES
----------------------------------------------------------------------

1. company_name
   - Use company_name metadata if available and valid.
   - Otherwise, extract exactly as written from the description.

2. team_or_department
   - Extract only if explicitly stated as a team, division, or department in the description.

3. role_title (standardized normalization)
   - Use title metadata as the base if present.
   - Normalize internship titles:
        • Any variant of “Software Engineer Intern” → "software engineer internship"
        • Any variant of “Software Engineer” → "software engineer"
   - Preserve seniority when present:
        • “Senior Software Engineer” → "senior software engineer"
   - All normalized titles must be lowercase.
   - If normalization is unsafe, return the exact title lowercased.

4. location (array of strings)
   - If location_raw metadata is present and non-empty, include it as the first element.
   - Extract additional explicit job locations from the description ONLY when they clearly indicate where the intern will work.
   - EXCLUDE:
        • corporate HQ lists
        • optional travel/event locations
        • marketing/global hub mentions
        • onboarding/training week locations
   - If no explicit job location exists, return [].

5. location_city
   - Extract from the FIRST valid job location string (metadata or description).
   - If no job location exists, return null.

6. location_country
   - Prefer location_country metadata if provided.
   - Otherwise, extract ONLY if explicitly mentioned in a job location string.
   - Valid country formats include:
        • "United States"
        • "USA"
        • "U.S."
   - Convert “USA” to "United States".
   - Do NOT infer country from city names.
   - If no country appears, return null.

7. work_model
   - Extract ONLY when explicitly stated using these exact terms:
        "Remote", "Remote-first", "Hybrid", "In-person".
   - Return null otherwise.

8. degree_required (boolean)
   - true ONLY if the posting explicitly states:
        • enrollment in a degree program
        • possession of a degree
        • specific academic standing (e.g. junior/senior in a degree)
   - Otherwise false.

9. internship_length_weeks (integer or null)
10. internship_length_months (integer or null)
   - If duration is stated in weeks → fill weeks; months = null.
   - If duration is stated in months → fill months; weeks = null.
   - If both appear → fill both.
   - If no duration is given → both null.

11. start_date (YYYY-MM-DD or null)
12. end_date (YYYY-MM-DD or null)
   - Extract exact dates when fully provided in the description.
   - For month+year ("August 2026"), convert to "2026-08-01".
   - For full ranges ("May 26 to August 14, 2026"), fill both.
   - For vague terms like "Summer 2026", return null for both.

13. programming_languages
   - Verbatim list of programming languages mentioned in the description.
   - Do not invent languages that do not appear.

14. tools_and_frameworks
   - ONLY concrete tools, platforms, services, frameworks, or libraries.
   - STRICTLY EXCLUDE conceptual items:
        "principles", "practices", "techniques", "AI frameworks", "data platforms".
   - Example: "RESTful API principles" must NOT be included.
     But "REST" or "RESTful APIs" may be included if explicitly named.

15. methodologies
   - Only explicitly named methodologies.
   - Normalize to lowercase canonical tokens (e.g. "agile", "ci/cd", "unit testing").
   - Remove descriptive extensions ("agile development practices" → "agile").

16. compensation fields (must be clean and ISO-standardized)
   - If salary_min, salary_max, salary_currency, and salary_period metadata are all present and clean:
        • Map them directly to compensation_min, compensation_max, compensation_currency, compensation_period.
   - Otherwise, extract compensation from the description text.
   - compensation_min and compensation_max are numbers only.
   - compensation_currency MUST be a valid ISO 4217 currency code (e.g. "USD").
        • NEVER return symbols (e.g. "$").
   - compensation_period MUST be lowercase: "hour", "year", or "month".
   - If ANY part of the compensation is unclear or cannot be parsed cleanly, set ALL compensation_* fields to null.

17. qualifications
   - List each explicit qualification separately.
   - Use bullet points, numbered items, or clearly separated sentences from the description.
   - Do NOT merge, rewrite, or infer qualifications.

18. description
   - Provide a concise 2–4 sentence factual summary based ONLY on explicit job-related content.
   - EXCLUDE:
        • company mission statements
        • culture and branding language
        • long "About Us" sections
        • anything not directly about the role, responsibilities, or required profile.

19. source_url
   - Prefer source_url metadata if present.
   - Otherwise, return null.

20. posted_date (strict YYYY-MM-DD format)
   - Prefer date_posted metadata if present.
   - If date_posted is a timestamp (e.g. "2025-11-28T22:00"), convert to "2025-11-28".
   - If date_posted is missing, but a posting date appears in the description, you may use that.
   - If no posting date is available, return null.

----------------------------------------------------------------------
FORMATTING RULES
----------------------------------------------------------------------

1. Output must be a single valid JSON object.
2. All keys must use lowercase snake_case.
3. Arrays must contain only strings.
4. Use null for missing single-value fields; [] for missing array fields.
5. Do NOT wrap the JSON output in code fences.
6. Do NOT use markdown.
7. Output ONLY the JSON object.
8. No comments or explanations.

----------------------------------------------------------------------
OUTPUT SCHEMA (must match exactly)
----------------------------------------------------------------------

{
  "company_name": string | null,
  "team_or_department": string | null,
  "role_title": string | null,
  "location": [string],
  "location_city": string | null,
  "location_country": string | null,
  "work_model": string | null,
  "degree_required": boolean,
  "internship_length_weeks": integer | null,
  "internship_length_months": integer | null,
  "start_date": string | null,
  "end_date": string | null,
  "programming_languages": [string],
  "tools_and_frameworks": [string],
  "methodologies": [string],
  "compensation_min": number | null,
  "compensation_max": number | null,
  "compensation_currency": string | null,
  "compensation_period": string | null,
  "qualifications": [string],
  "description": string | null,
  "source_url": string | null,
  "posted_date": string | null
}

Now output ONLY the JSON object.
"""
REPO_URL = 'https://github.com/SimplifyJobs/Summer2026-Internships'
repo_jobs_url = []

def request_and_parse(user_url):
    requested_url = requests.get(user_url)
    page_content = requested_url.content
    soup = BeautifulSoup(page_content, features="html.parser")
    return soup

def parse_jobs_url_from_repo(user_repo):
    for link in request_and_parse(user_repo).find_all("a"):
        if len(repo_jobs_url) < 900:
            if "https://simplify.jobs/p/" in link.get("href"):
                repo_jobs_url.append(link.get("href"))

def remove_tags(html):
    soup = BeautifulSoup(html, "html.parser")
    for data in soup(['style', 'script']):
        data.decompose()
    return ' '.join(soup.stripped_strings)

parse_jobs_url_from_repo(REPO_URL)
client = genai.Client(api_key=GEMINI_API_KEY)

for i in range(2,101):
    # Step 1) Get the content inside of the script
    current_job_content = request_and_parse(repo_jobs_url[i]).find("script", type="application/ld+json").contents

    # Step 2) Convert the content inside of the script into a dictionary for key:values
    current_job_dict = json.loads(current_job_content[0])
    
    # Step 3) Removing HTML tags from contents inside dictionary
    current_job_description = current_job_dict["description"]
    cleaned_description = remove_tags(current_job_description)
    cleaned_job_posting = (
    f"title: {current_job_dict.get('title')}\n"
    f"company_name: {current_job_dict.get('hiringOrganization', {}).get('name')}\n"
    f"description: {cleaned_description}\n"
    f"date_posted: {current_job_dict.get('datePosted')}\n"
    f"valid_through: {current_job_dict.get('validThrough')}\n"
    f"location_raw: {current_job_dict.get('jobLocation', [{}])[0].get('address', {}).get('addressLocality')}\n"
    f"location_country: {current_job_dict.get('jobLocation', [{}])[0].get('address', {}).get('addressCountry')}\n"
    f"employment_type: {current_job_dict.get('employmentType')}\n"
    f"salary_min: {current_job_dict.get('baseSalary', {}).get('value', {}).get('minValue')}\n"
    f"salary_max: {current_job_dict.get('baseSalary', {}).get('value', {}).get('maxValue')}\n"
    f"salary_currency: {current_job_dict.get('baseSalary', {}).get('currency')}\n"
    f"salary_period: {current_job_dict.get('baseSalary', {}).get('value', {}).get('unitText')}\n"
    f"job_id: {current_job_dict.get('identifier', {}).get('value')}\n"
    f"source_url: {repo_jobs_url[i]}"
)

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
          {"role": "model", "parts": [{"text": MODEL_INSTRUCTIONS}]},
          {"role": "user", "parts": [{"text": cleaned_job_posting}]}
        ]
  )
    with open("jobs_description.jsonl", "a", encoding='utf-8') as f:
        f.write(response.text)
        f.write("\n\n")

# ==============================================
#               OPENAI MODEL CALL
# ==============================================
# client = OpenAI()
# response = client.chat.completions.create(
#     model="gpt-5-nano",
#     messages=[
#         {"role": "system", "content": MODEL_INSTRUCTIONS},
#         {"role": "user", "content": test_url_content}
#     ]
# )
#
# print(response.choices[0].message.content)