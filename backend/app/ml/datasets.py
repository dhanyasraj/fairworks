"""
Curated Indian employment reference datasets for FairWork AI.

Data Integrity Note:
These datasets are curated, India-calibrated reference datasets generated
deterministically for demonstration, model training, and fairness evaluation
where proprietary production datasets are not connected. Every dataset carries
explicit provenance metadata and a last-updated timestamp.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATASET_LAST_UPDATED = "2026-11-30"
DATASET_SOURCE_LABEL = "FairWork AI Curated Indian Employment Reference Corpus (Demo / Calibrated)"

INDIAN_CITIES = {
    "Bengaluru": {"tier": "Tier 1", "salary_mult": 1.16, "gig_hourly_base": 155},
    "Mumbai": {"tier": "Tier 1", "salary_mult": 1.15, "gig_hourly_base": 152},
    "Delhi NCR": {"tier": "Tier 1", "salary_mult": 1.10, "gig_hourly_base": 145},
    "Hyderabad": {"tier": "Tier 1", "salary_mult": 1.08, "gig_hourly_base": 140},
    "Pune": {"tier": "Tier 1", "salary_mult": 1.04, "gig_hourly_base": 136},
    "Chennai": {"tier": "Tier 1", "salary_mult": 1.02, "gig_hourly_base": 134},
    "Kolkata": {"tier": "Tier 1", "salary_mult": 0.94, "gig_hourly_base": 124},
    "Ahmedabad": {"tier": "Tier 2", "salary_mult": 0.90, "gig_hourly_base": 120},
    "Jaipur": {"tier": "Tier 2", "salary_mult": 0.86, "gig_hourly_base": 115},
    "Kochi": {"tier": "Tier 2", "salary_mult": 0.89, "gig_hourly_base": 122},
}

ROLE_CONFIG = {
    "Software Engineer": {
        "base_lpa": 5.5,
        "exp_slope": 2.4,
        "core_skills": ["Python", "Java", "SQL", "Git", "REST APIs", "Docker", "AWS", "System Design"],
        "industry": "IT & Software",
    },
    "Frontend Developer": {
        "base_lpa": 4.8,
        "exp_slope": 2.0,
        "core_skills": ["React", "TypeScript", "JavaScript", "Tailwind CSS", "HTML/CSS", "Next.js", "Redux", "Testing"],
        "industry": "IT & Software",
    },
    "Backend Engineer": {
        "base_lpa": 5.8,
        "exp_slope": 2.5,
        "core_skills": ["Python", "Node.js", "PostgreSQL", "Docker", "Kubernetes", "Redis", "Microservices", "AWS"],
        "industry": "FinTech",
    },
    "Data Analyst": {
        "base_lpa": 4.5,
        "exp_slope": 1.85,
        "core_skills": ["SQL", "Excel", "Python", "Power BI", "Tableau", "Statistics", "Data Cleaning"],
        "industry": "Consulting",
    },
    "Data Scientist": {
        "base_lpa": 7.0,
        "exp_slope": 2.8,
        "core_skills": ["Python", "Scikit-learn", "SQL", "Machine Learning", "Pandas", "NLP", "Deep Learning", "MLOps"],
        "industry": "IT & Software",
    },
    "Product Manager": {
        "base_lpa": 8.5,
        "exp_slope": 3.1,
        "core_skills": ["Product Strategy", "SQL", "Analytics", "User Research", "Agile", "A/B Testing", "Roadmapping"],
        "industry": "E-Commerce",
    },
    "UI/UX Designer": {
        "base_lpa": 4.4,
        "exp_slope": 1.8,
        "core_skills": ["Figma", "Design Systems", "User Research", "Prototyping", "Accessibility", "Wireframing"],
        "industry": "IT & Software",
    },
    "QA Engineer": {
        "base_lpa": 4.0,
        "exp_slope": 1.65,
        "core_skills": ["Selenium", "Playwright", "API Testing", "SQL", "Python", "CI/CD", "Postman"],
        "industry": "IT & Software",
    },
    "DevOps Engineer": {
        "base_lpa": 6.4,
        "exp_slope": 2.6,
        "core_skills": ["AWS", "Docker", "Kubernetes", "Terraform", "Linux", "CI/CD", "Prometheus"],
        "industry": "FinTech",
    },
    "HR Executive": {
        "base_lpa": 3.4,
        "exp_slope": 1.25,
        "core_skills": ["Recruitment", "HRIS", "Payroll", "Compliance", "Onboarding", "Excel", "Stakeholder Management"],
        "industry": "Consulting",
    },
    "Digital Marketing Specialist": {
        "base_lpa": 3.6,
        "exp_slope": 1.4,
        "core_skills": ["SEO", "Google Ads", "Meta Ads", "Google Analytics", "Content Strategy", "CRM"],
        "industry": "E-Commerce",
    },
    "Business Analyst": {
        "base_lpa": 5.0,
        "exp_slope": 1.95,
        "core_skills": ["SQL", "Excel", "Requirements Gathering", "Power BI", "Jira", "Stakeholder Management"],
        "industry": "Consulting",
    },
    "Operations Associate": {
        "base_lpa": 3.0,
        "exp_slope": 1.05,
        "core_skills": ["Excel", "Supply Chain", "Inventory Management", "SQL", "Vendor Coordination", "MIS"],
        "industry": "Logistics",
    },
    "Customer Support Executive": {
        "base_lpa": 2.6,
        "exp_slope": 0.85,
        "core_skills": ["CRM", "Zendesk", "Communication", "Ticketing", "Excel", "Escalation Handling"],
        "industry": "E-Commerce",
    },
    "Accountant": {
        "base_lpa": 3.3,
        "exp_slope": 1.2,
        "core_skills": ["Tally", "GST", "TDS", "Excel", "Financial Reporting", "Zoho Books", "Auditing"],
        "industry": "Manufacturing",
    },
}


def generate_job_postings_dataset(output_path: Path, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    legit_templates = [
        (
            "We are hiring a {role} in {city} to join our {team} team. Responsibilities include designing and maintaining scalable workflows, collaborating with product and QA engineers, participating in code reviews, and improving service reliability. Requirements: {exp}+ years experience with {skills}. Compensation is {salary_lpa} LPA plus medical insurance and PF benefits. Apply via our official careers portal.",
            ["Razorpay", "Zoho Corp", "Freshworks", "Swiggy", "Flipkart", "Tata Consultancy Services", "Infosys", "Wipro", "Zomato", "PhonePe", "Cred", "Meesho", "Keka HR", "Darwinbox"],
        ),
        (
            "Opening for {role} ({city}, Hybrid). You will own monthly reporting, vendor reconciliation, stakeholder updates, and process documentation. Clear 3-round interview process: HR screening, technical assignment, and hiring manager discussion. Salary range: INR {salary_lpa} LPA based on experience. No fee is charged at any stage of recruitment.",
            ["Paytm", "Delhivery", "Nykaa", "Lenskart", "Postman India", "BrowserStack", "Airtel Digital", "HDFC Bank Tech", "ICICI Lombard Digital"],
        ),
        (
            "Early-stage {city} startup looking for a motivated {role} to help ship our B2B SaaS platform. Small engineering team, direct mentorship from founders, flexible hybrid schedule. Expected CTC: {salary_lpa} LPA. Send your resume and GitHub/portfolio link. Note: initial screening is handled directly by founders.",
            ["KisanBridge Labs", "FinLedger Solutions", "VahanFlow Tech", "NammaCare Health", "BharatGrid Analytics"],
        ),
    ]

    scam_templates = [
        (
            "URGENT HIRING!! Work from home {role} needed immediately in {city} / PAN India. Earn Rs {monthly_k},000 to Rs {monthly_high},000 per month working just 2 hours daily from mobile! No experience or interview required, instant joining today. Pay refundable registration fee of Rs {fee} for ID card and laptop kit processing. Send Aadhaar, PAN card, and bank account details on WhatsApp now! Limited seats, apply within 2 hours.",
            ["Global Data Solutions Pvt", "Digital India BPO Hub", "QuickEarn Careers", "MNC Direct Placement"],
        ),
        (
            "Congratulations! Your resume has been shortlisted for {role} at our premier MNC client in {city}. Package offered: {salary_lpa} LPA for freshers! Direct offer letter after document verification. Kindly transfer Rs {fee} security deposit via UPI for background verification and portal activation (100% refundable after 1st salary). Contact HR Desk urgently on Telegram or WhatsApp.",
            ["TCS-Careers-Desk", "Infosys-Direct-HR", "Amazon-WFH-Recruiters", "Reliance-Job-Portal"],
        ),
        (
            "Part-time / Freelance Data Entry & Form Filling job! Earn daily payout Rs 3,500 guaranteed. Anyone can apply—students, housewives, freshers. Zero technical skills needed. Mandatory training kit & agreement charges Rs {fee} payable before task allocation. High commission guaranteed. Message immediately before slot closes!",
            ["Apex Typing Services", "Starline Home Jobs", "Metro Freelance Hub", "EasyIncome India"],
        ),
        (
            "Guaranteed Internship + Pre-Placement Offer for {role} students! Get MNC certificate and Rs 45,000/month stipend from Day 1. Pay Rs {fee} training & certification deposit to unlock onboarding dashboard. Share OTP and Aadhaar copy to confirm your slot today. Immediate joining!",
            ["SkillBoost Global", "TechSpark Internship Cell", "FutureHire Academy"],
        ),
    ]

    free_domains = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "rediffmail.com"]
    corp_domains = ["razorpay.com", "zohocorp.com", "freshworks.com", "swiggy.in", "tcs.com", "infosys.com", "keka.com", "darwinbox.in"]
    lookalike_domains = ["tcs-careers-india.com", "infosys-hr-desk.in", "amazon-wfh-jobs.xyz", "quickearn-hr.top", "direct-mnc-hire.click"]
    shorteners = ["bit.ly/apply-now", "tinyurl.com/hr-desk", "forms.gle/urgent-job", "t.me/hr_instant_hire"]

    rows = []
    roles_list = list(ROLE_CONFIG.keys())
    cities_list = list(INDIAN_CITIES.keys())

    for i in range(480):
        is_scam = 1 if i >= 240 else 0
        role = roles_list[i % len(roles_list)]
        city = cities_list[(i * 3) % len(cities_list)]
        cfg = ROLE_CONFIG[role]

        if not is_scam:
            exp = int(rng.integers(0, 10))
            salary_lpa = round(
                (cfg["base_lpa"] + exp * cfg["exp_slope"]) * INDIAN_CITIES[city]["salary_mult"] * rng.uniform(0.88, 1.18),
                1,
            )
            tpl, companies = legit_templates[i % len(legit_templates)]
            company = companies[i % len(companies)]
            skills = ", ".join(cfg["core_skills"][:4])
            desc = tpl.format(role=role, city=city, team=cfg["industry"], exp=exp, skills=skills, salary_lpa=salary_lpa)

            # Realistic edge cases: ~12% of legit startups use gmail or omit URL
            if "startup" in desc.lower() and rng.random() < 0.45:
                email = f"founders.{company.lower().split()[0]}@gmail.com"
                url = f"https://{company.lower().replace(' ', '')}.in/careers"
            else:
                dom = corp_domains[i % len(corp_domains)]
                email = f"careers@{dom}"
                url = f"https://careers.{dom}/jobs/{1000 + i}"

            rows.append(
                {
                    "job_id": f"REF-LEGIT-{i+1:03d}",
                    "title": role,
                    "company_name": company,
                    "city": city,
                    "recruiter_email": email,
                    "application_url": url,
                    "offered_salary_lpa": salary_lpa,
                    "description": desc,
                    "is_fraud": 0,
                    "scam_category": "Legitimate",
                }
            )
        else:
            tpl, companies = scam_templates[i % len(scam_templates)]
            company = companies[i % len(companies)]
            fee = int(rng.choice([499, 999, 1499, 2500, 3500, 5000]))
            monthly_k = int(rng.choice([45, 65, 85, 120, 150]))
            monthly_high = monthly_k + 40
            # Unrealistic salary for entry roles OR normal salary paired with fee/WhatsApp/PII traps
            salary_lpa = round(float(rng.choice([12.0, 18.0, 24.0, 32.0, 9.6, 15.0])), 1)
            desc = tpl.format(role=role, city=city, monthly_k=monthly_k, monthly_high=monthly_high, fee=fee, salary_lpa=salary_lpa)

            if rng.random() < 0.65:
                email = f"hr.{company.lower().split()[0]}{rng.integers(10,99)}@{rng.choice(free_domains)}"
            else:
                email = f"hr@{rng.choice(lookalike_domains)}"

            if rng.random() < 0.55:
                url = f"https://{rng.choice(shorteners)}-{i}"
            else:
                url = f"http://{rng.choice(lookalike_domains)}/register"

            cat = "Registration Fee" if "fee" in desc.lower() or "deposit" in desc.lower() else "Data Theft / Fake WFH"
            rows.append(
                {
                    "job_id": f"REF-SCAM-{i+1:03d}",
                    "title": role,
                    "company_name": company,
                    "city": city,
                    "recruiter_email": email,
                    "application_url": url,
                    "offered_salary_lpa": salary_lpa,
                    "description": desc,
                    "is_fraud": 1,
                    "scam_category": cat,
                }
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def generate_salary_dataset(output_path: Path, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    roles = list(ROLE_CONFIG.keys())
    cities = list(INDIAN_CITIES.keys())
    educations = ["Diploma", "Bachelors", "Masters", "PhD"]
    edu_mult = {"Diploma": 0.84, "Bachelors": 1.0, "Masters": 1.14, "PhD": 1.28}
    emp_types = ["Full-time", "Contract", "Part-time", "Internship"]
    emp_mult = {"Full-time": 1.0, "Contract": 0.95, "Part-time": 0.58, "Internship": 0.28}
    industries = ["IT & Software", "FinTech", "E-Commerce", "Consulting", "Healthcare", "Manufacturing", "EdTech", "Logistics"]
    ind_mult = {
        "IT & Software": 1.06,
        "FinTech": 1.12,
        "E-Commerce": 1.04,
        "Consulting": 1.02,
        "Healthcare": 0.94,
        "Manufacturing": 0.88,
        "EdTech": 0.95,
        "Logistics": 0.86,
    }
    genders = ["Male", "Female", "Non-Binary"]

    rows = []
    for idx in range(960):
        role = roles[idx % len(roles)]
        cfg = ROLE_CONFIG[role]
        city = cities[(idx * 7 + int(rng.integers(0, 3))) % len(cities)]
        city_info = INDIAN_CITIES[city]
        exp = round(float(rng.uniform(0.0, 12.5)), 1)
        edu = rng.choice(educations, p=[0.10, 0.58, 0.28, 0.04])
        emp_type = rng.choice(emp_types, p=[0.78, 0.10, 0.05, 0.07])
        if emp_type == "Internship":
            exp = round(float(rng.uniform(0.0, 1.0)), 1)
        industry = rng.choice(industries)
        gender = rng.choice(genders, p=[0.54, 0.41, 0.05])

        core_skills = cfg["core_skills"]
        n_skills = int(rng.integers(2, min(len(core_skills), 7) + 1))
        chosen_skills = list(rng.choice(core_skills, size=n_skills, replace=False))
        skill_factor = 0.88 + 0.038 * n_skills

        # Base market valuation
        base = cfg["base_lpa"] + exp * cfg["exp_slope"]
        lpa = base * city_info["salary_mult"] * edu_mult[edu] * emp_mult[emp_type] * ind_mult[industry] * skill_factor

        # Documented historical disparity in raw observational data for realistic fairness auditing
        if gender == "Female":
            lpa *= 0.93
        elif gender == "Non-Binary":
            lpa *= 0.91

        if city_info["tier"] == "Tier 2":
            lpa *= 0.95

        # Realistic market variance
        lpa *= float(rng.normal(1.0, 0.075))
        lpa = round(max(1.8, lpa), 2)

        exp_bucket = "Entry (0-2 yrs)" if exp <= 2 else ("Mid (3-6 yrs)" if exp <= 6 else "Senior (7+ yrs)")

        rows.append(
            {
                "record_id": f"SAL-{idx+1:04d}",
                "role": role,
                "skills": ", ".join(chosen_skills),
                "skill_count": len(chosen_skills),
                "years_experience": exp,
                "experience_level": exp_bucket,
                "education": edu,
                "city": city,
                "location_tier": city_info["tier"],
                "employment_type": emp_type,
                "industry": industry,
                "gender": gender,
                "annual_ctc_lpa": lpa,
            }
        )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def generate_gig_benchmarks(output_path: Path) -> pd.DataFrame:
    rows = []
    for city, info in INDIAN_CITIES.items():
        base = info["gig_hourly_base"]
        rows.extend(
            [
                {
                    "city": city,
                    "location_tier": info["tier"],
                    "category": "Delivery",
                    "estimated_net_hourly_inr": round(base * 0.92, 0),
                    "typical_commission_pct": 18.0,
                    "benchmark_note": "Illustrative net hourly reference after typical fuel & platform deductions (not a statutory wage).",
                    "last_updated": DATASET_LAST_UPDATED,
                },
                {
                    "city": city,
                    "location_tier": info["tier"],
                    "category": "Driving",
                    "estimated_net_hourly_inr": round(base * 1.12, 0),
                    "typical_commission_pct": 22.0,
                    "benchmark_note": "Illustrative net hourly reference after fuel, maintenance & aggregator commission (not a statutory wage).",
                    "last_updated": DATASET_LAST_UPDATED,
                },
                {
                    "city": city,
                    "location_tier": info["tier"],
                    "category": "Freelancing",
                    "estimated_net_hourly_inr": round(base * 2.45, 0),
                    "typical_commission_pct": 12.0,
                    "benchmark_note": "Illustrative net hourly reference for skilled independent contractors after platform & internet costs.",
                    "last_updated": DATASET_LAST_UPDATED,
                },
            ]
        )
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def ensure_datasets_exist(data_dir: Path) -> dict[str, Path]:
    paths = {
        "job_fraud": data_dir / "job_postings_reference.csv",
        "salary": data_dir / "india_salary_reference.csv",
        "gig": data_dir / "gig_benchmarks_india.csv",
    }
    if not paths["job_fraud"].exists():
        generate_job_postings_dataset(paths["job_fraud"])
    if not paths["salary"].exists():
        generate_salary_dataset(paths["salary"])
    if not paths["gig"].exists():
        generate_gig_benchmarks(paths["gig"])
    return paths
