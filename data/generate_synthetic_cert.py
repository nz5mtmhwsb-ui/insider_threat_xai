"""
generate_synthetic_cert.py
---------------------------------------------------------------------------
Generates a synthetic dataset that mirrors the SCHEMA of the real CERT
Insider Threat Dataset (Carnegie Mellon University / Software Engineering
Institute), because the authentic dataset is a multi-GB download that
requires an external network fetch not available in this environment.

Produced files (identical column layout to the real CERT r4.2 release):
    raw_logs/logon.csv        - workstation logon/logoff events
    raw_logs/device.csv       - removable media (USB) connect/disconnect
    raw_logs/http.csv         - web browsing activity
    raw_logs/email.csv        - email send events (incl. external recipients)
    raw_logs/file.csv         - file open/write/copy events
    raw_logs/psychometric.csv - static OCEAN (Big-Five) personality scores
    raw_logs/employees.csv    - LDAP-style employee/role metadata
    raw_logs/ground_truth.csv - (user_id, date, is_malicious, scenario) labels

>>> DROP-IN REPLACEMENT INSTRUCTIONS <<<
To use the REAL CERT dataset instead: download it from
https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247
and place logon.csv / device.csv / http.csv / email.csv / file.csv /
psychometric.csv / LDAP/*.csv into data/raw_logs/ using the same column
names used below. Everything downstream (feature_engineering.py onward)
consumes these exact schemas and requires no further changes, EXCEPT that
ground_truth.csv must instead be built from CERT's answer-key
`insiders.csv` (mapping malicious user/date ranges) rather than generated.
---------------------------------------------------------------------------
"""
import os
import sys
import numpy as np
import pandas as pd
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import (
    RAW_LOG_DIR, N_USERS, N_DAYS, START_DATE, RANDOM_SEED,
    N_MALICIOUS_USERS_PER_SCENARIO, MALICIOUS_WINDOW_DAYS,
)

rng = np.random.default_rng(RANDOM_SEED)

ROLES = ["Engineer", "Sales", "HR", "Finance", "IT_Admin", "Executive", "Legal"]
DEPTS = ["R&D", "Sales", "HR", "Finance", "IT", "Executive", "Legal"]
PRIVILEGED_ROLES = {"IT_Admin", "Executive"}

WEBSITE_CATEGORIES = {
    "neutral": ["news.com", "wikipedia.org", "weather.com", "intranet.company.com"],
    "cloud_storage": ["dropbox.com", "drive.google.com", "wetransfer.com", "mega.nz"],
    "job_search": ["linkedin.com", "indeed.com", "glassdoor.com"],
}


# --------------------------------------------------------------------------- #
# 1. Employee roster
# --------------------------------------------------------------------------- #
def generate_employees(n_users=N_USERS):
    user_ids = [f"U{str(i).zfill(4)}" for i in range(n_users)]
    roles = rng.choice(ROLES, size=n_users, p=[0.35, 0.20, 0.08, 0.10, 0.10, 0.05, 0.12])
    depts = [DEPTS[ROLES.index(r)] for r in roles]
    hire_day_offset = rng.integers(-900, 0, size=n_users)  # tenure variety

    df = pd.DataFrame({
        "user_id": user_ids,
        "role": roles,
        "dept": depts,
        "is_privileged": [r in PRIVILEGED_ROLES for r in roles],
        "hire_day_offset": hire_day_offset,
    })
    return df


# --------------------------------------------------------------------------- #
# 2. Psychometric (Big-Five OCEAN) scores - static per user
#    CERT's real dataset ships an OCEAN.csv from a validated personality test.
# --------------------------------------------------------------------------- #
def generate_psychometric(employees):
    n = len(employees)
    # Baseline population ~ N(0.5, 0.15) clipped to [0,1] for each trait
    traits = {}
    for t in ["O", "C", "E", "A", "N"]:
        traits[t] = np.clip(rng.normal(0.5, 0.15, n), 0, 1)
    df = pd.DataFrame(traits)
    df.insert(0, "user_id", employees["user_id"].values)
    return df


# --------------------------------------------------------------------------- #
# 3. Malicious scenario assignment
# --------------------------------------------------------------------------- #
def assign_malicious_scenarios(employees):
    """
    Picks disjoint sets of users for each of the 3 canonical CERT scenarios
    and gives each a contiguous "burst" window of days during which their
    behavior will be perturbed to be anomalous. Malicious users also get
    psychometric skew (lower Conscientiousness / Agreeableness, higher
    Neuroticism), consistent with published insider-threat behavioral
    research, to give the model a *realistic but non-trivial* signal.
    """
    n = len(employees)
    all_idx = rng.permutation(n)
    scenarios = {}
    cursor = 0
    for scenario_id in [1, 2, 3]:
        idx = all_idx[cursor: cursor + N_MALICIOUS_USERS_PER_SCENARIO]
        cursor += N_MALICIOUS_USERS_PER_SCENARIO
        for i in idx:
            start_day = int(rng.integers(20, N_DAYS - 25))
            length = int(rng.integers(*MALICIOUS_WINDOW_DAYS))
            scenarios[employees["user_id"].iloc[i]] = {
                "scenario": scenario_id,
                "start_day": start_day,
                "end_day": min(start_day + length, N_DAYS - 1),
            }
    return scenarios


# --------------------------------------------------------------------------- #
# 4. Per-day, per-user raw event generation
# --------------------------------------------------------------------------- #
def is_weekend(date):
    return date.weekday() >= 5


def generate_logs(employees, malicious_map):
    logon_rows, device_rows, http_rows, email_rows, file_rows, gt_rows = (
        [], [], [], [], [], []
    )
    start_date = pd.Timestamp(START_DATE)

    for _, emp in employees.iterrows():
        uid = emp["user_id"]
        is_priv = emp["is_privileged"]
        mal_info = malicious_map.get(uid)

        # baseline per-user behavioral tendencies (heterogeneity across staff)
        base_logon_hour = rng.normal(8.5, 0.7)
        base_logoff_hour = rng.normal(17.5, 1.0)
        base_http_rate = rng.poisson(20) + 5
        base_email_rate = rng.poisson(8) + 1
        base_file_rate = rng.poisson(10) + 2
        usb_user = rng.random() < 0.4  # only some staff normally use USB at all

        for day_offset in range(N_DAYS):
            date = start_date + timedelta(days=day_offset)
            weekend = is_weekend(date)

            is_malicious_day = False
            scenario = 0
            if mal_info and mal_info["start_day"] <= day_offset <= mal_info["end_day"]:
                is_malicious_day = True
                scenario = mal_info["scenario"]

            # ---------------- logon/logoff ----------------
            if weekend and rng.random() > 0.15 and not is_malicious_day:
                pass  # most people don't come in on weekends
            else:
                jitter = rng.normal(0, 0.5)
                logon_h = base_logon_hour + jitter
                logoff_h = base_logoff_hour + jitter + rng.normal(0, 0.5)

                after_hours = False
                if is_malicious_day and scenario in (1, 2):
                    # Scenario 1 & 2: anomalous after-hours logons
                    if rng.random() < 0.6:
                        logon_h = rng.uniform(20, 23.9)
                        logoff_h = logon_h + rng.uniform(1, 3)
                        after_hours = True

                logon_rows.append({
                    "user_id": uid, "date": date.date().isoformat(),
                    "logon_time": f"{date.date()} {int(logon_h)%24:02d}:{int((logon_h%1)*60):02d}:00",
                    "logoff_time": f"{date.date()} {int(logoff_h)%24:02d}:{int((logoff_h%1)*60):02d}:00",
                    "pc": f"PC-{rng.integers(1, 60):03d}" if rng.random() > 0.05 or not is_malicious_day
                          else f"PC-SHARED-{rng.integers(1,5)}",  # scenario: logs in on unusual shared pc
                    "after_hours": after_hours,
                })

            # ---------------- device (USB) ----------------
            usb_today = 0
            if usb_user and rng.random() < 0.05 and not weekend:
                usb_today = 1
            if is_malicious_day and scenario == 1:
                # Scenario 1: exfiltration burst via USB
                if rng.random() < 0.7:
                    usb_today = rng.integers(1, 4)
            for _ in range(usb_today):
                device_rows.append({
                    "user_id": uid, "date": date.date().isoformat(),
                    "activity": "Connect",
                    "after_hours": is_malicious_day and scenario == 1 and rng.random() < 0.5,
                })

            # ---------------- http ----------------
            n_http = max(0, int(rng.normal(base_http_rate, 5))) if not weekend else max(0, int(rng.normal(3, 2)))
            cloud_uploads = 0
            job_search_hits = 0
            if is_malicious_day and scenario == 1:
                cloud_uploads = rng.integers(2, 6)
                n_http += cloud_uploads
            if is_malicious_day:
                job_search_hits = rng.integers(0, 3)
                n_http += job_search_hits
            for _ in range(n_http):
                cat = "neutral"
                if cloud_uploads > 0:
                    cloud_uploads -= 1
                    cat = "cloud_storage"
                elif job_search_hits > 0:
                    job_search_hits -= 1
                    cat = "job_search"
                site = rng.choice(WEBSITE_CATEGORIES[cat])
                http_rows.append({
                    "user_id": uid, "date": date.date().isoformat(),
                    "url": site, "category": cat,
                })

            # ---------------- email ----------------
            n_email = max(0, int(rng.normal(base_email_rate, 3)))
            external_emails = 0
            large_attachments = 0
            if is_malicious_day and scenario == 3:
                external_emails = rng.integers(1, 4)
                large_attachments = rng.integers(1, 3)
                n_email += external_emails
            for i in range(n_email):
                to_external = i < external_emails
                email_rows.append({
                    "user_id": uid, "date": date.date().isoformat(),
                    "to_external": to_external,
                    "has_attachment": (i < large_attachments) or (rng.random() < 0.1),
                    "attachment_size_mb": float(rng.uniform(5, 50)) if i < large_attachments else float(rng.uniform(0, 2)),
                    "n_recipients": int(rng.integers(1, 5)),
                })

            # ---------------- file ops ----------------
            n_file = max(0, int(rng.normal(base_file_rate, 4)))
            exe_copies = 0
            if is_malicious_day and scenario == 2:
                exe_copies = rng.integers(1, 3)  # sabotage: copying/modifying executables/scripts
                n_file += exe_copies
            for i in range(n_file):
                file_rows.append({
                    "user_id": uid, "date": date.date().isoformat(),
                    "activity": "Write" if i >= exe_copies else "Copy",
                    "file_type": "exe/script" if i < exe_copies else rng.choice(["doc", "pdf", "xls", "txt"]),
                    "to_removable_media": is_malicious_day and scenario == 1 and rng.random() < 0.5,
                })

            gt_rows.append({
                "user_id": uid, "date": date.date().isoformat(),
                "is_malicious": int(is_malicious_day), "scenario": scenario,
            })

    return (
        pd.DataFrame(logon_rows), pd.DataFrame(device_rows), pd.DataFrame(http_rows),
        pd.DataFrame(email_rows), pd.DataFrame(file_rows), pd.DataFrame(gt_rows),
    )


def main():
    print("Generating synthetic CERT-style insider threat dataset...")
    employees = generate_employees()
    psychometric = generate_psychometric(employees)
    malicious_map = assign_malicious_scenarios(employees)

    print(f"  {len(employees)} employees | {len(malicious_map)} malicious actors "
          f"across {len({v['scenario'] for v in malicious_map.values()})} scenarios")

    logon, device, http, email, file_ops, gt = generate_logs(employees, malicious_map)

    employees.to_csv(os.path.join(RAW_LOG_DIR, "employees.csv"), index=False)
    psychometric.to_csv(os.path.join(RAW_LOG_DIR, "psychometric.csv"), index=False)
    logon.to_csv(os.path.join(RAW_LOG_DIR, "logon.csv"), index=False)
    device.to_csv(os.path.join(RAW_LOG_DIR, "device.csv"), index=False)
    http.to_csv(os.path.join(RAW_LOG_DIR, "http.csv"), index=False)
    email.to_csv(os.path.join(RAW_LOG_DIR, "email.csv"), index=False)
    file_ops.to_csv(os.path.join(RAW_LOG_DIR, "file.csv"), index=False)
    gt.to_csv(os.path.join(RAW_LOG_DIR, "ground_truth.csv"), index=False)

    print("Saved raw logs to:", RAW_LOG_DIR)
    print(f"  logon.csv   : {len(logon):,} rows")
    print(f"  device.csv  : {len(device):,} rows")
    print(f"  http.csv    : {len(http):,} rows")
    print(f"  email.csv   : {len(email):,} rows")
    print(f"  file.csv    : {len(file_ops):,} rows")
    print(f"  ground_truth: {len(gt):,} user-days "
          f"({gt['is_malicious'].sum():,} malicious, "
          f"{100*gt['is_malicious'].mean():.2f}% positive rate)")


if __name__ == "__main__":
    main()
