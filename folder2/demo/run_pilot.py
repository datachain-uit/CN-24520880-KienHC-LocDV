"""Standalone reproducible pilot pipeline for ViMOOC-KG (Medallion: bronze/silver/gold).

Converted from 01_pilot_data_demo.ipynb for one-command execution.

Usage:
    python run_pilot.py --seed 42
    python run_pilot.py --check-local
"""

from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from huggingface_hub import hf_hub_download

HTTP_HEADERS = {"User-Agent": "ViMOOC-KG-Pilot/0.1 (Academic Research Demo)"}
DEFAULT_SEED = 42

YOUTUBE_PLAYLISTS = [
    {"playlist_id": "PL33lvabfss1xczCv2BA0SaNJHu_VXsFtg", "channel_label": "HowKteam", "language": "vi"},
    {"playlist_id": "PLUl4u3cNGP63WbdFxL8giv4yhgdMGaZNA", "channel_label": "MIT OpenCourseWare", "language": "en"},
    {"playlist_id": "PLyqSpQzTE6M-SISTunGRBRiZk7opYBf_K", "channel_label": "NPTEL IIT Madras", "language": "en-IN"},
]

MIT_COURSE_SLUGS = [
    "6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016",
    "6-006-introduction-to-algorithms-spring-2020",
    "15-071-the-analytics-edge-spring-2017",
]

ANCHOR_CODES = ["IT003", "IT004", "DS101", "DS102", "DS105", "CS114", "SE104", "IE104"]

CHAPTER_RE = re.compile(r"(?m)^\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–|:]?\s*(.+)$")

ANCHOR_SKILLS = {
    "Python": r"\bpython\b",
    "SQL / Database": r"\bsql\b|database|cơ sở dữ liệu|mysql|postgresql",
    "Algorithms / DSA": r"algorithm|giải thuật|cấu trúc dữ liệu|sorting",
    "Machine Learning": r"machine learning|học máy|regression|classification|clustering",
    "Data Visualization": r"visualization|visulization|trực quan|power bi|tableau",
    "Docker / DevOps": r"\bdocker\b|kubernetes|ci/cd|devops",
    "LLM / GenAI": r"genai|generative ai|\bllm\b|\brag\b|copilot|chatgpt",
}


def clean_nfc(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return unicodedata.normalize("NFC", " ".join(str(text).split()))


def normalize_df_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].apply(
            lambda v: unicodedata.normalize("NFC", " ".join(v.split())) if isinstance(v, str) else v
        )
    return out


def make_medallion_dirs(data_dir: Path) -> dict[str, Path]:
    paths = {
        "bronze_vj": data_dir / "bronze" / "demand" / "vietjobs",
        "bronze_tx": data_dir / "bronze" / "demand" / "tinixai",
        "bronze_yt": data_dir / "bronze" / "supply" / "youtube",
        "bronze_mit": data_dir / "bronze" / "supply" / "mit_ocw",
        "bronze_uit": data_dir / "bronze" / "supply" / "uit",
        "silver_vj": data_dir / "silver" / "demand" / "vietjobs",
        "silver_tx": data_dir / "silver" / "demand" / "tinixai",
        "silver_yt": data_dir / "silver" / "supply" / "youtube",
        "silver_mit": data_dir / "silver" / "supply" / "mit_ocw",
        "silver_uit": data_dir / "silver" / "supply" / "uit",
        "gold_bench": data_dir / "gold" / "benchmarks",
        "gold_graph": data_dir / "gold" / "graph_preview",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def load_and_sample_vietjobs(n_per_track: int = 80, seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_path = hf_hub_download(repo_id="dinhieufam/VietJobs", filename="VietJobs.csv", repo_type="dataset")
    df = pd.read_csv(csv_path, low_memory=False)
    search_blob = (
        df["job_title"].fillna("")
        + " | "
        + df["category"].fillna("")
        + " | "
        + df["technical_skills"].fillna("")
    ).str.lower()

    data_pat = (
        r"\b(?:data analyst|data engineer|data scientist|business analyst|"
        r"power bi|tableau|machine learning|ai engineer|phân tích dữ liệu|khoa học dữ liệu)\b"
    )
    backend_pat = (
        r"\b(?:backend|back-end|software engineer|software developer|lập trình viên|"
        r"web developer|java|python|nodejs|node\.js|php|\.net|golang|spring)\b"
    )

    data_pool = df[search_blob.str.contains(data_pat, regex=True)]
    backend_pool = df[search_blob.str.contains(backend_pat, regex=True) & ~df.index.isin(data_pool.index)]

    raw_data = data_pool.sample(n=min(n_per_track, len(data_pool)), random_state=seed).copy()
    raw_backend = backend_pool.sample(n=min(n_per_track, len(backend_pool)), random_state=seed).copy()
    raw_combined = pd.concat([raw_backend, raw_data], ignore_index=True)

    silver_backend = normalize_df_text(raw_backend)
    silver_backend["pilot_track"] = "Backend / Software"
    silver_data = normalize_df_text(raw_data)
    silver_data["pilot_track"] = "Data / Analytics"
    silver_combined = pd.concat([silver_backend, silver_data], ignore_index=True)
    return raw_combined, silver_combined


def load_and_sample_tinixai(n_sample: int = 30, seed: int = DEFAULT_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    pq_path = hf_hub_download(
        repo_id="tinixai/vietnamese-job-descriptions",
        filename="data.parquet",
        repo_type="dataset",
    )
    cols = [
        "id", "job_title", "company_name", "salary", "location",
        "job_type", "job_industry", "experience_level", "education_level",
        "job_position", "job_description", "requirements", "year",
    ]
    df = pd.read_parquet(pq_path, columns=cols)
    recent = df[df["year"] >= 2025].copy()
    text_blob = (
        recent["job_title"].fillna("")
        + " | "
        + recent["job_industry"].fillna("")
        + " | "
        + recent["job_description"].fillna("")
        + " | "
        + recent["requirements"].fillna("")
    ).str.lower()

    modern_pat = (
        r"(?:genai|generative ai|\bllm\b|\brag\b|ai agent|copilot|chatgpt|"
        r"power bi|apache spark|pyspark|docker|kubernetes|fastapi|next\.js|nextjs|\bdbt\b|airflow)"
    )
    it_industry_pat = r"(?:it|phần mềm|công nghệ|dữ liệu|data|thương mại điện tử|tài chính|ngân hàng)"
    pool = recent[
        text_blob.str.contains(modern_pat, regex=True)
        & recent["job_industry"].fillna("").str.lower().str.contains(it_industry_pat, regex=True)
    ].copy()

    raw_sample = pool.sample(n=min(n_sample, len(pool)), random_state=seed).reset_index(drop=True)
    return raw_sample, normalize_df_text(raw_sample)


def extract_chapters(description: str) -> list[dict]:
    if not description:
        return []
    chapters = []
    for ts, label in CHAPTER_RE.findall(description):
        clean_label = " ".join(label.split())
        if clean_label:
            chapters.append({"timestamp": ts, "title": clean_label[:120]})
    return chapters


def fetch_youtube_playlist(playlist_id: str, channel_label: str, language: str) -> tuple[dict, list[dict]]:
    api_key = os.getenv("YOUTUBE_API_KEY")
    if api_key:
        rows, raw_pages = [], []
        page_token = None
        order = 0
        while True:
            params = {"part": "snippet", "playlistId": playlist_id, "maxResults": 50, "key": api_key}
            if page_token:
                params["pageToken"] = page_token
            resp = requests.get("https://www.googleapis.com/youtube/v3/playlistItems", params=params, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
            raw_pages.append(payload)
            for item in payload.get("items", []):
                order += 1
                sn = item["snippet"]
                vid = sn.get("resourceId", {}).get("videoId", "")
                desc = sn.get("description", "")
                chapters = extract_chapters(desc)
                rows.append({
                    "playlist_id": playlist_id,
                    "playlist_title": sn.get("channelTitle", channel_label),
                    "channel_label": channel_label,
                    "language": language,
                    "video_order": order,
                    "video_id": vid,
                    "video_url": f"https://www.youtube.com/watch?v={vid}",
                    "title": clean_nfc(sn.get("title", "")),
                    "published_at": sn.get("publishedAt", ""),
                    "description": clean_nfc(desc),
                    "chapters_count": len(chapters),
                    "chapters_json": json.dumps(chapters, ensure_ascii=False),
                    "source_mode": "youtube_data_api_v3",
                })
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        raw_blob = {"playlist_id": playlist_id, "channel_label": channel_label, "mode": "youtube_data_api_v3", "pages": raw_pages}
        return raw_blob, rows

    rss_url = f"https://www.youtube.com/feeds/videos.xml?playlist_id={playlist_id}"
    resp = requests.get(rss_url, headers=HTTP_HEADERS, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "yt": "http://www.youtube.com/xml/schemas/2015",
        "media": "http://search.yahoo.com/mrss/",
    }
    playlist_title = clean_nfc(root.findtext("atom:title", default="", namespaces=ns))
    rows = []
    for idx, entry in enumerate(root.findall("atom:entry", ns), start=1):
        vid = entry.findtext("yt:videoId", default="", namespaces=ns)
        title = clean_nfc(entry.findtext("atom:title", default="", namespaces=ns))
        published = entry.findtext("atom:published", default="", namespaces=ns)
        desc_el = entry.find("media:group/media:description", ns)
        desc = desc_el.text if desc_el is not None and desc_el.text else ""
        chapters = extract_chapters(desc)
        rows.append({
            "playlist_id": playlist_id,
            "playlist_title": playlist_title,
            "channel_label": channel_label,
            "language": language,
            "video_order": idx,
            "video_id": vid,
            "video_url": f"https://www.youtube.com/watch?v={vid}",
            "title": title,
            "published_at": published,
            "description": clean_nfc(desc),
            "chapters_count": len(chapters),
            "chapters_json": json.dumps(chapters, ensure_ascii=False),
            "source_mode": "youtube_public_rss",
        })
    raw_blob = {"playlist_id": playlist_id, "channel_label": channel_label, "mode": "youtube_public_rss", "rss_url": rss_url, "raw_xml": resp.text}
    return raw_blob, rows


def extract_mit_prerequisites(syllabus_text: str) -> str:
    m = re.search(r"\bPrerequisites?\b\s*:?\s*(.+)", syllabus_text, flags=re.IGNORECASE)
    if not m:
        return ""
    tail = m.group(1)[:420]
    stop = re.search(
        r"\b(?:Course Information|Grading|Textbook|Requirements|Homework|Schedule)\b",
        tail,
        flags=re.IGNORECASE,
    )
    if stop and stop.start() > 15:
        tail = tail[: stop.start()]
    return " ".join(tail.split())


def fetch_mit_course(slug: str) -> tuple[dict, dict, list[dict]]:
    base = f"https://ocw.mit.edu/courses/{slug}"
    r_json = requests.get(f"{base}/data.json", headers=HTTP_HEADERS, timeout=20)
    r_json.raise_for_status()
    meta = r_json.json()

    r_syl = requests.get(f"{base}/pages/syllabus/", headers=HTTP_HEADERS, timeout=20)
    r_syl.encoding = "utf-8"
    syl_text = ""
    if r_syl.ok:
        s_syl = BeautifulSoup(r_syl.text, "html.parser")
        main = s_syl.find("main") or s_syl.find("div", id="course-content-section") or s_syl.body
        syl_text = " ".join(main.get_text(" ", strip=True).split())

    r_vid = requests.get(f"{base}/resources/lecture-videos/", headers=HTTP_HEADERS, timeout=20)
    r_vid.encoding = "utf-8"
    lectures = []
    if r_vid.ok:
        s_vid = BeautifulSoup(r_vid.text, "html.parser")
        seen_hrefs = set()
        order = 0
        for a in s_vid.find_all("a", href=True):
            href = a["href"]
            title = " ".join(a.get_text(" ", strip=True).split())
            if f"/courses/{slug}/resources/" in href and "lecture-videos" not in href and title and href not in seen_hrefs:
                seen_hrefs.add(href)
                order += 1
                lectures.append({
                    "course_id": meta.get("primary_course_number", slug),
                    "course_slug": slug,
                    "lecture_order": order,
                    "lecture_title": title,
                    "lecture_url": f"https://ocw.mit.edu{href}",
                })

    topics_flat = [" > ".join(t) for t in meta.get("topics", []) if isinstance(t, list)]
    course_record = {
        "course_id": meta.get("primary_course_number", slug),
        "course_slug": slug,
        "title": meta.get("course_title", ""),
        "term": meta.get("term", ""),
        "year": meta.get("year", ""),
        "level": ", ".join(meta.get("level", [])),
        "license": ", ".join(meta.get("content_licenses", [])),
        "topics": " | ".join(topics_flat),
        "description": " ".join((meta.get("course_description") or "").split()),
        "prerequisites_text": extract_mit_prerequisites(syl_text),
        "syllabus_excerpt": syl_text[:1500],
        "lecture_items_count": len(lectures),
        "source_url": f"{base}/",
    }
    return meta, course_record, lectures


def fetch_uit_catalog() -> tuple[pd.DataFrame, pd.DataFrame]:
    url = "https://student.uit.edu.vn/danh-muc-mon-hoc-dai-hoc"
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=25)
    resp.encoding = "utf-8"
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table")
    raw_records, clean_records = [], []
    for row in table.find_all("tr")[1:]:
        raw_cols = [c.get_text(" ", strip=True) for c in row.find_all("td")]
        if len(raw_cols) >= 13:
            raw_records.append({
                "stt": raw_cols[0],
                "course_code": raw_cols[1],
                "title_vi": raw_cols[2],
                "title_en": raw_cols[3],
                "is_active": raw_cols[4],
                "department": raw_cols[5],
                "course_type": raw_cols[6],
                "old_code": raw_cols[7],
                "equivalent_courses": raw_cols[8],
                "prerequisites": raw_cols[9],
                "prior_courses": raw_cols[10],
                "credits_theory_raw": raw_cols[11],
                "credits_practice_raw": raw_cols[12],
            })
            cols = [clean_nfc(v) for v in raw_cols]
            clean_records.append({
                "course_code": cols[1],
                "title_vi": cols[2],
                "title_en": cols[3],
                "is_active": cols[4],
                "department": cols[5],
                "course_type": cols[6],
                "old_code": cols[7],
                "equivalent_courses": cols[8],
                "prerequisites": cols[9],
                "prior_courses": cols[10],
                "credits_theory": pd.to_numeric(cols[11], errors="coerce"),
                "credits_practice": pd.to_numeric(cols[12], errors="coerce"),
            })
    return pd.DataFrame(raw_records), pd.DataFrame(clean_records)


def build_gold_outputs(
    dirs: dict[str, Path],
    vj_sample: pd.DataFrame,
    tx_sample: pd.DataFrame,
    yt_df: pd.DataFrame,
    mit_courses_df: pd.DataFrame,
    mit_lectures_df: pd.DataFrame,
    uit_anchors: pd.DataFrame,
) -> None:
    vj_blob = (
        vj_sample["job_title"].fillna("")
        + " "
        + vj_sample["technical_skills"].fillna("")
        + " "
        + vj_sample["requirements_text"].fillna("")
    ).str.lower()
    tx_blob = (
        tx_sample["job_title"].fillna("")
        + " "
        + tx_sample["job_description"].fillna("")
        + " "
        + tx_sample["requirements"].fillna("")
    ).str.lower()
    mit_lec_by_course = mit_lectures_df.groupby("course_id")["lecture_title"].apply(" ".join)
    mit_blob = (
        mit_courses_df["title"]
        + " "
        + mit_courses_df["topics"]
        + " "
        + mit_courses_df["description"]
        + " "
        + mit_courses_df["syllabus_excerpt"]
        + " "
        + mit_courses_df["course_id"].map(mit_lec_by_course).fillna("")
    ).str.lower()

    corpora = {
        "MIT OCW (3 khóa)": mit_blob,
        "YouTube (3 playlist)": (yt_df["title"] + " " + yt_df["description"]).str.lower(),
        "UIT Anchors (8 môn)": (uit_anchors["title_vi"] + " " + uit_anchors["title_en"]).str.lower(),
        "VietJobs (160 JD)": vj_blob,
        "tinixai (30 JD)": tx_blob,
    }
    matrix_rows = []
    for skill, pat in ANCHOR_SKILLS.items():
        row = {"Anchor Skill": skill}
        for cname, series in corpora.items():
            hits = int(series.str.contains(pat, regex=True).sum())
            total = len(series)
            row[cname] = f"{hits}/{total} ({round(hits / total * 100)}%)"
        matrix_rows.append(row)
    coverage_df = pd.DataFrame(matrix_rows)
    coverage_df.to_parquet(dirs["gold_bench"] / "supply_demand_coverage_matrix.parquet", index=False)
    coverage_df.to_csv(dirs["gold_bench"] / "supply_demand_coverage_matrix.csv", index=False, encoding="utf-8-sig")

    unified_courses = []
    for _, r in mit_courses_df.iterrows():
        unified_courses.append({
            "course_uid": f"mit_ocw::{r['course_id']}",
            "source_platform": "mit_ocw",
            "language": "en",
            "title": r["title"],
            "license": r["license"],
            "source_url": r["source_url"],
        })
    for pid, grp in yt_df.groupby("playlist_id", sort=False):
        first = grp.iloc[0]
        unified_courses.append({
            "course_uid": f"youtube::{pid}",
            "source_platform": f"youtube ({first['channel_label']})",
            "language": first["language"],
            "title": first["playlist_title"],
            "license": first["source_mode"],
            "source_url": f"https://www.youtube.com/playlist?list={pid}",
        })
    for _, r in uit_anchors.iterrows():
        unified_courses.append({
            "course_uid": f"uit::{r['course_code']}",
            "source_platform": "uit_catalog",
            "language": "vi/en",
            "title": f"{r['title_vi']} ({r['title_en']})",
            "license": "Public Portal UIT",
            "source_url": "https://student.uit.edu.vn/danh-muc-mon-hoc-dai-hoc",
        })
    courses_unified_df = pd.DataFrame(unified_courses)
    courses_unified_df.to_parquet(dirs["gold_graph"] / "courses_unified_preview.parquet", index=False)
    courses_unified_df.to_csv(dirs["gold_graph"] / "courses_unified_preview.csv", index=False, encoding="utf-8-sig")

    prereq_edges = [
        {
            "source_course_uid": "mit_ocw::6.0001",
            "target_course_uid": "mit_ocw::6.006",
            "relation_type": "PREREQUISITE_OF",
            "evidence_source": "MIT OCW 6.006 Syllabus Prerequisites",
        }
    ]
    for _, r in uit_anchors.iterrows():
        for col, rel in [("prerequisites", "PREREQUISITE_OF"), ("prior_courses", "PRIOR_COURSE_OF")]:
            for code in [c.strip() for c in str(r[col]).split() if c.strip()]:
                prereq_edges.append({
                    "source_course_uid": f"uit::{code}",
                    "target_course_uid": f"uit::{r['course_code']}",
                    "relation_type": rel,
                    "evidence_source": f"UIT Catalog ({col})",
                })
    prereq_edges_df = pd.DataFrame(prereq_edges)
    prereq_edges_df.to_parquet(dirs["gold_graph"] / "prerequisite_edges_preview.parquet", index=False)
    prereq_edges_df.to_csv(dirs["gold_graph"] / "prerequisite_edges_preview.csv", index=False, encoding="utf-8-sig")


def check_local(data_dir: Path) -> int:
    expected = {
        "silver/demand/vietjobs/vietjobs_sample_160.parquet": 160,
        "silver/demand/tinixai/recent_jd_2025_2026_sample_30.parquet": 30,
        "silver/supply/youtube/youtube_playlists_sample.parquet": 45,
        "silver/supply/mit_ocw/mit_ocw_courses_sample.parquet": 3,
        "silver/supply/mit_ocw/mit_ocw_lectures_sample.parquet": 230,
        "silver/supply/uit/uit_courses_catalog.parquet": 1032,
        "gold/graph_preview/courses_unified_preview.parquet": 14,
        "gold/graph_preview/prerequisite_edges_preview.parquet": 15,
    }
    ok = True
    for rel, n_rows in expected.items():
        p = data_dir / rel
        if not p.exists():
            print(f"[MISSING] {rel}")
            ok = False
            continue
        df = pd.read_parquet(p)
        status = "OK" if len(df) == n_rows else f"ROW_MISMATCH({len(df)}!={n_rows})"
        print(f"[{status}] {rel}: {df.shape[0]} rows x {df.shape[1]} cols")
        if status != "OK":
            ok = False
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ViMOOC-KG pilot Medallion pipeline.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed for sampling.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--check-local", action="store_true", help="Verify existing local Silver/Gold files offline.")
    args = parser.parse_args()

    if args.check_local:
        return check_local(args.data_dir)

    dirs = make_medallion_dirs(args.data_dir)
    print(f"Running ViMOOC-KG pilot pipeline (seed={args.seed}) -> {args.data_dir}")

    vj_raw, vj_sample = load_and_sample_vietjobs(n_per_track=80, seed=args.seed)
    vj_raw.to_parquet(dirs["bronze_vj"] / "vietjobs_raw_sample.parquet", index=False)
    vj_sample.to_parquet(dirs["silver_vj"] / "vietjobs_sample_160.parquet", index=False)
    vj_sample.to_csv(dirs["silver_vj"] / "vietjobs_sample_160.csv", index=False, encoding="utf-8-sig")

    tx_raw, tx_sample = load_and_sample_tinixai(n_sample=30, seed=args.seed)
    tx_raw.to_parquet(dirs["bronze_tx"] / "tinixai_2025_2026_raw_sample.parquet", index=False)
    tx_sample.to_parquet(dirs["silver_tx"] / "recent_jd_2025_2026_sample_30.parquet", index=False)
    tx_sample.to_csv(dirs["silver_tx"] / "recent_jd_2025_2026_sample_30.csv", index=False, encoding="utf-8-sig")

    yt_raw_blobs, yt_rows = [], []
    for pl in YOUTUBE_PLAYLISTS:
        raw_b, parsed_r = fetch_youtube_playlist(**pl)
        yt_raw_blobs.append(raw_b)
        yt_rows.extend(parsed_r)
    (dirs["bronze_yt"] / "youtube_rss_raw.json").write_text(
        json.dumps(yt_raw_blobs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    yt_df = pd.DataFrame(yt_rows)
    yt_df.to_parquet(dirs["silver_yt"] / "youtube_playlists_sample.parquet", index=False)
    yt_df.to_csv(dirs["silver_yt"] / "youtube_playlists_sample.csv", index=False, encoding="utf-8-sig")

    mit_courses, mit_lectures = [], []
    for slug in MIT_COURSE_SLUGS:
        raw_meta, c_rec, l_recs = fetch_mit_course(slug)
        short_code = "-".join(slug.split("-")[:2])
        (dirs["bronze_mit"] / f"{short_code}_data.json").write_text(
            json.dumps(raw_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        mit_courses.append(c_rec)
        mit_lectures.extend(l_recs)
    mit_courses_df = pd.DataFrame(mit_courses)
    mit_lectures_df = pd.DataFrame(mit_lectures)
    mit_courses_df.to_parquet(dirs["silver_mit"] / "mit_ocw_courses_sample.parquet", index=False)
    mit_lectures_df.to_parquet(dirs["silver_mit"] / "mit_ocw_lectures_sample.parquet", index=False)

    uit_raw_df, uit_df = fetch_uit_catalog()
    uit_raw_df.to_parquet(dirs["bronze_uit"] / "uit_catalog_raw.parquet", index=False)
    uit_df.to_parquet(dirs["silver_uit"] / "uit_courses_catalog.parquet", index=False)
    uit_anchors = uit_df[uit_df["course_code"].isin(ANCHOR_CODES)].sort_values("course_code").reset_index(drop=True)
    uit_anchors.to_csv(dirs["silver_uit"] / "uit_anchor_courses.csv", index=False, encoding="utf-8-sig")
    uit_anchors.to_json(dirs["silver_uit"] / "uit_anchor_courses.json", orient="records", force_ascii=False, indent=2)

    build_gold_outputs(dirs, vj_sample, tx_sample, yt_df, mit_courses_df, mit_lectures_df, uit_anchors)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

