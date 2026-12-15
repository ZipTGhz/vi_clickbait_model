"""
Module tiền xử lý dữ liệu văn bản tiếng Việt đặc thù cho bài toán Phát hiện Clickbait.
Thực hiện:
1. Xử lý Missing Values (điền chuỗi rỗng cho lead_paragraph bị NaN).
2. Khử nhiễu đặc thù:
   - Tách địa danh bị dính liền ở đầu lead_paragraph của VnExpress (VD: "Nghệ AnCảng..." -> "Nghệ An Cảng...").
   - Cắt bỏ hậu tố tên nguồn báo ở cuối title của Báo Mới (VD: "... - Tạp chí SaoStar").
3. Chuẩn hóa văn bản tiếng Việt:
   - Chuẩn hóa bảng mã Unicode dựng sẵn (NFC).
   - Chuẩn hóa vị trí dấu thanh tiếng Việt (thống nhất chuẩn òa, óa, ùy, úy... tương thích với PyVi & PhoBERT).
   - Chuẩn hóa khoảng trắng và bảo toàn các dấu câu mang sắc thái cảm xúc (?, !, ..., ").
4. Tách từ tiếng Việt (Word Segmentation) bằng PyVi (ViTokenizer).
5. Tạo đầu vào Option A (Only Title) và Option B (Title + [SEP] + Lead Paragraph), kèm các đặc trưng thủ công (Hand-crafted features).
6. Chia tập dữ liệu 70% Train - 15% Validation - 15% Test bằng StratifiedGroupKFold (random_state=42) theo cụm tiêu đề để tránh rò rỉ dữ liệu.
"""

import os
import re
import sys
import json
import shutil
import unicodedata
from pathlib import Path
from typing import Tuple, Dict, List

from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

try:
    from pyvi import ViTokenizer
    HAS_PYVI = True
except ImportError:
    HAS_PYVI = False

HAS_UTS = False
if not HAS_PYVI:
    try:
        from underthesea import word_tokenize as uts_word_tokenize
        HAS_UTS = True
    except ImportError:
        HAS_UTS = False


# Tập ký tự tiếng Việt viết thường và viết hoa đầy đủ (tránh lỗi dải Unicode [a-zà-ỹ] ăn nhầm chữ hoa Đ, Ă, Â...)
LOWER_VN = "a-zàáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
UPPER_VN = "A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"

# Các thương hiệu có viết hoa giữa từ (CamelCase) không phải là lỗi dính địa danh
CAMEL_BRANDS = (
    "TikTok", "ChatGPT", "OpenAI", "VietNamNet", "VnExpress", "VinFast",
    "YouTuber", "McLaren", "LaLiga", "PhuQuoc", "SeaStar", "MasterD",
    "RadarOnline", "GameVerse", "CellphoneS", "InterContinental",
    "iPhone", "iPad", "iOS", "MacBook", "xAI", "eSports", "YouTube",
    "WeChat", "WhatsApp", "LinkedIn", "PlayStation", "SmartTV", "VietJet",
    "Vietcombank", "Techcombank", "VPBank", "MBBank", "TPBank", "HDBank"
)

# Regex bắt địa danh ở đầu lead_paragraph bị dính vào câu tiếp theo (đặc thù của VnExpress)
VNEXPRESS_GLUED_LOCATION_PATTERN = re.compile(
    rf"^((?:TP\s+HCM|TP\s+Huế|Bà\s+Rịa\s*-\s*Vũng\s+Tàu|Thừa\s+Thiên\s*-\s*Huế|"
    rf"[{UPPER_VN}][{LOWER_VN}]+(?:\s+[{UPPER_VN}][{LOWER_VN}]+){{0,3}}))"
    rf"(?=[0-9\"\'“‘]|[{UPPER_VN}])"
)

# Regex cắt bỏ đuôi tên báo ở cuối tiêu đề (đặc thù của Báo Mới)
BAOMOI_TITLE_SUFFIX_PATTERN = re.compile(
    r"\s*-\s*(?:Báo|Tạp\s*chí|Chuyên\s*trang|Đài|Thời\s*báo|Bnews|VietTimes|"
    r"TheLEADER|Giác\s*ngộ|Công\s*An\s*TP\.HCM|Đại\s*Biểu\s*Nhân\s*Dân|"
    r"PLO|VOV|VTV|TTXVN).*$",
    re.IGNORECASE
)

# Regex cắt bỏ tiền tố viết tắt tên báo ở đầu sapo (VD: "TTO - ", "HNN.VN - ")
LEAD_SOURCE_PREFIX_PATTERN = re.compile(
    r"^(?:TTO|HNN\.VN|VOV\.VN|PLO|Dân\s+trí|NLĐO)\s*[-–]\s*"
)

# Bảng chuẩn hóa dấu thanh tiếng Việt (thống nhất về chuẩn òa, óa, ỏa, õa, ọa, òe, óe, ùy, úy... tương thích với PyVi & PhoBERT)
TONE_NORM_MAP = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "Oà": "Òa", "Oá": "Óa", "Oả": "Ỏa", "Oã": "Õa", "Oạ": "Ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "Oè": "Òe", "Oé": "Óe", "Oẻ": "Ỏe", "Oẽ": "Õe", "Oẹ": "Ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
    "Uỳ": "Ùy", "Uý": "Úy", "Uỷ": "Ủy", "Uỹ": "Ũy", "Uỵ": "Ụy",
}
TONE_NORM_REGEX = re.compile(
    rf"(?:{'|'.join(re.escape(k) for k in TONE_NORM_MAP.keys())})(?![{LOWER_VN}{UPPER_VN}])"
)
LEGACY_PREPROCESSING = "legacy-v1"
D04_PREPROCESSING = "d04-v2"


def normalize_unicode_and_tone(text: str, *, version: str = D04_PREPROCESSING) -> str:
    """Đưa văn bản về chuẩn Unicode dựng sẵn (NFC) và chuẩn hóa kiểu gõ dấu tiếng Việt."""
    if version not in (LEGACY_PREPROCESSING, D04_PREPROCESSING):
        raise ValueError(f"Unknown preprocessing version: {version}")
    if not isinstance(text, str) or not text:
        return ""
    text = unicodedata.normalize("NFC", text)

    def replace_tone(match):
        syllable = match.group(0)
        start = match.start()
        if (version == D04_PREPROCESSING and syllable[0] in "uU"
                and start > 0 and text[start - 1] in "qQ"):
            return syllable
        return TONE_NORM_MAP[syllable]

    return TONE_NORM_REGEX.sub(replace_tone, text)


def fix_vnexpress_glued_location(text: str) -> Tuple[str, bool]:
    """
    Khử lỗi dính tên địa danh ở đầu lead_paragraph của VnExpress.
    Ví dụ:
      "Nghệ AnCảng hàng không Vinh..." -> "Nghệ An Cảng hàng không Vinh..."
      "TP HCMNgôi nhà hơn 50 năm..."   -> "TP HCM Ngôi nhà hơn 50 năm..."
    Trả về (văn_bản_đã_sửa, có_sửa_hay_không).
    """
    if not isinstance(text, str) or not text:
        return "", False
    text = unicodedata.normalize("NFC", text).strip()
    prefix_window = text[:35]
    if any(brand in prefix_window for brand in CAMEL_BRANDS):
        return text, False

    match = VNEXPRESS_GLUED_LOCATION_PATTERN.match(text)
    if match:
        loc = match.group(1)
        rest = text[len(loc):]
        return f"{loc} {rest}", True
    return text, False


def remove_baomoi_source_suffix(title: str) -> Tuple[str, bool]:
    """
    Cắt bỏ hậu tố tên báo ở cuối title (đặc thù của Báo Mới).
    Ví dụ:
      "Tình thế đảo ngược với tiền vệ Tuấn Anh - Tạp chí SaoStar"
      -> "Tình thế đảo ngược với tiền vệ Tuấn Anh"
    Trả về (tiêu_đề_đã_sửa, có_sửa_hay_không).
    """
    if not isinstance(title, str) or not title:
        return "", False
    title = unicodedata.normalize("NFC", title).strip()
    if BAOMOI_TITLE_SUFFIX_PATTERN.search(title):
        cleaned = BAOMOI_TITLE_SUFFIX_PATTERN.sub("", title).strip()
        return cleaned, True
    return title, False


def clean_whitespace_and_punctuation(text: str) -> str:
    """
    Làm sạch khoảng trắng thừa nhưng giữ nguyên các dấu câu mang sắc thái cảm xúc (?, !, ..., ").
    """
    if not isinstance(text, str) or not text:
        return ""
    text = re.sub(r"[\r\n\t\u00a0\u200b]+", " ", text)
    text = text.replace("…", "...")
    text = text.replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_title(title: str, *, version: str = LEGACY_PREPROCESSING) -> str:
    """Làm sạch title. Mặc định tương thích với các mô hình dùng cách tiền xử lý cũ."""
    if pd.isna(title):
        return ""
    text = str(title)
    text, _ = remove_baomoi_source_suffix(text)
    text = normalize_unicode_and_tone(text, version=version)
    text = clean_whitespace_and_punctuation(text)
    return text


def clean_lead_paragraph(lead: str, *, version: str = LEGACY_PREPROCESSING) -> str:
    """Làm sạch sapo. Mặc định tương thích với các mô hình dùng cách tiền xử lý cũ."""
    if pd.isna(lead):
        return ""
    text = str(lead)
    text, _ = fix_vnexpress_glued_location(text)
    text = LEAD_SOURCE_PREFIX_PATTERN.sub("", text)
    text = normalize_unicode_and_tone(text, version=version)
    text = clean_whitespace_and_punctuation(text)
    return text


def segment_vietnamese(text: str) -> str:
    """
    Tách từ tiếng Việt (Word Segmentation) nối từ ghép bằng dấu gạch dưới '_'.
    Ưu tiên sử dụng PyVi (ViTokenizer.tokenize), fallback sang Underthesea nếu cần.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    if HAS_PYVI:
        return ViTokenizer.tokenize(text)
    elif HAS_UTS:
        return uts_word_tokenize(text, format="text")
    return text


def prepare_article_text(title, lead, *, version: str):
    """Tạo cùng đầu vào văn bản cho phép đo và suy diễn."""
    title_clean = clean_title(title, version=version)
    lead_clean = clean_lead_paragraph(lead, version=version)
    title_seg = segment_vietnamese(title_clean)
    lead_seg = segment_vietnamese(lead_clean)
    combined = f"{title_seg} [SEP] {lead_seg}" if lead_seg else title_seg
    return title_clean, lead_clean, title_seg, lead_seg, combined


def extract_handcrafted_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Trích xuất các đặc trưng thủ công (Hand-crafted features) từ title_clean và lead_clean:
    - title_char_len: Số ký tự trong tiêu đề
    - title_word_count: Số âm tiết (từ đơn) trong tiêu đề
    - lead_char_len: Số ký tự trong đoạn sapo
    - lead_word_count: Số âm tiết trong đoạn sapo
    - has_question: Tiêu đề chứa dấu '?' (0/1)
    - has_exclamation: Tiêu đề chứa dấu '!' (0/1)
    - has_quotes: Tiêu đề chứa dấu trích dẫn " hoặc ' (0/1)
    - has_ellipsis: Tiêu đề chứa dấu '...' (0/1)
    - num_digits: Số lượng cụm chữ số xuất hiện trong tiêu đề
    - has_number: Tiêu đề có chứa con số hay không (0/1)
    - all_caps_count: Số từ viết hoa toàn bộ (độ dài >= 2) trong tiêu đề
    - upper_ratio: Tỷ lệ chữ cái viết hoa trên tổng số ký tự trong tiêu đề
    """
    titles = df["title_clean"].fillna("")
    leads = df["lead_clean"].fillna("")

    features = pd.DataFrame(index=df.index)
    features["title_char_len"] = titles.str.len()
    features["title_word_count"] = titles.str.split().str.len()
    features["lead_char_len"] = leads.str.len()
    features["lead_word_count"] = leads.str.split().str.len()

    features["has_question"] = titles.str.contains(r"\?", regex=True).astype(int)
    features["has_exclamation"] = titles.str.contains(r"!", regex=True).astype(int)
    features["has_quotes"] = titles.str.contains(r"[\"\'‘’“”]", regex=True).astype(int)
    features["has_ellipsis"] = titles.str.contains(r"\.\.\.|…", regex=True).astype(int)

    features["num_digits"] = titles.apply(lambda s: len(re.findall(r"\d+", s)))
    features["has_number"] = (features["num_digits"] > 0).astype(int)

    upper_word_re = re.compile(rf"\b[{UPPER_VN}]{{2,}}\b")
    features["all_caps_count"] = titles.apply(lambda s: len(upper_word_re.findall(s)))

    upper_char_re = re.compile(rf"[{UPPER_VN}]")
    features["upper_ratio"] = titles.apply(
        lambda s: len(upper_char_re.findall(s)) / max(len(s), 1)
    )
    return features


HANDCRAFTED_FEATURE_COLS = [
    "title_char_len",
    "title_word_count",
    "lead_char_len",
    "lead_word_count",
    "has_question",
    "has_exclamation",
    "has_quotes",
    "has_ellipsis",
    "num_digits",
    "has_number",
    "all_caps_count",
    "upper_ratio",
]


def run_preprocessing_pipeline(
    raw_csv_path: str = "clickbait_dataset_vietnamese.csv",
    output_dir: str = "data/processed",
    raw_copy_dir: str = "data/raw",
    results_dir: str = "outputs/results",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Thực thi toàn bộ quy trình tiền xử lý dữ liệu:
    - Sao lưu file gốc vào data/raw/
    - In ra 5 ví dụ minh chứng trước & sau khi xử lý lỗi dính địa danh (VnExpress) và lỗi đuôi báo (Báo Mới)
    - Làm sạch, chuẩn hóa Unicode/dấu thanh, tách từ tiếng Việt bằng PyVi
    - Tạo cột đầu vào Option A (input_title_seg) và Option B (input_title_lead_seg)
    - Chia tập dữ liệu 70% Train - 15% Validation - 15% Test (StratifiedGroupKFold theo label & cụm tiêu đề, random_state=42)
    - Lưu các file train.csv, val.csv, test.csv vào data/processed/
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(raw_copy_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    raw_dest = os.path.join(raw_copy_dir, "clickbait_dataset_vietnamese.csv")
    if os.path.abspath(raw_csv_path) != os.path.abspath(raw_dest) and os.path.exists(raw_csv_path):
        shutil.copy2(raw_csv_path, raw_dest)

    df = pd.read_csv(raw_csv_path, encoding="utf-8")
    print(f"[PREPROCESS] Đã đọc dữ liệu gốc: {df.shape[0]} mẫu, {df.shape[1]} cột.")

    missing_lead_ids = df[df["lead_paragraph"].isna()]["id"].tolist()
    print(f"[PREPROCESS] Số mẫu thiếu lead_paragraph: {len(missing_lead_ids)} -> IDs: {missing_lead_ids}")
    df["title"] = df["title"].fillna("")
    df["lead_paragraph"] = df["lead_paragraph"].fillna("")

    vne_examples = []
    vne_fixed_count = 0
    for idx, row in df.iterrows():
        fixed_text, was_fixed = fix_vnexpress_glued_location(row["lead_paragraph"])
        if was_fixed:
            vne_fixed_count += 1
            if len(vne_examples) < 5:
                vne_examples.append({
                    "id": row["id"],
                    "source": row["source"],
                    "before": row["lead_paragraph"],
                    "after": fixed_text,
                })

    bm_examples = []
    bm_fixed_count = 0
    for idx, row in df.iterrows():
        fixed_title, was_fixed = remove_baomoi_source_suffix(row["title"])
        if was_fixed:
            bm_fixed_count += 1
            if len(bm_examples) < 5:
                bm_examples.append({
                    "id": row["id"],
                    "source": row["source"],
                    "before": row["title"],
                    "after": fixed_title,
                })

    print(f"\n[PREPROCESS] Khử lỗi dính địa danh VnExpress: Đã sửa {vne_fixed_count} mẫu.")
    print("=" * 80)
    print("5 VÍ DỤ MINH CHỨNG XỬ LÝ LỖI DÍNH ĐỊA DANH (VNEXPRESS):")
    for i, ex in enumerate(vne_examples, 1):
        print(f"  [{i}] ID: {ex['id']}")
        print(f"      TRƯỚC: {ex['before'][:110]}...")
        print(f"      SAU  : {ex['after'][:110]}...")

    print(f"\n[PREPROCESS] Khử lỗi dính đuôi tên báo (Báo Mới): Đã sửa {bm_fixed_count} mẫu.")
    print("=" * 80)
    print("5 VÍ DỤ MINH CHỨNG XỬ LÝ LỖI ĐUÔI TÊN BÁO (BÁO MỚI):")
    for i, ex in enumerate(bm_examples, 1):
        print(f"  [{i}] ID: {ex['id']}")
        print(f"      TRƯỚC: {ex['before']}")
        print(f"      SAU  : {ex['after']}")
    print("=" * 80)

    raw_total_samples = int(len(df))
    df["title_clean"] = df["title"].apply(clean_title)
    df["lead_clean"] = df["lead_paragraph"].apply(clean_lead_paragraph)

    # - Loại bỏ 25 trang chuyên mục/bảng xếp hạng tĩnh bị cào nhầm (15 trang bóng đá Báo Mới -giai-dau-*.epi + 10 trang danh mục Thanh Niên)
    is_static_hub = df["publish_datetime"].isna() & (
        df["url"].fillna("").str.contains(r"-giai-dau-\d+\.epi$", regex=True)
        | (df["source"] == "Thanh Niên")
    )
    static_hub_ids = df[is_static_hub]["id"].tolist()
    df = df[~is_static_hub].copy()
    print(f"[PREPROCESS] Đã loại bỏ {len(static_hub_ids)} trang chuyên mục/bảng xếp hạng tĩnh.")

    # - Loại bỏ 7 cặp tiêu đề trùng lặp nhưng mâu thuẫn nhãn giữa các nguồn báo (14 bản ghi)
    title_grp = df.groupby("title_clean")
    conflict_titles = {k for k, g in title_grp if g["label"].nunique() > 1}
    conflict_rows_df = df[df["title_clean"].isin(conflict_titles)]
    conflict_ids = conflict_rows_df["id"].tolist()
    df = df[~df["title_clean"].isin(conflict_titles)].reset_index(drop=True)
    print(
        f"[PREPROCESS] Đã loại bỏ {len(conflict_titles)} cặp tiêu đề mâu thuẫn nhãn "
        f"({len(conflict_ids)} bản ghi). Còn lại {len(df)} mẫu sạch."
    )

    # - Gom cụm các tiêu đề trùng hoặc gần trùng (Union-Find clustering) để đặt cùng một tập khi chia dữ liệu
    df["title_norm"] = (
        df["title_clean"]
        .str.lower()
        .str.replace(r"[^\w\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    token_sets = [set(s.split()) for s in df["title_norm"]]
    norms = df["title_norm"].tolist()
    n_samples = len(df)
    parent = list(range(n_samples))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_samples):
        ti = token_sets[i]
        ni = norms[i]
        for j in range(i + 1, n_samples):
            if ni == norms[j]:
                _union(i, j)
                continue
            tj = token_sets[j]
            if not ti or not tj:
                continue
            inter = len(ti & tj)
            if inter >= 4:
                jacc = inter / len(ti | tj)
                if jacc >= 0.75 or (jacc >= 0.60 and SequenceMatcher(None, ni, norms[j]).ratio() >= 0.85):
                    _union(i, j)

    roots = [_find(i) for i in range(n_samples)]
    unique_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    df["group_id"] = [unique_roots[r] for r in roots]

    cluster_sizes = pd.Series(df["group_id"]).value_counts()
    multi_clusters_count = int((cluster_sizes > 1).sum())
    multi_articles_count = int(cluster_sizes[cluster_sizes > 1].sum())
    print(
        f"[PREPROCESS] Gom cụm tiêu đề trùng & gần trùng: {len(unique_roots)} cụm độc lập "
        f"({multi_clusters_count} cụm đa bài chứa {multi_articles_count} bài báo)."
    )

    print("[PREPROCESS] Đang tách từ tiếng Việt (Word Segmentation bằng PyVi)...")
    df["title_seg"] = df["title_clean"].apply(segment_vietnamese)
    df["lead_seg"] = df["lead_clean"].apply(segment_vietnamese)

    df["input_option_a"] = df["title_seg"]
    df["input_option_b"] = df.apply(
        lambda r: f"{r['title_seg']} [SEP] {r['lead_seg']}" if r["lead_seg"].strip() else r["title_seg"],
        axis=1,
    )

    df["label_id"] = (df["label"].str.strip().str.lower() == "clickbait").astype(int)

    hc_features = extract_handcrafted_features(df)
    for col in hc_features.columns:
        df[col] = hc_features[col]

    seg_examples = []
    for idx, row in df.head(5).iterrows():
        seg_examples.append({
            "id": row["id"],
            "title_clean": row["title_clean"],
            "title_seg": row["title_seg"],
            "lead_clean": row["lead_clean"][:120],
            "lead_seg": row["lead_seg"][:120],
        })

    # 8. Chia tập dữ liệu 70% Train - 15% Validation - 15% Test theo Cụm tiêu đề (StratifiedGroupKFold)
    # Đảm bảo 100% các bài báo trùng hoặc gần trùng tiêu đề nằm trong cùng một tập
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=random_state)
    fold_assign = np.zeros(len(df), dtype=int)
    for fold_idx, (_, fold_test_idx) in enumerate(sgkf.split(df, df["label_id"], df["group_id"])):
        fold_assign[fold_test_idx] = fold_idx

    train_df = df[np.isin(fold_assign, list(range(0, 14)))].reset_index(drop=True)
    val_df = df[np.isin(fold_assign, [14, 15, 16])].reset_index(drop=True)
    test_df = df[np.isin(fold_assign, [17, 18, 19])].reset_index(drop=True)

    assert len(set(train_df["group_id"]) & set(val_df["group_id"])) == 0
    assert len(set(train_df["group_id"]) & set(test_df["group_id"])) == 0
    assert len(set(val_df["group_id"]) & set(test_df["group_id"])) == 0

    df.to_csv(os.path.join(output_dir, "full_processed.csv"), index=False, encoding="utf-8")
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False, encoding="utf-8")
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False, encoding="utf-8")
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False, encoding="utf-8")

    split_summary = {
        "raw_total_samples": raw_total_samples,
        "static_hub_removed_count": len(static_hub_ids),
        "static_hub_removed_ids": static_hub_ids,
        "conflict_pairs_removed_count": len(conflict_titles),
        "conflict_rows_removed_count": len(conflict_ids),
        "conflict_rows_removed_ids": conflict_ids,
        "total_samples": int(len(df)),
        "total_unique_groups": int(len(unique_roots)),
        "multi_article_groups_count": multi_clusters_count,
        "multi_article_samples_count": multi_articles_count,
        "cross_split_group_leakage": 0,
        "missing_lead_ids": [i for i in missing_lead_ids if i in set(df["id"])],
        "vnexpress_glued_fixed_count": int(vne_fixed_count),
        "baomoi_suffix_fixed_count": int(bm_fixed_count),
        "splits": {
            "train": {
                "total": int(len(train_df)),
                "clickbait": int(train_df["label_id"].sum()),
                "non_clickbait": int((train_df["label_id"] == 0).sum()),
                "clickbait_ratio": float(train_df["label_id"].mean()),
                "unique_groups": int(train_df["group_id"].nunique()),
            },
            "val": {
                "total": int(len(val_df)),
                "clickbait": int(val_df["label_id"].sum()),
                "non_clickbait": int((val_df["label_id"] == 0).sum()),
                "clickbait_ratio": float(val_df["label_id"].mean()),
                "unique_groups": int(val_df["group_id"].nunique()),
            },
            "test": {
                "total": int(len(test_df)),
                "clickbait": int(test_df["label_id"].sum()),
                "non_clickbait": int((test_df["label_id"] == 0).sum()),
                "clickbait_ratio": float(test_df["label_id"].mean()),
                "unique_groups": int(test_df["group_id"].nunique()),
            },
        },
        "vnexpress_examples": vne_examples,
        "baomoi_examples": bm_examples,
        "segmentation_examples": seg_examples,
    }

    with open(os.path.join(results_dir, "preprocessing_summary.json"), "w", encoding="utf-8") as f:
        json.dump(split_summary, f, ensure_ascii=False, indent=2)

    print("\n[PREPROCESS] Thống kê phân chia dữ liệu theo cụm (70/15/15 StratifiedGroupKFold, 0% rò rỉ):")
    for split_name, info in split_summary["splits"].items():
        print(
            f"  - {split_name.upper():5s}: {info['total']:4d} mẫu ({info['unique_groups']:4d} cụm) | "
            f"Clickbait: {info['clickbait']:4d} ({info['clickbait_ratio']*100:.2f}%) | "
            f"Non-clickbait: {info['non_clickbait']:4d} ({(1-info['clickbait_ratio'])*100:.2f}%)"
        )

    return train_df, val_df, test_df


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run_preprocessing_pipeline()
