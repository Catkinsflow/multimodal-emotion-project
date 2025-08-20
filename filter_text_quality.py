# -*- coding: utf-8 -*-

import pandas as pd
import re
import argparse
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0  

def is_low_quality(text: str) -> bool:

    if not text or not isinstance(text, str):
        return True
    t = text.strip()
    if len(t) < 6:
        return True
    non_alnum_ratio = sum(1 for c in t if not c.isalnum()) / len(t)
    if non_alnum_ratio > 0.6:
        return True
    if re.search(r'(.)\1{4,}', t): 
        return True
    return False

def is_english(text: str) -> bool:

    try:
        lang = detect(text)
        return lang == 'en'
    except:
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='输入 CSV 路径')
    parser.add_argument('--output', required=True, help='输出 CSV 路径')
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if 'text' not in df.columns:
        raise ValueError("CSV 必须包含 text 列")

    has_comment_list = []
    new_texts = []

    for txt in df['text']:
        if is_low_quality(txt) or not is_english(txt):
            new_texts.append("")
            has_comment_list.append(0)
        else:
            new_texts.append(txt.strip())
            has_comment_list.append(1)

    df['text'] = new_texts
    df['has_comment'] = has_comment_list

    df.to_csv(args.output, index=False, encoding='utf-8')
    print(f"过滤完成: {args.output}")
    print(f"原样本数: {len(df)}, 有评论样本数: {sum(has_comment_list)}")

if __name__ == "__main__":
    main()
