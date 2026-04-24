import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import io

import pandas as pd


def load_dataset(input_path: Union[str, Path, io.BytesIO]) -> pd.DataFrame:
    if isinstance(input_path, io.BytesIO):
        # Handle file-like object
        filename = getattr(input_path, 'name', 'uploaded_file')
        suffix = Path(filename).suffix.lower() if filename else '.csv'
        
        input_path.seek(0)  # Reset to beginning
        if suffix == '.csv':
            return pd.read_csv(input_path)
        if suffix in {'.xls', '.xlsx'}:
            return pd.read_excel(input_path)
        if suffix == '.json':
            try:
                return pd.read_json(input_path, lines=True)
            except ValueError:
                input_path.seek(0)
                return pd.read_json(input_path)
        if suffix == '.txt':
            text = input_path.read().decode('utf-8')
            return load_txt_from_string(text, Path(filename).parent if filename else Path('.'))
        raise ValueError(f"Unsupported file type: {suffix}")
    
    # Original path-based logic
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    suffix = path.suffix.lower()
    if suffix == '.csv':
        return pd.read_csv(path)
    if suffix in {'.xls', '.xlsx'}:
        return pd.read_excel(path)
    if suffix == '.json':
        try:
            return pd.read_json(path, lines=True)
        except ValueError:
            return pd.read_json(path)
    if suffix == '.txt':
        return load_txt_source(path)
    raise ValueError(f"Unsupported input extension: {suffix}")


def load_txt_source(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding='utf-8')
    return load_txt_from_string(text, path.parent)


def load_txt_from_string(text: str, base_path: Path) -> pd.DataFrame:
    match = re.search(r"pd\.read_(?:csv|excel)\(['\"]([^'\"]+)['\"]", text)
    if match:
        nested_path = match.group(1)
        if not Path(nested_path).is_absolute():
            nested_path = base_path / nested_path
        print(f"Detected dataset reference: {nested_path}")
        return load_dataset(str(nested_path))

    try:
        return pd.read_json(io.StringIO(text), lines=True)
    except Exception:
        pass

    try:
        return pd.read_csv(io.StringIO(text))
    except Exception:
        pass

    raise ValueError(f"Unable to parse text content")


def parse_json_field(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return value
    if pd.isna(value):
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            return json.loads(value)
        except Exception:
            try:
                return json.loads(value.replace("'", '"'))
            except Exception:
                return None
    return None


def rating_to_sentiment(rating: Any) -> str:
    try:
        rating = int(rating)
    except Exception:
        return 'neutral'
    if rating <= 2:
        return 'negative'
    if rating == 3:
        return 'neutral'
    return 'positive'


def normalize_text(text: Any) -> str:
    if pd.isna(text):
        return ''
    return ' '.join(str(text).split())


def create_preprocessed_pairs(
    df: pd.DataFrame,
    label_from_rating: bool = False,
    default_aspect: str = 'general',
) -> pd.DataFrame:
    source_text_col = None
    if 'review_text' in df.columns:
        source_text_col = 'review_text'
    elif 'text' in df.columns:
        source_text_col = 'text'
    elif 'review' in df.columns:
        source_text_col = 'review'
    else:
        raise ValueError('No review text column found in source data')

    pairs: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        review_text = normalize_text(row.get(source_text_col, ''))
        rating = row.get('star_rating', row.get('rating', None))
        category = row.get('business_category', row.get('category', ''))
        aspects = parse_json_field(row.get('aspects'))
        sentiments = parse_json_field(row.get('aspect_sentiments'))

        if isinstance(aspects, list) and aspects:
            for aspect in aspects:
                if aspect is None:
                    continue
                aspect_text = str(aspect).strip()
                if not aspect_text or aspect_text.lower() == 'none':
                    continue

                sentiment = None
                if isinstance(sentiments, dict):
                    sentiment = sentiments.get(aspect_text)
                if sentiment is None and label_from_rating:
                    sentiment = rating_to_sentiment(rating)
                if sentiment is None:
                    sentiment = 'neutral'

                pairs.append({
                    'review_text': review_text,
                    'aspect': aspect_text,
                    'sentiment': sentiment,
                    'business_category': category,
                    'star_rating': rating,
                })
        elif isinstance(sentiments, dict) and sentiments:
            for aspect_text, sentiment in sentiments.items():
                if aspect_text is None:
                    continue
                pairs.append({
                    'review_text': review_text,
                    'aspect': str(aspect_text).strip(),
                    'sentiment': sentiment,
                    'business_category': category,
                    'star_rating': rating,
                })
        else:
            sentiment = 'neutral'
            if label_from_rating:
                sentiment = rating_to_sentiment(rating)
            pairs.append({
                'review_text': review_text,
                'aspect': default_aspect,
                'sentiment': sentiment,
                'business_category': category,
                'star_rating': rating,
            })

    processed = pd.DataFrame(pairs)
    if processed.empty:
        raise ValueError('No preprocessable rows were found in source data')
    return processed


def save_preprocessed(df: pd.DataFrame, output_path: str) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    print(f'Saved preprocessed data to {output_file}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert frontend/unlabeled/raw source data to the preprocessed training format.'
    )
    parser.add_argument('--input', required=True, help='Input file path (csv, xlsx, json, txt)')
    parser.add_argument('--output', required=False, default='data/processed/source_preprocessed.csv', help='Output CSV path')
    parser.add_argument('--label-from-rating', action='store_true', help='Use star_rating to infer sentiment for unlabeled rows')
    parser.add_argument('--default-aspect', default='general', help='Default aspect to use when no aspects are present')
    return parser.parse_args()


def main() -> None:
    print("Starting conversion script")
    args = parse_args()
    print(f"Input: {args.input}, Output: {args.output}")
    df = load_dataset(args.input)
    print('Loaded', len(df), 'rows from', args.input)
    preprocessed = create_preprocessed_pairs(
        df,
        label_from_rating=args.label_from_rating,
        default_aspect=args.default_aspect,
    )
    print('Created', len(preprocessed), 'preprocessed pairs')
    save_preprocessed(preprocessed, args.output)
    print("Conversion complete")


if __name__ == '__main__':
    main()
