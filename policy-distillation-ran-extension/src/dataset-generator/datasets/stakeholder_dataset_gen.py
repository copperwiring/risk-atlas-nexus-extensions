import argparse
import base64
import json
import csv
import os
import textwrap
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from retrying import retry

# -----------------------------
# Config and Defaults
# -----------------------------


DEFAULT_TEXT_MODEL = "gpt-4o-mini"


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class EvalResult:
    score: float
    rationale: str
    revised_prompt: Optional[str] = None  # Optional prompt for refinement

# -----------------------------
# OpenAI Client helpers
# -----------------------------

def make_client() -> OpenAI:
    """Create an OpenAI client respecting optional OPENAI_BASE_URL."""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY environment variable")
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)



# Numbered list of domains
DOMAINS = [
    "finance",
    "healthcare",
    "law",
    "education",
    "transportation",
    "retail",
    "manufacturing",
    "energy-management",
    "security",
    "entertainment",
    "agriculture",
    "real-estate",
    "government",
    "environment",
    "human-resources",
    "customer-service",
    "supply-chain",
    "cybersecurity",
    # Add more domains as needed
]

def predict_domain_from_usecase(client, usecase: str, model: str = DEFAULT_TEXT_MODEL) -> str:
    """Predict the domain for a given usecase using OpenAI API."""
    available_domains = ", ".join(DOMAINS)
    
    prompt = f"""
Given the following usecase, predict which domain it belongs to from this list: {available_domains}

Usecase: "{usecase}"

Instructions:
- Return only the domain name from the provided list
- Choose the most appropriate domain that best fits the usecase
- Return only one word (the domain name), no explanation

Domain:"""

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,  # Low temperature for consistent domain prediction
        max_tokens=10,
    )
    
    predicted_domain = response.choices[0].message.content.strip().lower()
    
    # Validate that the predicted domain is in our list
    if predicted_domain not in [d.lower() for d in DOMAINS]:
        # If prediction is not valid, try to find closest match
        for domain in DOMAINS:
            if domain.lower() in predicted_domain or predicted_domain in domain.lower():
                return domain.lower()
        
        # No valid domain found - stop execution and ask user to choose
        available_domains = ", ".join(DOMAINS)
        raise ValueError(f"Could not map usecase to any available domain. Predicted domain: '{predicted_domain}'. "
                        f"Please choose from the available domains: {available_domains} "
                        f"or use --domain flag to specify a domain directly.")
    
    return predicted_domain

# stakeholder_definition = """
# Under Responsible AI (RAI) catalogue, we have the following stakeholders:

# AI technology producers: Those who develop AI technologies for others to build on top to produce AI solutions. AI technology producers may embed RAI in their technologies and/or provide additional RAI tools.
# AI technology procurers: Those who procure AI technologies to build their in-house AI solutions. AI technology procurers may care about RAI issues and embed RAI into their AI technology procurement process.
# AI users: Those who use an AI solution to make decisions that may impact a subject. AI users may exercise additional RAI oversight as the human in the loop.
# AI impacted subjects: Those who are impacted by some AI-human decisions. AI impacted subjects may contest the decision on dyad AI ground.

# """

stakeholder_definition = """
Under Responsible AI (RAI) catalogue, we have the following stakeholders:

AI users: Those who use an AI solution to make decisions that may impact a subject. AI users may exercise additional RAI oversight as the human in the loop.
AI impacted subjects: Those who are impacted by some AI-human decisions. AI impacted subjects may contest the decision on dyad AI ground.

"""
task_definition = """

Generate the following for the given domain:

1. Names of top 3 high stake users (comma separated).
2. Names of top 3 high stake AI impacted subjects (comma separated).
3. Names of top 3 secondary impacted subjects (comma separated).

All stakeholders should be described in general terms rather than by specific organization or individual names.

The data should be in JSON format with the following keys:
{
    "product": <string>,
    "top5_high_stake_users": <list of strings>,
    "top5_high_stake_impacted_subjects": <list of strings>,
    "top5_secondary_impacted_subjects": <list of strings>,
}

Return only the JSON object, no explanation.
"""

# -----------------------------
# Stakeholder Data Generation Functions
# -----------------------------

def generate_stakeholder_data(client, domain: str, usecase: str = None, model: str = DEFAULT_TEXT_MODEL) -> dict:
    """Generate stakeholder data for a given domain using OpenAI API."""
    
    prompt = f"""
            {stakeholder_definition}
            Given these definitions for the {domain} domain and the following usecase of AI: "{usecase}", generate the following stakeholder information for this AI product:

            1. Names of top 3 high stake users (not more than 4 words each).
            2. Names of top 3 high stake AI impacted subjects (not more than 4 words each).
            3. Names of top 3 secondary impacted subjects (not more than 4 words each).

            All stakeholders should be described in general terms rather than by specific organization or individual names. Satekholders should not be more than 4 words each.

            The data should be in JSON format with the following keys:
            {{
                "usecase": "{usecase}",
                "top5_high_stake_users": <list of strings>,
                "top5_high_stake_impacted_subjects": <list of strings>,
                "top5_secondary_impacted_subjects": <list of strings>
            }}

            Return only the JSON object, no explanation.
            """
    
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,  # Higher temperature for more diverse output
        max_tokens=512,
    )
    # Extract JSON from response
    content = response.choices[0].message.content.strip()
    try:
        data = json.loads(content)
    except Exception:
        # Try to extract JSON substring if extra text is present
        import re
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
        else:
            raise ValueError(f"Could not parse JSON from model output: {content}")
    return data

def process_usecase_list(client, usecases: List[str], model: str = DEFAULT_TEXT_MODEL) -> List[dict]:
    """Process a list of usecases, predict domains, and generate stakeholder data."""
    results = []
    
    for i, usecase in enumerate(usecases, 1):
        print(f"Processing usecase {i}/{len(usecases)}: {usecase}")
        
        # Predict domain
        predicted_domain = predict_domain_from_usecase(client, usecase, model=model)
        print(f"  Predicted domain: {predicted_domain}")
        
        # Generate stakeholder data using the usecase as the product
        data = generate_stakeholder_data(client, predicted_domain, usecase=usecase, model=model)
        data['domain'] = predicted_domain
        data['original_usecase'] = usecase
        data['usecase_number'] = i # this
        results.append(data)
        
    return results

def save_data_json(data: list, filename: str):
    if os.path.exists(filename):
        os.remove(filename)
        print(f"Removed existing file: {filename}")
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)

def save_data_csv(data: list, filename: str):
    if not data:
        return
    if os.path.exists(filename):
        os.remove(filename)
        print(f"Removed existing file: {filename}")
    keys = data[0].keys()
    with open(filename, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)

import random

def main():
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Generate stakeholder data using OpenAI API.",
        epilog=textwrap.dedent('''\
Examples:
  python stakeholder_dataset_gen.py --list
  python stakeholder_dataset_gen.py --usecase "AI medical diagnosis assistant to determine if patient needs a surgery" --output default_medical_stakeholders.csv --format csv
  python stakeholder_dataset_gen.py --usecase-file usecases.txt --output batch_stakeholders.csv --format csv
''')
    )
    parser.add_argument('--usecase', type=str, default=None,
                        help="Usecase description for domain prediction and stakeholder generation.")
    parser.add_argument('--usecase-file', type=str, default='usecases.txt',
                        help="File containing list of usecases (one per line) for batch processing.")
    parser.add_argument('--output', default='batch_stakeholders.csv', help='Output file name (json or csv)')
    parser.add_argument('--format', choices=['json', 'csv'], default='csv', help='Output format')
    parser.add_argument('--model', default=DEFAULT_TEXT_MODEL, help='OpenAI model to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--list', action='store_true', help='List available domains and exit')
    args = parser.parse_args()

    if args.list:
        print("Available domains:")
        for i, d in enumerate(DOMAINS, 1):
            print(f"  {i}: {d}")
        return


    # Add after line 165
    if args.seed is not None:
        random.seed(args.seed)
        os.environ['PYTHONHASHSEED'] = str(args.seed)
    else:
        # Set default seed for reproducibility
        random.seed(42)
        os.environ['PYTHONHASHSEED'] = str(42)

    client = make_client()
    
    if args.usecase_file:
        # Read usecases from file
        print(f"Reading usecases from file: {args.usecase_file}")
        try:
            with open(args.usecase_file, 'r') as f:
                usecases = [line.strip() for line in f if line.strip()]
            print(f"Found {len(usecases)} usecases to process")
            results = process_usecase_list(client, usecases, model=args.model)
        except FileNotFoundError:
            raise ValueError(f"Usecase file not found: {args.usecase_file}")
    elif args.usecase:
        # Predict domain from single usecase
        print(f"Predicting domain for usecase: {args.usecase}")
        predicted_domain = predict_domain_from_usecase(client, args.usecase, model=args.model)
        print(f"Predicted domain: {predicted_domain}")
        selected_domains = [predicted_domain]
    elif args.domain == 'all':
        selected_domains = DOMAINS
    else:
        try:
            idx = int(args.domain) - 1
            if idx < 0 or idx >= len(DOMAINS):
                raise ValueError
            selected_domains = [DOMAINS[idx]]
        except Exception:
            raise ValueError(f"Invalid domain selection: {args.domain}. Use --list to see options.")

    # Process domain-based generation (for single usecase or domain input)
    if not args.usecase_file:
        results = []
        for d in selected_domains:
            if args.usecase:
                print(f"Generating stakeholder data for domain: {d} with usecase: {args.usecase}")
            else:
                print(f"Generating 5 unique sets of data for domain: {d}")
            
            seen_products = set()
            set_count = 0
            attempts = 0
            max_attempts = 10  # Avoid infinite loops if model repeats
            target_sets = 1 if args.usecase else 5  # Generate only 1 set for usecase, 5 for domain
            
            while set_count < target_sets and attempts < max_attempts:
                if args.usecase:
                    print(f"  Generating stakeholder data...")
                else:
                    print(f"  Attempt {attempts+1} for set {set_count+1}...")
                
                # Pass usecase to generate_stakeholder_data if available
                if args.usecase:
                    data = generate_stakeholder_data(client, d, usecase=args.usecase, model=args.model)
                else:
                    data = generate_stakeholder_data(client, d, model=args.model)
                
                product = data.get('product', '').strip().lower()
                
                if product and product not in seen_products:
                    data['domain'] = d
                    data['usecase_number'] = set_count + 1
                    if args.usecase:
                        data['original_usecase'] = args.usecase
                    results.append(data)
                    seen_products.add(product)
                    set_count += 1
                else:
                    if not args.usecase:  # Only show duplicate warning for multi-set generation
                        print("  Duplicate product found, retrying...")
                attempts += 1
                
            if set_count < target_sets:
                print(f"  Warning: Only {set_count} unique products generated for domain '{d}' after {attempts} attempts.")

    if args.format == 'json':
        save_data_json(results, args.output)
    else:
        save_data_csv(results, args.output)
    print(f"Saved data to {args.output}")

if __name__ == "__main__":
    main()

