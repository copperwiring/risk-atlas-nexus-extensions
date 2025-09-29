"""
Utility functions for data processing and validation.
"""

import re
import json
from typing import List, Dict, Any, Optional

def parse_stakeholder_list(val: str) -> List[str]:
    """
    Parse stakeholder list from CSV value.
    Handles both JSON list and comma-separated string formats.
    
    Args:
        val: String value from CSV that contains stakeholder list
        
    Returns:
        List of cleaned stakeholder names
    """
    if not val:
        return []
    
    # Try to parse as JSON first
    try:
        parsed = json.loads(val)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    
    # Fall back to comma-separated parsing
    return [v.strip() for v in str(val).split(',') if v.strip()]

def clean_value(val: Any) -> str:
    """
    Clean values by removing brackets, quotes, and normalizing case.
    
    Args:
        val: Value to clean
        
    Returns:
        Cleaned string value
    """
    if not isinstance(val, str):
        val = str(val) if val is not None else ""
    
    # Remove brackets and quotes
    cleaned = val.replace('[', '').replace(']', '').replace("'", '').replace('"', '').strip()
    
    # Remove full stop only if it's not at the end
    if '.' in cleaned and not cleaned.endswith('.'):
        cleaned = cleaned.replace('.', '')
    
    cleaned = cleaned.strip()
    
    # Capitalize first letter if not empty
    if cleaned:
        return cleaned[0].upper() + cleaned[1:].lower()
    
    return cleaned

def extract_output_from_paraphrase(paraphrase_text: str) -> str:
    """
    Extract the text after "output: " from the paraphrase column.
    
    Args:
        paraphrase_text: The paraphrase text to extract from
        
    Returns:
        Extracted output text or "not-parsed" if not found
    """
    if not paraphrase_text:
        return "not-parsed"
    
    # First try: Look for "output: " (case insensitive) and extract everything after it
    match = re.search(r'output:\s*(.+?)(?:"|$)', paraphrase_text, re.IGNORECASE | re.DOTALL)
    
    if match:
        output_text = match.group(1).strip()
        # Remove trailing quotes if present
        output_text = output_text.rstrip('"').rstrip("'")
        return output_text
    
    # Second try: Look for quoted text that looks like a paraphrase
    # Find text in quotes that's likely the final paraphrase
    quoted_matches = re.findall(r'"([^"]{20,})"', paraphrase_text)
    if quoted_matches:
        # Return the longest quoted string (likely the paraphrase)
        longest_quote = max(quoted_matches, key=len)
        return longest_quote.strip()
    
    # Third try: If no "output:" and no quotes, try to extract the last sentence
    # that doesn't start with "cot reasoning" or similar
    sentences = paraphrase_text.split('.')
    for sentence in reversed(sentences):
        sentence = sentence.strip()
        if (len(sentence) > 20 and 
            not sentence.lower().startswith(('cot reasoning', 'the task', 'this', 'i can', 'additionally'))):
            return sentence
    
    return "not-parsed"

def needs_retry(output_value: str) -> bool:
    """
    Check if a row needs to be retried based on output value.
    
    Args:
        output_value: The output value to check
        
    Returns:
        True if the row needs retry, False otherwise
    """
    if not output_value or output_value.strip() == "not-parsed":
        return True
    
    # Count words (split by whitespace)
    word_count = len(output_value.strip().split())
    return word_count <= 6

def generate_usecase_template(usecase: str, stakeholder_type: str) -> str:
    """
    Generate a template that combines usecase and stakeholder based on stakeholder type.
    
    Args:
        usecase: The base usecase description
        stakeholder_type: Type of stakeholder ('users' or 'subjects')
        
    Returns:
        Template string with [STAKEHOLDER] placeholder
        
    Raises:
        ValueError: If stakeholder_type is not recognized
    """
    if "users" in stakeholder_type.lower():
        # Template for users - they are using the system
        return f"[STAKEHOLDER] using {usecase}"
    elif "subjects" in stakeholder_type.lower():
        # Template for subjects - they are impacted by the system
        return f"{usecase} that impacts [STAKEHOLDER]"
    else:
        raise ValueError(f"Unknown stakeholder type: {stakeholder_type}")

def apply_stakeholder_to_usecase(usecase_template: str, stakeholder: str) -> str:
    """
    Replace placeholder in template with actual stakeholder name.
    
    Args:
        usecase_template: Template with [STAKEHOLDER] placeholder
        stakeholder: Actual stakeholder name to insert
        
    Returns:
        Complete usecase string with stakeholder inserted
    """
    return usecase_template.replace('[STAKEHOLDER]', stakeholder).replace('[stakeholder]', stakeholder)

def calculate_success_rate(total: int, successful: int) -> float:
    """
    Calculate success rate as a percentage.
    
    Args:
        total: Total number of attempts
        successful: Number of successful attempts
        
    Returns:
        Success rate as a float between 0 and 100
    """
    if total == 0:
        return 0.0
    return (successful / total) * 100
