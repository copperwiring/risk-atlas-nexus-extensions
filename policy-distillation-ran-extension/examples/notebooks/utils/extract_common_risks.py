def extract_common_risks_per_stakeholder(nested_risks_dict):
    """
    Extract common risks across all paraphrases for each stakeholder.
    Only considers paraphrases that have at least one risk.
    
    Args:
        nested_risks_dict: Dict with structure {stakeholder: {paraphrase_type: [risks]}}
    
    Returns:
        Dict with structure {stakeholder: [common_risks]}
    """
    common_risks_by_stakeholder = {}
    
    for stakeholder, paraphrase_data in nested_risks_dict.items():
        # Get all paraphrases that have at least one risk
        non_empty_paraphrases = {
            paraphrase_type: risks 
            for paraphrase_type, risks in paraphrase_data.items() 
            if len(risks) > 0
        }
        
        if not non_empty_paraphrases:
            # If no paraphrases have risks, set empty list
            common_risks_by_stakeholder[stakeholder] = []
            continue
        
        # Find intersection of all risk sets
        risk_sets = [set(risks) for risks in non_empty_paraphrases.values()]
        
        if len(risk_sets) == 1:
            # If only one paraphrase has risks, those are the "common" risks
            common_risks = list(risk_sets[0])
        else:
            # Find intersection of all sets
            common_risks = list(set.intersection(*risk_sets))
        
        common_risks_by_stakeholder[stakeholder] = sorted(common_risks)

    
    return common_risks_by_stakeholder